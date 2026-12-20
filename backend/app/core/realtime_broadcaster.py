"""
app/core/realtime_broadcaster.py
─────────────────────────────────────────────────────────────────────────────
Real-Time Event Broadcaster supporting WebSockets and Server-Sent Events (SSE).
Pushes live transactions, fraud alerts, decision arbitrations, and status changes.
Handles client subscriptions, heartbeat watchdog, and stale connection pruning.
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Set
import uuid

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

logger = logging.getLogger("detexa.realtime")

REDIS_REALTIME_CHANNEL = "detexa:realtime:events"


def publish_realtime_event_to_redis(
    event_type: str,
    data: Dict[str, Any],
    redis_client: Optional[Any] = None,
    channel: str = REDIS_REALTIME_CHANNEL,
) -> bool:
    """Publish a real-time event onto Redis pub/sub so API processes broadcast to /ws/events."""
    client = redis_client
    if client is None:
        try:
            from app.core.redis import get_redis_client
            client = get_redis_client()
        except Exception:
            client = None
    if client is None:
        return False

    payload = json.dumps(
        {
            "event": event_type,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        default=str,
    )
    try:
        client.publish(channel, payload)
        return True
    except Exception as exc:
        logger.debug(f"Redis pub/sub publish error on {channel}: {exc}")
        return False


def publish_scored_transaction_to_redis(
    scored_output: Dict[str, Any],
    redis_client: Optional[Any] = None,
    channel: str = REDIS_REALTIME_CHANNEL,
) -> bool:
    """Emit new_transaction, decision_event, and optional fraud_alert onto Redis pub/sub."""
    if not isinstance(scored_output, dict) or not scored_output.get("transaction_ref"):
        return False

    fraud_score = float(scored_output.get("fraud_score", 0.0) or 0.0)
    decision = str(scored_output.get("decision") or "ALLOW")
    risk_level = str(scored_output.get("risk_level") or "Low")
    is_fraud = bool(scored_output.get("is_fraud") or decision == "BLOCK")
    txn_ref = str(scored_output["transaction_ref"])

    tx_event = {
        "id": str(scored_output.get("id") or scored_output.get("transaction_id") or txn_ref),
        "transaction_ref": txn_ref,
        "customer_id": scored_output.get("customer_id"),
        "user_id": scored_output.get("user_id"),
        "amount": float(scored_output.get("amount", 0.0) or 0.0),
        "transaction_amount": float(scored_output.get("transaction_amount") or scored_output.get("amount", 0.0) or 0.0),
        "currency": str(scored_output.get("currency") or "INR"),
        "merchant": str(scored_output.get("merchant") or "Online Merchant"),
        "category": str(scored_output.get("category") or "Retail"),
        "country": str(scored_output.get("country") or "IN"),
        "payment_mode": scored_output.get("payment_mode"),
        "transaction_type": scored_output.get("transaction_type") or scored_output.get("payment_mode"),
        "city": scored_output.get("city"),
        "vpa": scored_output.get("vpa"),
        "fraud_score": round(fraud_score, 4),
        "risk_level": risk_level,
        "decision": decision,
        "is_fraud": is_fraud,
        "shap_values": scored_output.get("shap_values") or scored_output.get("shap_top_features"),
        "model_version": scored_output.get("model_version") or "3.0.0-ieee-cis",
        "latency_ms": float(scored_output.get("latency_ms", 0.0) or 0.0),
        "timestamp": scored_output.get("timestamp") or datetime.now(timezone.utc).isoformat(),
    }
    ok = publish_realtime_event_to_redis("new_transaction", tx_event, redis_client=redis_client, channel=channel)

    publish_realtime_event_to_redis(
        "decision_event",
        {
            "transaction_ref": txn_ref,
            "decision": decision,
            "fraud_score": round(fraud_score, 4),
            "risk_level": risk_level,
            "reason_codes": scored_output.get("reason_codes") or [],
        },
        redis_client=redis_client,
        channel=channel,
    )

    if decision != "ALLOW" or is_fraud:
        publish_realtime_event_to_redis(
            "fraud_alert",
            {
                "id": str(uuid.uuid4()),
                "transaction_ref": txn_ref,
                "transaction_id": tx_event["id"],
                "alert_type": "stream_fraud",
                "risk_level": risk_level,
                "score": round(fraud_score, 4),
                "decision": decision,
                "shap_values": tx_event.get("shap_values"),
                "description": (
                    f"Real-time {decision} on ₹{tx_event['amount']:,.2f} "
                    f"({tx_event.get('payment_mode') or 'UPI'}) at {tx_event['merchant']}"
                ),
                "status": "open",
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            redis_client=redis_client,
            channel=channel,
        )

    return ok


class RealtimeBroadcaster:
    """
    Singleton broadcaster managing WebSocket connections and SSE queues.
    Thread-safe and async-safe dispatching with optional Redis pub/sub bridge.
    """

    _instance: Optional["RealtimeBroadcaster"] = None

    def __init__(self) -> None:
        self.active_websockets: Set[WebSocket] = set()
        self.sse_queues: Set[asyncio.Queue] = set()
        self._lock = asyncio.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._pubsub_stop_event = threading.Event()
        self._pubsub_thread: Optional[threading.Thread] = None
        self._pubsub: Optional[Any] = None
        self._pubsub_channel: str = REDIS_REALTIME_CHANNEL

    @classmethod
    def get_instance(cls) -> "RealtimeBroadcaster":
        if cls._instance is None:
            cls._instance = RealtimeBroadcaster()
        return cls._instance

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if self._heartbeat_task is None or self._heartbeat_task.done():
            try:
                self._heartbeat_task = loop.create_task(self._heartbeat_loop())
            except Exception as e:
                logger.warning(f"Could not start heartbeat task: {e}")

    async def connect_websocket(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self.active_websockets.add(websocket)
        logger.info(f"WebSocket client connected. Total clients: {len(self.active_websockets)}")
        
        # Send initial welcome and state snapshot
        await self.send_personal_ws(
            websocket,
            {
                "event": "connection_established",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "connected",
                "message": "Connected to Detexa Real-Time Stream",
            },
        )

    async def disconnect_websocket(self, websocket: WebSocket) -> None:
        async with self._lock:
            self.active_websockets.discard(websocket)
        logger.info(f"WebSocket client disconnected. Remaining: {len(self.active_websockets)}")

    async def connect_sse(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        async with self._lock:
            self.sse_queues.add(queue)
        logger.info(f"SSE client connected. Total SSE clients: {len(self.sse_queues)}")
        return queue

    async def disconnect_sse(self, queue: asyncio.Queue) -> None:
        async with self._lock:
            self.sse_queues.discard(queue)
        logger.info(f"SSE client disconnected. Remaining SSE: {len(self.sse_queues)}")

    async def send_personal_ws(self, websocket: WebSocket, message: Dict[str, Any]) -> None:
        try:
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text(json.dumps(message))
        except Exception as e:
            logger.debug(f"Error sending personal message: {e}")
            await self.disconnect_websocket(websocket)

    async def broadcast(self, event_type: str, data: Dict[str, Any]) -> None:
        """
        Async broadcast to all active WebSocket and SSE clients.
        """
        message = {
            "event": event_type,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        msg_str = json.dumps(message)

        # 1. Dispatch to WebSockets
        dead_ws: List[WebSocket] = []
        async with self._lock:
            ws_targets = list(self.active_websockets)
            sse_targets = list(self.sse_queues)

        for ws in ws_targets:
            try:
                if ws.client_state == WebSocketState.CONNECTED:
                    await ws.send_text(msg_str)
                else:
                    dead_ws.append(ws)
            except Exception:
                dead_ws.append(ws)

        # Clean up dead sockets
        if dead_ws:
            async with self._lock:
                for ws in dead_ws:
                    self.active_websockets.discard(ws)

        # 2. Dispatch to SSE queues
        dead_queues: List[asyncio.Queue] = []
        for q in sse_targets:
            try:
                if q.full():
                    try:
                        q.get_nowait()  # Drop oldest event if queue is backlogged
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(msg_str)
            except Exception:
                dead_queues.append(q)

        if dead_queues:
            async with self._lock:
                for q in dead_queues:
                    self.sse_queues.discard(q)

    def publish_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """
        Thread-safe synchronous publisher that dispatches to the running asyncio loop.
        Can be called from background workers, Kafka consumers, or synchronous API routes.
        """
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(event_type, data), self._loop)
        else:
            # Fallback: create a one-off task if within async context
            try:
                current_loop = asyncio.get_running_loop()
                current_loop.create_task(self.broadcast(event_type, data))
            except RuntimeError:
                pass

    # Convenience Broadcasters
    def push_new_transaction(self, transaction_data: Dict[str, Any]) -> None:
        """Push new transaction stream event."""
        self.publish_event("new_transaction", transaction_data)

    def push_fraud_alert(self, alert_data: Dict[str, Any]) -> None:
        """Push security alert event."""
        self.publish_event("fraud_alert", alert_data)

    def push_decision(self, decision_data: Dict[str, Any]) -> None:
        """Push automated decision arbitration or analyst override."""
        self.publish_event("decision_event", decision_data)

    def push_status_change(self, status_data: Dict[str, Any]) -> None:
        """Push pipeline or system status change."""
        self.publish_event("status_change", status_data)

    async def _heartbeat_loop(self) -> None:
        """Watchdog sending heartbeat ping every 15 seconds to prevent stale connections."""
        while True:
            try:
                await asyncio.sleep(15)
                if self.active_websockets or self.sse_queues:
                    await self.broadcast(
                        "heartbeat",
                        {
                            "status": "healthy",
                            "active_ws_clients": len(self.active_websockets),
                            "active_sse_clients": len(self.sse_queues),
                        },
                    )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"Heartbeat loop tick exception: {e}")

    def is_redis_subscriber_active(self) -> bool:
        return self._pubsub_thread is not None and self._pubsub_thread.is_alive()

    def handle_redis_message(self, message: Any) -> bool:
        """Decode a Redis pub/sub message dict and broadcast it to connected WS/SSE clients."""
        if not isinstance(message, dict) or message.get("type") != "message":
            return False
        raw_data = message.get("data")
        if isinstance(raw_data, bytes):
            raw_data = raw_data.decode("utf-8")
        try:
            parsed = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
        except Exception as exc:
            logger.debug(f"Failed to decode Redis pub/sub payload: {exc}")
            return False
        if not isinstance(parsed, dict) or "event" not in parsed:
            return False

        event_type = str(parsed["event"])
        data = parsed.get("data")
        if not isinstance(data, dict):
            data = {"payload": data}
        self.publish_event(event_type, data)
        return True

    def start_redis_subscriber(
        self,
        redis_client: Optional[Any] = None,
        channel: str = REDIS_REALTIME_CHANNEL,
    ) -> bool:
        """Start background Redis pub/sub listener forwarding events into RealtimeBroadcaster."""
        if self.is_redis_subscriber_active() and self._pubsub_channel == channel:
            return True

        client = redis_client
        if client is None:
            try:
                from app.core.redis import get_redis_client
                client = get_redis_client()
            except Exception:
                client = None
        if client is None:
            logger.debug("Redis unavailable; skipping RealtimeBroadcaster pub/sub subscriber startup.")
            return False

        self.stop_redis_subscriber()
        try:
            pubsub = client.pubsub(ignore_subscribe_messages=True)
            pubsub.subscribe(channel)
        except Exception as exc:
            logger.warning(f"Could not subscribe to Redis pub/sub channel '{channel}': {exc}")
            return False

        self._pubsub = pubsub
        self._pubsub_channel = channel
        self._pubsub_stop_event.clear()
        self._pubsub_thread = threading.Thread(
            target=self._redis_subscriber_loop,
            args=(pubsub, channel),
            daemon=True,
            name="detexa-redis-pubsub-broadcaster",
        )
        self._pubsub_thread.start()
        logger.info(f"RealtimeBroadcaster subscribed to Redis pub/sub channel '{channel}'")
        return True

    def _redis_subscriber_loop(self, pubsub: Any, channel: str) -> None:
        while not self._pubsub_stop_event.is_set():
            try:
                msg = pubsub.get_message(ignore_subscribe_messages=True, timeout=0.25)
                if msg is None:
                    self._pubsub_stop_event.wait(0.05)
                    continue
                self.handle_redis_message(msg)
            except Exception as exc:
                if not self._pubsub_stop_event.is_set():
                    logger.debug(f"Redis pub/sub listener error on '{channel}': {exc}")
                    self._pubsub_stop_event.wait(0.25)

    def stop_redis_subscriber(self) -> None:
        self._pubsub_stop_event.set()
        if self._pubsub is not None:
            try:
                self._pubsub.unsubscribe(self._pubsub_channel)
            except Exception:
                pass
            try:
                self._pubsub.close()
            except Exception:
                pass
            self._pubsub = None
        if self._pubsub_thread is not None and self._pubsub_thread.is_alive():
            self._pubsub_thread.join(timeout=2.0)
        self._pubsub_thread = None

    def shutdown(self) -> None:
        self.stop_redis_subscriber()
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            try:
                if self._loop and self._loop.is_running():
                    self._loop.call_soon_threadsafe(self._heartbeat_task.cancel)
                else:
                    self._heartbeat_task.cancel()
            except Exception:
                pass


def get_realtime_broadcaster() -> RealtimeBroadcaster:
    return RealtimeBroadcaster.get_instance()
