"""
app/streaming/kafka_consumer.py
─────────────────────────────────────────────────────────────────────────────
Kafka Event Consumer with manual offset control, at-least-once delivery,
and dead-letter queue routing.
"""

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from app.core.config import settings
from app.core.logging import logger
from app.core.realtime_broadcaster import (
    REDIS_REALTIME_CHANNEL,
    publish_scored_transaction_to_redis,
)
from app.streaming.event_schemas import (
    DeadLetterEvent,
    EventHeader,
    EventType,
    TransactionIngestionEvent,
    TransactionPayload,
)
from app.streaming.kafka_producer import KafkaEventProducer


class KafkaEventConsumer:
    """
    Consumer group coordinator for reading streaming transactions from Kafka
    and routing scored output through Redis pub/sub to RealtimeBroadcaster.
    """

    def __init__(
        self,
        topic: Optional[str] = None,
        group_id: Optional[str] = None,
        on_event_callback: Optional[Callable[[TransactionIngestionEvent], Any]] = None,
        publish_output_to_redis: bool = True,
        redis_client: Optional[Any] = None,
        redis_channel: str = REDIS_REALTIME_CHANNEL,
        batch_callback=None,
    ):
        self.topic = topic or settings.kafka_transactions_topic
        self.group_id = group_id or settings.kafka_consumer_group
        self.callback = on_event_callback
        self.batch_callback = batch_callback
        self.publish_output_to_redis = publish_output_to_redis
        self._redis_client = redis_client
        self._redis_channel = redis_channel
        self._running = False
        self._last_poll = 0.0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._consumer = None
        self._producer = KafkaEventProducer.get_instance()
        self._in_memory_offset = (
            len(self._producer.get_in_memory_events(self.topic))
            if hasattr(self._producer, "get_in_memory_events")
            else 0
        )

    def is_polling(self, max_age: float = 10.0) -> bool:
        return self._running and self._last_poll > 0 and time.monotonic() - self._last_poll < max_age

    def _record_poll(self):
        # Kafka clients must only be queried from their consumer thread.
        if self._consumer.assignment():
            self._last_poll = time.monotonic()

    def start(self):
        """Start consumer background daemon thread."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._consume_loop, daemon=True, name="detexa-kafka-consumer")
        self._thread.start()
        logger.info(f"Kafka consumer started for topic '{self.topic}' [Group: {self.group_id}]")

    def stop(self):
        """Signal consumer thread to gracefully terminate."""
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        logger.info(f"Kafka consumer stopped for topic '{self.topic}'")

    def _emit_output_to_redis(self, result: Any, fallback_event: TransactionIngestionEvent) -> None:
        if not self.publish_output_to_redis or result is None:
            return
        if hasattr(result, "model_dump"):
            out_dict = result.model_dump()
            payload_obj = out_dict.get("payload") if isinstance(out_dict.get("payload"), dict) else {}
            merged = dict(payload_obj)
            merged.update(out_dict)
            if not merged.get("transaction_ref"):
                merged["transaction_ref"] = fallback_event.payload.transaction_ref
            scored_dict = merged
        elif isinstance(result, dict):
            scored_dict = dict(result)
            scored_dict.setdefault("transaction_ref", fallback_event.payload.transaction_ref)
            scored_dict.setdefault("amount", fallback_event.payload.amount)
            scored_dict.setdefault("currency", fallback_event.payload.currency)
            scored_dict.setdefault("merchant", fallback_event.payload.merchant)
            scored_dict.setdefault("category", fallback_event.payload.category)
            scored_dict.setdefault("country", fallback_event.payload.country)
            scored_dict.setdefault("payment_mode", fallback_event.payload.payment_mode or fallback_event.payload.transaction_type)
            scored_dict.setdefault("city", fallback_event.payload.city)
            scored_dict.setdefault("vpa", fallback_event.payload.vpa)
        else:
            return

        publish_scored_transaction_to_redis(
            scored_dict,
            redis_client=self._redis_client,
            channel=self._redis_channel,
        )

    def _decode_event(self, raw_val: Any) -> TransactionIngestionEvent:
        data = json.loads(raw_val) if isinstance(raw_val, (str, bytes)) else raw_val
        if isinstance(data, dict) and "header" in data and "payload" in data:
            return TransactionIngestionEvent(**data)
        if isinstance(data, dict):
            header = EventHeader(
                event_id=data.get("event_id") or str(uuid.uuid4()),
                idempotency_key=data.get("idempotency_key") or str(uuid.uuid4()),
                event_type=EventType.TRANSACTION_INGESTED,
                partition_key=data.get("user_id") or data.get("customer_id") or data.get("transaction_ref"),
            )
            return TransactionIngestionEvent(header=header, payload=TransactionPayload(**data))
        raise ValueError(f"Invalid message payload: {data}")

    def process_raw_message(self, raw_val: Any, offset_label: Any = 0) -> Optional[Any]:
        """Decode one Kafka message, invoke callback, emit scored output to Redis pub/sub, or route to DLQ."""
        try:
            event = self._decode_event(raw_val)
            result = self.callback(event) if self.callback else None
            self._emit_output_to_redis(result, event)
            return result
        except Exception as exc:
            logger.error(f"Error processing Kafka message offset {offset_label}: {exc}")
            dlq_event = DeadLetterEvent(
                header=EventHeader(event_type=EventType.DEAD_LETTER),
                failed_topic=self.topic,
                raw_payload=str(raw_val),
                error_message=str(exc),
            )
            if self._producer.send_dlq_event(dlq_event) is False:
                raise RuntimeError("DLQ unavailable; leave the offset uncommitted") from exc
            return None

    @staticmethod
    def _validate_storage(event):
        # Reject malformed rows before changing Redis. One oversized field must
        # not permanently block every valid payment in the partition.
        from app.db.models import Transaction
        if not event.payload.transaction_ref.strip() or len(event.header.idempotency_key) > 64:
            raise ValueError("Invalid transaction reference or idempotency key")
        for column in Transaction.__table__.columns:
            limit = getattr(column.type, "length", None)
            value = getattr(event.payload, column.name, None)
            if limit and isinstance(value, str) and len(value) > limit:
                raise ValueError(f"Value exceeds storage width for {column.name}")
        if len(event.payload.ip_address or "") > 45 or len(event.payload.device_fingerprint or "") > 255:
            raise ValueError("Invalid IP or device length")

    def _process_batch(self, messages):
        events = []
        for raw in messages:
            try:
                event = self._decode_event(raw)
                self._validate_storage(event)
                events.append(event)
            except (ValueError, TypeError) as exc:
                dead = DeadLetterEvent(header=EventHeader(event_type=EventType.DEAD_LETTER),
                                       failed_topic=self.topic, raw_payload=str(raw), error_message=str(exc))
                if not self._producer.send_dlq_event(dead):
                    raise RuntimeError("Unconfirmed dead letter") from exc
        if events:
            self.batch_callback(events)

    def _poll_batch(self):
        from kafka.structs import OffsetAndMetadata
        records = self._consumer.poll(timeout_ms=200, max_records=128)
        self._record_poll()
        for partition, messages in records.items():
            if not self._running or self._stop_event.is_set():
                return
            if messages:
                self._process_batch([m.value for m in messages])
                self._consumer.commit({partition: OffsetAndMetadata(messages[-1].offset + 1, "")})
                self._record_poll()

    def _consume_loop(self):
        while self._running and not self._stop_event.is_set():
            self._consume_session()

    def _consume_session(self):
        if not settings.kafka_enabled:
            # Poll newly buffered in-memory events in local development mode
            while self._running and not self._stop_event.is_set():
                events = self._producer.get_in_memory_events(self.topic)
                if len(events) > self._in_memory_offset:
                    batch = events[self._in_memory_offset :]
                    self._in_memory_offset = len(events)
                    for idx, item in enumerate(batch):
                        if not self._running or self._stop_event.is_set():
                            break
                        self.process_raw_message(item.get("value"), offset_label=f"mem:{idx}")
                self._stop_event.wait(0.25)
            return

        try:
            try:
                from confluent_kafka import Consumer, KafkaError
                conf = {
                    "bootstrap.servers": settings.kafka_bootstrap_servers,
                    "group.id": self.group_id,
                    "auto.offset.reset": "earliest",
                    "enable.auto.commit": False,
                }
                if settings.kafka_security_protocol.upper() == "SASL_SSL":
                    conf.update({
                        "security.protocol": "SASL_SSL",
                        "sasl.mechanism": settings.kafka_sasl_mechanism or "PLAIN",
                        "sasl.username": settings.kafka_sasl_username or "",
                        "sasl.password": settings.kafka_sasl_password or "",
                    })
                self._consumer = Consumer(conf)
                self._consumer.subscribe([self.topic])

                while self._running and not self._stop_event.is_set():
                    msg = self._consumer.poll(timeout=1.0)
                    self._record_poll()
                    if msg is None:
                        continue
                    if msg.error():
                        if msg.error().code() == KafkaError._PARTITION_EOF:
                            continue
                        else:
                            logger.error(f"Kafka consumer error: {msg.error()}")
                            break

                    raw_val = msg.value()
                    if self.batch_callback:
                        self._process_batch([raw_val])
                    else:
                        self.process_raw_message(raw_val, offset_label=msg.offset())
                    self._consumer.commit(msg, asynchronous=False)
            except ImportError:
                from kafka import KafkaConsumer as StandardKafkaConsumer
                self._consumer = StandardKafkaConsumer(
                    self.topic,
                    bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
                    group_id=self.group_id,
                    auto_offset_reset="earliest",
                    enable_auto_commit=False,
                    api_version=(3, 7, 0),
                    consumer_timeout_ms=1000,
                )
                logger.info(f"Standard Kafka-Python consumer connected to topic '{self.topic}' targeting {settings.kafka_bootstrap_servers}")

                while self._running and not self._stop_event.is_set():
                    if self.batch_callback:
                        self._poll_batch()
                        continue
                    for msg in self._consumer:
                        self._record_poll()
                        if not self._running or self._stop_event.is_set():
                            break
                        raw_val = msg.value
                        self.process_raw_message(raw_val, offset_label=msg.offset)
                        # poll() may already have advanced other partitions in this batch.
                        from kafka import TopicPartition
                        from kafka.structs import OffsetAndMetadata
                        self._consumer.commit({
                            TopicPartition(msg.topic, msg.partition): OffsetAndMetadata(msg.offset + 1, "")
                        })

                    self._record_poll()
        except Exception as exc:
            self._last_poll = 0.0
            logger.warning(f"Kafka consumer error: {type(exc).__name__}. Retrying in 10s...")
            self._stop_event.wait(10.0)
        finally:
            if self._consumer:
                try:
                    self._consumer.close()
                except Exception:
                    pass


_active_streaming_consumer: Optional[KafkaEventConsumer] = None


def _default_stream_event_handler(event: TransactionIngestionEvent) -> Dict[str, Any]:
    from app.db.session import SessionLocal
    from app.streaming.stream_worker_processor import KafkaRedisStreamProcessor

    processor = KafkaRedisStreamProcessor.get_instance()
    db = SessionLocal()
    try:
        scored = processor.process_transaction_event(event, db=db)
        return scored.model_dump()
    finally:
        db.close()


def start_streaming_consumer(
    on_event_callback: Optional[Callable[[TransactionIngestionEvent], Any]] = None,
    redis_client: Optional[Any] = None,
) -> KafkaEventConsumer:
    """Start singleton KafkaEventConsumer whose scored output flows via Redis pub/sub."""
    global _active_streaming_consumer
    if _active_streaming_consumer is not None and _active_streaming_consumer._running:
        return _active_streaming_consumer

    consumer = KafkaEventConsumer(
        on_event_callback=on_event_callback or _default_stream_event_handler,
        publish_output_to_redis=True,
        redis_client=redis_client,
    )
    consumer.start()
    _active_streaming_consumer = consumer
    return consumer


def stop_streaming_consumer() -> None:
    """Stop singleton KafkaEventConsumer cleanly on application shutdown."""
    global _active_streaming_consumer
    if _active_streaming_consumer is not None:
        _active_streaming_consumer.stop()
        _active_streaming_consumer = None
