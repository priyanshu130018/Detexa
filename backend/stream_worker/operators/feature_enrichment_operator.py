"""
stream_worker/operators/feature_enrichment_operator.py
─────────────────────────────────────────────────────────────────────────────
Stateful Keyed Feature Enrichment Operator for Kafka + Redis stream pipelines.
Maintains state per user/card key and extracts multi-scale sliding window features.
"""

from datetime import datetime, timezone
import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Set

from app.core.redis import get_redis_client
from app.feature_store.keys import FeatureKeyBuilder
from app.features.shared_features import (
    COLD_START_AVG_AMOUNT,
    COLD_START_SECONDS_SINCE_LAST,
    enrich_indian_display_fields,
    extract_amount,
    extract_ieee_cis_raw_fields,
    resolve_entity_key,
)
from stream_worker.models.state_schemas import StreamEnrichedEvent, UserStreamState, WindowMetrics
from stream_worker.windows.behavioral_window import BehavioralWindowCalculator
from stream_worker.windows.monetary_window import MonetaryWindowCalculator
from stream_worker.windows.velocity_window import VelocityWindowCalculator

logger = logging.getLogger("detexa.feature_enrichment")


class FeatureEnrichmentOperator:
    """
    Keyed stateful stream operator simulating a keyed stateful stream processor.
    Maintains persistent Redis-backed customer sliding windows with in-memory fallback.
    """

    def __init__(
        self,
        max_history_per_key: int = 200,
        redis_client: Optional[Any] = None,
        use_redis: bool = True,
    ):
        self.max_history = max_history_per_key
        self.use_redis = use_redis
        self._redis_client = redis_client
        self._state_store: Dict[str, UserStreamState] = {}
        self._processed_idempotency_cache: Dict[str, WindowMetrics] = {}
        self._last_redis_check_ts: float = 0.0
        self._redis_retry_interval_sec: float = 10.0

    def _get_redis(self) -> Optional[Any]:
        if not self.use_redis:
            return None
        if self._redis_client is not None:
            return self._redis_client

        now = time.time()
        if now - self._last_redis_check_ts < self._redis_retry_interval_sec:
            return None

        self._last_redis_check_ts = now
        try:
            self._redis_client = get_redis_client()
        except Exception as exc:
            logger.debug(f"Redis connection failed: {exc}")
            self._redis_client = None
        return self._redis_client

    def get_or_create_state(self, user_key: str) -> UserStreamState:
        """
        Retrieves in-memory state or recovers persisted customer state from Redis on restart.
        """
        if user_key in self._state_store:
            return self._state_store[user_key]

        now_ts = time.time()
        client = self._get_redis()
        total_txns = 0
        total_amount = 0.0
        first_ts = now_ts
        last_ts = now_ts
        recent_txns: List[Dict[str, Any]] = []
        failed_attempts: List[float] = []

        if client is not None:
            try:
                txns_key = FeatureKeyBuilder.transactions_zset_key(user_key)
                fails_key = FeatureKeyBuilder.failed_auth_zset_key(user_key)
                counters_key = FeatureKeyBuilder.counters_hash_key(user_key)

                pipe = client.pipeline(transaction=False)
                pipe.zrangebyscore(txns_key, min=now_ts - 86400, max=float("inf"), withscores=True)
                pipe.zrangebyscore(fails_key, min=now_ts - 3600, max=float("inf"), withscores=True)
                pipe.hgetall(counters_key)
                res = pipe.execute()

                raw_txns = res[0] or []
                raw_fails = res[1] or []
                counters_raw = res[2] or {}

                total_txns = int(counters_raw.get("total_txns_seen", 0))
                total_amount = float(counters_raw.get("total_amount_seen", 0.0))
                if counters_raw.get("first_seen_ts"):
                    first_ts = float(counters_raw["first_seen_ts"])
                if counters_raw.get("last_seen_ts"):
                    last_ts = float(counters_raw["last_seen_ts"])

                for item in raw_txns:
                    payload_str = item[0] if isinstance(item, (list, tuple)) else item
                    score = item[1] if isinstance(item, (list, tuple)) else now_ts
                    try:
                        p = json.loads(payload_str)
                        if isinstance(p, dict):
                            recent_txns.append({
                                "timestamp": float(p.get("ts", score)),
                                "amount": float(p.get("amt", 0.0)),
                                "merchant": str(p.get("merch", "")),
                                "category": str(p.get("cat", "")),
                                "country": str(p.get("geo", "IN")),
                                "device_fingerprint": p.get("dev"),
                                "ip_address": p.get("ip"),
                                "is_failed": bool(p.get("failed", False)),
                                "customer_id": p.get("cid"),
                            })
                    except Exception as exc:
                        logger.debug("Skipping unparseable transaction in recovery from Redis: %s", exc)

                for f_item in raw_fails:
                    f_score = f_item[1] if isinstance(f_item, (list, tuple)) else float(f_item)
                    failed_attempts.append(f_score)

            except Exception as exc:
                logger.debug(f"Redis state recovery error for {user_key}: {exc}")

        state = UserStreamState(
            user_key=user_key,
            total_txns_seen=total_txns,
            total_amount_seen=total_amount,
            first_seen_ts=first_ts,
            last_seen_ts=last_ts,
            recent_transactions=recent_txns,
            failed_attempts=failed_attempts,
        )
        self._state_store[user_key] = state
        return state

    @staticmethod
    def _context(raw_event_dict):
        if not isinstance(raw_event_dict, dict):
            raw_event_dict = {}

        header = raw_event_dict.get("header")
        if not isinstance(header, dict):
            header = {}

        payload = raw_event_dict.get("payload")
        if not isinstance(payload, dict):
            # Support flat dictionary where payload is the root dict
            payload = raw_event_dict

        user_key = header.get("partition_key") or resolve_entity_key(payload, fallback_key="anonymous")
        ts_candidate = payload.get("timestamp")
        if ts_candidate is None:
            ts_candidate = payload.get("TransactionDT")
        if ts_candidate is None:
            ts_candidate = header.get("timestamp")
        explicit_ts = ts_candidate is not None
        try:
            now_ts = float(ts_candidate) if ts_candidate is not None else time.time()
        except (TypeError, ValueError):
            try:
                now_ts = datetime.fromisoformat(str(ts_candidate).replace("Z", "+00:00")).timestamp()
            except ValueError:
                now_ts = time.time()
        event_id = str(header.get("event_id") or payload.get("event_id") or str(now_ts))
        idempotency_key = str(
            header.get("idempotency_key")
            or payload.get("idempotency_key")
            or payload.get("transaction_ref")
            or payload.get("TransactionID")
            or event_id
        )
        transaction_ref = str(
            payload.get("transaction_ref") or payload.get("TransactionID") or f"TXN-{int(now_ts * 1000)}"
        )

        return header, payload, user_key, now_ts, explicit_ts, idempotency_key, transaction_ref

    def process_batch(self, events):
        """One read/write pair per wave. Never read two events for a key before its first write."""
        if not events:
            return []
        client = self._get_redis()
        if client is None:
            raise RuntimeError("Redis required for durable stream processing")
        waves, depth = [], {}
        output = [None] * len(events)
        for i, event in enumerate(events):
            context = self._context(event)
            key, ts, ref = context[2], context[3], context[6]
            level = depth.get(key, 0)
            depth[key] = level + 1
            if level == len(waves):
                waves.append([])
            waves[level].append((i, key, ts, ref, context))
        for wave in waves:
            reads = client.pipeline(transaction=False)
            for _, key, ts, ref, _ in wave:
                reads.get(FeatureKeyBuilder.idempotency_key("stream:" + ref))
                reads.zrangebyscore(FeatureKeyBuilder.transactions_zset_key(key), ts - 86400,
                                    float("inf"), withscores=True)
                reads.zrangebyscore(FeatureKeyBuilder.failed_auth_zset_key(key), ts - 3600,
                                    float("inf"), withscores=True)
                reads.hgetall(FeatureKeyBuilder.counters_hash_key(key))
            values = reads.execute()
            writes = client.pipeline(transaction=True)
            for j, (i, _, _, _, context) in enumerate(wave):
                output[i] = self.process_event(events[i], _batch=(context, values[j*4:j*4+4], writes))
            writes.execute()
        return output

    def process_event(self, raw_event_dict: Dict[str, Any], *, _batch=None) -> StreamEnrichedEvent:
        context = self._context(raw_event_dict) if _batch is None else _batch[0]
        header, payload, user_key, now_ts, explicit_ts, idempotency_key, transaction_ref = context
        if _batch is not None:
            # The database also deduplicates by reference, even when a retry has a new header.
            idempotency_key = "stream:" + transaction_ref

        # Synthetic Indian Display & USD->INR Ingest Enrichment Layer
        # Model/window feature extraction keeps incoming payload scale untouched so sliding windows
        # and IEEE-CIS training-serving parity stay exact, while raw USD TransactionAmt converts to INR display.
        enriched_display = enrich_indian_display_fields(payload)

        # Monetary Amount Validation & Extraction
        amount = extract_amount(payload)
        raw_amt = payload.get("transaction_amount")
        if raw_amt is None and payload.get("amount") is not None:
            raw_amt = payload.get("amount")
        if raw_amt is not None:
            try:
                display_amount_inr = float(raw_amt)
            except (TypeError, ValueError):
                display_amount_inr = amount
            transaction_amount_val: Optional[float] = display_amount_inr
        else:
            display_amount_inr = float(enriched_display.get("amount") or amount)
            transaction_amount_val = (
                float(enriched_display["transaction_amount"])
                if enriched_display.get("transaction_amount") is not None
                else amount
            )

        merchant = str(payload.get("merchant", "Online Merchant"))
        category = str(payload.get("category", "Retail"))
        merchant_category = str(payload.get("merchant_category") or category)
        currency = str(enriched_display.get("currency", "INR")) if payload.get("currency") is None else str(payload.get("currency"))
        country = str(payload.get("country", "IN"))
        device_fp = payload.get("device_fingerprint")
        ip_addr = payload.get("ip_address")
        user_agent = payload.get("user_agent")

        # Failure detection (explicit flag or banking status string)
        is_failed = bool(payload.get("is_failed", False))
        status_val = payload.get("transaction_status")
        if status_val is not None and str(status_val).strip().lower() in ("failed", "failure", "reversed", "declined"):
            is_failed = True

        client = self._get_redis()
        idemp_redis_key = FeatureKeyBuilder.idempotency_key(idempotency_key)
        cached_wm: Optional[WindowMetrics] = None

        # ── Step A: Idempotency Check (Prevent duplicate event double-counting) ──
        if client is not None:
            try:
                cached_data = client.get(idemp_redis_key) if _batch is None else _batch[1][0]
                if cached_data is not None:
                    if isinstance(cached_data, bytes):
                        cached_data = cached_data.decode("utf-8")
                    wm_dict = json.loads(cached_data)
                    cached_wm = WindowMetrics.from_dict(wm_dict)
                    logger.info(f"Duplicate event detected for idempotency_key {idempotency_key}; returning cached WindowMetrics.")
            except Exception as exc:
                if _batch is not None:
                    raise
                logger.debug(f"Redis idempotency lookup error: {exc}")

        if _batch is None and cached_wm is None and idempotency_key in self._processed_idempotency_cache:
            cached_wm = self._processed_idempotency_cache[idempotency_key]
            logger.info(f"Duplicate event detected in local cache for {idempotency_key}; returning cached WindowMetrics.")

        window_metrics: WindowMetrics
        if cached_wm is not None:
            window_metrics = cached_wm
        else:
            redis_success = False
            if client is not None:
                try:
                    txns_key = FeatureKeyBuilder.transactions_zset_key(user_key)
                    fails_key = FeatureKeyBuilder.failed_auth_zset_key(user_key)
                    counters_key = FeatureKeyBuilder.counters_hash_key(user_key)

                    if _batch is not None:
                        results = _batch[1][1:]
                    else:
                        # 1. Read Pipeline
                        pipe = client.pipeline(transaction=False)
                        pipe.zrangebyscore(txns_key, min=now_ts - 86400, max=float("inf"), withscores=True)
                        pipe.zrangebyscore(fails_key, min=now_ts - 3600, max=float("inf"), withscores=True)
                        pipe.hgetall(counters_key)
                        results = pipe.execute()

                    raw_txns = results[0] or []
                    raw_fails = results[1] or []
                    counters_raw = {
                        k.decode() if isinstance(k, bytes) else k: v
                        for k, v in (results[2] or {}).items()
                    }

                    parsed_txns: List[Dict[str, Any]] = []
                    for item in raw_txns:
                        payload_str = item[0] if isinstance(item, (list, tuple)) else item
                        score = item[1] if isinstance(item, (list, tuple)) else now_ts
                        try:
                            p = json.loads(payload_str)
                            if isinstance(p, dict):
                                p["ts"] = float(p.get("ts", score))
                                parsed_txns.append(p)
                        except Exception as exc:
                            logger.debug("Skipping unparseable transaction in sliding window: %s", exc)

                    # Strictly prior transactions (exclude current event; enforce < now_ts when explicit timestamp/TransactionDT given)
                    prior_txns = [
                        t for t in parsed_txns
                        if t.get("id") != idempotency_key
                        and t.get("ref") != transaction_ref
                        and t["ts"] < now_ts
                    ]
                    same_or_future = [
                        t for t in parsed_txns
                        if t.get("id") != idempotency_key
                        and t.get("ref") != transaction_ref
                        and t["ts"] >= now_ts
                    ]

                    # ── Multi-scale Velocity (1m, 5m, 15m, 1h, 24h) ───────────
                    v_1m = sum(1 for t in prior_txns if (now_ts - t["ts"]) <= 60)
                    v_5m = sum(1 for t in prior_txns if (now_ts - t["ts"]) <= 300)
                    v_15m = sum(1 for t in prior_txns if (now_ts - t["ts"]) <= 900)
                    v_1h = sum(1 for t in prior_txns if (now_ts - t["ts"]) <= 3600)
                    v_24h = sum(1 for t in prior_txns if (now_ts - t["ts"]) <= 86400)

                    # Legacy rule counters have a floor of one. The ML payload
                    # uses prior_v* below, including true zero counts.
                    vel_1m = max(1, v_1m)
                    vel_5m = max(1, v_5m)
                    vel_15m = max(1, v_15m)
                    vel_1h = max(1, v_1h)
                    vel_24h = max(1, v_24h)

                    # ── Monetary Rolling Aggregates (Strictly Prior) ──────────
                    amounts_1h = [float(t.get("amt", 0.0)) for t in prior_txns if (now_ts - t["ts"]) <= 3600]
                    amounts_24h = [float(t.get("amt", 0.0)) for t in prior_txns if (now_ts - t["ts"]) <= 86400]

                    rolling_1h = sum(amounts_1h)
                    prior_avg_1h = (rolling_1h / len(amounts_1h)) if amounts_1h else COLD_START_AVG_AMOUNT
                    avg_1h = rolling_1h / len(amounts_1h) if amounts_1h else amount
                    max_1h = max(amounts_1h) if amounts_1h else amount

                    rolling_24h = sum(amounts_24h)
                    prior_avg_24h = (rolling_24h / len(amounts_24h)) if amounts_24h else COLD_START_AVG_AMOUNT
                    avg_24h = rolling_24h / len(amounts_24h) if amounts_24h else amount

                    # Lifetime priors matching offline compute_causal_card_velocity_df
                    prior_cnt_total = max(0, int(counters_raw.get("total_txns_seen", 0)) - len(same_or_future))
                    if prior_cnt_total == 0 and len(prior_txns) > 0:
                        prior_cnt_total = len(prior_txns)
                    prior_sum_total = max(
                        0.0,
                        float(counters_raw.get("total_amount_seen", 0.0))
                        - sum(float(t.get("amt", 0.0)) for t in same_or_future),
                    )
                    if prior_sum_total == 0.0 and prior_cnt_total > 0:
                        prior_sum_total = sum(float(t.get("amt", 0.0)) for t in prior_txns)
                    prior_avg_total = (prior_sum_total / prior_cnt_total) if prior_cnt_total > 0 else COLD_START_AVG_AMOUNT

                    # Amount deviation using strictly prior 1h transactions
                    deviation_ratio = (amount / avg_1h) if avg_1h > 0 else 1.0

                    # ── Behavioral & Device/IP Metrics ───────────────────────
                    fail_scores = [item[1] if isinstance(item, (list, tuple)) else float(item) for item in raw_fails]
                    failed_5m = sum(1 for f_ts in fail_scores if 0 < (now_ts - f_ts) <= 300)
                    failed_1h = sum(1 for f_ts in fail_scores if 0 < (now_ts - f_ts) <= 3600)

                    devs_15m = {t.get("dev") for t in prior_txns if t.get("dev") and (now_ts - t["ts"]) <= 900}
                    ips_15m = {t.get("ip") for t in prior_txns if t.get("ip") and (now_ts - t["ts"]) <= 900}
                    merchants_1h = {t.get("merch") for t in prior_txns if t.get("merch") and (now_ts - t["ts"]) <= 3600}
                    categories_1h = {t.get("cat") for t in prior_txns if t.get("cat") and (now_ts - t["ts"]) <= 3600}

                    device_changed = bool(devs_15m and device_fp and device_fp not in devs_15m)
                    ip_changed = bool(ips_15m and ip_addr and ip_addr not in ips_15m)

                    distinct_devs = max(1, len(devs_15m | ({device_fp} if device_fp else set())))
                    distinct_ips = max(1, len(ips_15m | ({ip_addr} if ip_addr else set())))
                    distinct_merch = max(1, len(merchants_1h | ({merchant} if merchant else set())))
                    distinct_cat = max(1, len(categories_1h | ({category} if category else set())))

                    last_txn_ts = max((t["ts"] for t in prior_txns), default=None)
                    if last_txn_ts is None and counters_raw.get("last_seen_ts") is not None:
                        prev_seen = float(counters_raw["last_seen_ts"])
                        if prev_seen < now_ts:
                            last_txn_ts = prev_seen
                    seconds_since_last = (now_ts - last_txn_ts) if last_txn_ts is not None else COLD_START_SECONDS_SINCE_LAST

                    dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
                    hour_of_day = dt.hour + (dt.minute / 60.0) + (dt.second / 3600.0)
                    is_unusual_hour = (2.0 <= hour_of_day <= 5.0)
                    sin_hour = math.sin(2.0 * math.pi * hour_of_day / 24.0)
                    cos_hour = math.cos(2.0 * math.pi * hour_of_day / 24.0)

                    window_metrics = WindowMetrics(
                        velocity_1m=vel_1m,
                        velocity_5m=vel_5m,
                        velocity_15m=vel_15m,
                        velocity_1h=vel_1h,
                        velocity_24h=vel_24h,
                        rolling_amount_1h=rolling_1h,
                        avg_amount_1h=round(avg_1h, 2),
                        max_amount_1h=max_1h if amounts_1h else 0.0,
                        rolling_amount_24h=rolling_24h,
                        avg_amount_24h=round(avg_24h, 2),
                        amount_deviation_ratio=round(deviation_ratio, 2),
                        failed_txn_count_5m=failed_5m,
                        failed_txn_count_1h=failed_1h,
                        distinct_devices_15m=distinct_devs,
                        device_changed=device_changed,
                        distinct_ips_15m=distinct_ips,
                        ip_changed=ip_changed,
                        distinct_merchants_1h=distinct_merch,
                        distinct_categories_1h=distinct_cat,
                        is_unusual_hour=is_unusual_hour,
                        hour_of_day=hour_of_day,
                        sin_hour=sin_hour,
                        cos_hour=cos_hour,
                        seconds_since_last_txn=seconds_since_last,
                        prior_txn_count=prior_cnt_total,
                        prior_avg_amount=prior_avg_total,
                        prior_v1m=v_1m,
                        prior_v5m=v_5m,
                        prior_v15m=v_15m,
                        prior_v1h=v_1h,
                        prior_v24h=v_24h,
                        prior_avg_1h=prior_avg_1h,
                        prior_avg_24h=prior_avg_24h,
                    )

                    # 2. Atomic Write Pipeline (Sorted Sets + TTL + Idempotency)
                    member_payload = json.dumps({
                        "id": idempotency_key,
                        "ref": transaction_ref,
                        "ts": now_ts,
                        "amt": amount,
                        "merch": merchant,
                        "cat": category,
                        "geo": country,
                        "dev": device_fp,
                        "ip": ip_addr,
                        "failed": is_failed,
                        "cid": payload.get("customer_id"),
                    })

                    write_pipe = client.pipeline(transaction=True) if _batch is None else _batch[2]
                    write_pipe.zadd(txns_key, {member_payload: now_ts})
                    write_pipe.zremrangebyscore(txns_key, "-inf", f"({now_ts - 86400}")
                    write_pipe.expire(txns_key, 86401)

                    if is_failed:
                        write_pipe.zadd(fails_key, {f"{idempotency_key}:{now_ts}": now_ts})
                        write_pipe.zremrangebyscore(fails_key, "-inf", f"({now_ts - 3600}")
                        write_pipe.expire(fails_key, 3601)

                    write_pipe.set(idemp_redis_key, json.dumps(window_metrics.to_dict()), ex=86400)
                    write_pipe.hincrby(counters_key, "total_txns_seen", 1)
                    write_pipe.hincrbyfloat(counters_key, "total_amount_seen", amount)
                    if now_ts >= float(counters_raw.get("last_seen_ts", "-inf")):
                        write_pipe.hset(counters_key, "last_seen_ts", str(now_ts))
                    write_pipe.expire(counters_key, 604800)

                    if _batch is None:
                        write_pipe.execute()
                    redis_success = True

                except Exception as exc:
                    if _batch is not None:
                        raise
                    logger.warning(f"Redis FeatureEnrichment error for {user_key}: {exc}. Fallback active.")
                    redis_success = False

            if not redis_success:
                # In-memory fallback (strictly causal < now_ts when explicit timestamp/TransactionDT is supplied)
                state = self.get_or_create_state(user_key)
                if explicit_ts:
                    prior_mem_txns = [
                        t for t in state.recent_transactions
                        if t.get("timestamp", 0.0) < now_ts
                    ]
                    same_or_future_mem = [
                        t for t in state.recent_transactions
                        if t.get("timestamp", 0.0) >= now_ts
                    ]
                else:
                    prior_mem_txns = list(state.recent_transactions)
                    same_or_future_mem = []

                vel_metrics = VelocityWindowCalculator.calculate_velocity_counts(
                    recent_transactions=prior_mem_txns,
                    current_ts=now_ts,
                )
                mon_metrics = MonetaryWindowCalculator.calculate_monetary_metrics(
                    recent_transactions=prior_mem_txns,
                    current_amount=amount,
                    current_ts=now_ts,
                )
                beh_metrics = BehavioralWindowCalculator.calculate_behavioral_metrics(
                    recent_transactions=prior_mem_txns,
                    failed_attempts=state.failed_attempts,
                    current_device=device_fp,
                    current_ip=ip_addr,
                    current_ts=now_ts,
                )

                v_1m = sum(1 for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 60)
                v_5m = sum(1 for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 300)
                v_15m = sum(1 for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 900)
                v_1h = sum(1 for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 3600)
                v_24h = sum(1 for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 86400)
                amounts_1h_mem = [float(t.get("amount", 0.0)) for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 3600]
                amounts_24h_mem = [float(t.get("amount", 0.0)) for t in prior_mem_txns if (now_ts - t["timestamp"]) <= 86400]
                rolling_1h_mem = sum(amounts_1h_mem)
                rolling_24h_mem = sum(amounts_24h_mem)
                prior_avg_1h_mem = (rolling_1h_mem / v_1h) if v_1h > 0 else COLD_START_AVG_AMOUNT
                prior_avg_24h_mem = (rolling_24h_mem / v_24h) if v_24h > 0 else COLD_START_AVG_AMOUNT
                max_1h_mem = max(amounts_1h_mem) if amounts_1h_mem else mon_metrics["max_amount_1h"]

                prior_cnt_mem = max(0, state.total_txns_seen - len(same_or_future_mem))
                prior_sum_mem = max(
                    0.0,
                    state.total_amount_seen - sum(float(t.get("amount", 0.0)) for t in same_or_future_mem),
                )
                prior_avg_mem = (prior_sum_mem / prior_cnt_mem) if prior_cnt_mem > 0 else COLD_START_AVG_AMOUNT

                sec_last_mem = beh_metrics["seconds_since_last_txn"]
                if not prior_mem_txns and prior_cnt_mem > 0 and state.last_seen_ts < now_ts:
                    sec_last_mem = now_ts - state.last_seen_ts

                state.total_txns_seen += 1
                state.total_amount_seen += amount
                state.last_seen_ts = now_ts

                current_entry = {
                    "timestamp": now_ts,
                    "amount": amount,
                    "merchant": merchant,
                    "category": category,
                    "country": country,
                    "device_fingerprint": device_fp,
                    "ip_address": ip_addr,
                    "is_failed": is_failed,
                    "customer_id": payload.get("customer_id"),
                }
                state.recent_transactions.append(current_entry)
                state.recent_transactions = [
                    t for t in state.recent_transactions if (now_ts - t["timestamp"]) <= 86400
                ][-self.max_history :]

                if is_failed:
                    state.failed_attempts.append(now_ts)
                    state.failed_attempts = [
                        ts for ts in state.failed_attempts if (now_ts - ts) <= 3600
                    ]

                window_metrics = WindowMetrics(
                    velocity_1m=vel_metrics["velocity_1m"],
                    velocity_5m=vel_metrics["velocity_5m"],
                    velocity_15m=vel_metrics["velocity_15m"],
                    velocity_1h=vel_metrics["velocity_1h"],
                    velocity_24h=vel_metrics["velocity_24h"],
                    rolling_amount_1h=rolling_1h_mem,
                    avg_amount_1h=mon_metrics["avg_amount_1h"],
                    max_amount_1h=max_1h_mem,
                    rolling_amount_24h=rolling_24h_mem,
                    avg_amount_24h=mon_metrics["avg_amount_24h"],
                    amount_deviation_ratio=mon_metrics["amount_deviation_ratio"],
                    failed_txn_count_5m=beh_metrics["failed_txn_count_5m"],
                    failed_txn_count_1h=beh_metrics["failed_txn_count_1h"],
                    distinct_devices_15m=beh_metrics["distinct_devices_15m"],
                    device_changed=beh_metrics["device_changed"],
                    distinct_ips_15m=beh_metrics["distinct_ips_15m"],
                    ip_changed=beh_metrics["ip_changed"],
                    distinct_merchants_1h=beh_metrics["distinct_merchants_1h"],
                    distinct_categories_1h=beh_metrics["distinct_categories_1h"],
                    is_unusual_hour=beh_metrics["is_unusual_hour"],
                    hour_of_day=beh_metrics["hour_of_day"],
                    sin_hour=beh_metrics["sin_hour"],
                    cos_hour=beh_metrics["cos_hour"],
                    seconds_since_last_txn=sec_last_mem,
                    prior_txn_count=prior_cnt_mem,
                    prior_avg_amount=prior_avg_mem,
                    prior_v1m=v_1m,
                    prior_v5m=v_5m,
                    prior_v15m=v_15m,
                    prior_v1h=v_1h,
                    prior_v24h=v_24h,
                    prior_avg_1h=prior_avg_1h_mem,
                    prior_avg_24h=prior_avg_24h_mem,
                )

            # Record in local idempotency cache
            if _batch is None:
                self._processed_idempotency_cache[idempotency_key] = window_metrics

            # Synchronize in-memory mirror if Redis was used
            if redis_success and _batch is None:
                state = self.get_or_create_state(user_key)
                try:
                    counters_raw = client.hgetall(counters_key)
                    if counters_raw and "total_txns_seen" in counters_raw:
                        state.total_txns_seen = int(counters_raw["total_txns_seen"])
                    else:
                        state.total_txns_seen += 1
                    if counters_raw and "total_amount_seen" in counters_raw:
                        state.total_amount_seen = float(counters_raw["total_amount_seen"])
                    else:
                        state.total_amount_seen += amount
                except Exception:
                    state.total_txns_seen += 1
                    state.total_amount_seen += amount
                state.last_seen_ts = now_ts
                current_entry = {
                    "timestamp": now_ts,
                    "amount": amount,
                    "merchant": merchant,
                    "category": category,
                    "country": country,
                    "device_fingerprint": device_fp,
                    "ip_address": ip_addr,
                    "is_failed": is_failed,
                    "customer_id": payload.get("customer_id"),
                }
                state.recent_transactions.append(current_entry)
                state.recent_transactions = [
                    t for t in state.recent_transactions if (now_ts - t["timestamp"]) <= 86400
                ][-self.max_history :]
                if is_failed:
                    state.failed_attempts.append(now_ts)
                    state.failed_attempts = [
                        ts for ts in state.failed_attempts if (now_ts - ts) <= 3600
                    ]

        # 3. Cleanly Extract Indian Banking Attributes (plus synthetic Indian display enrichment)
        customer_id = str(payload["customer_id"]) if payload.get("customer_id") is not None else None
        account_type = str(payload["account_type"]) if payload.get("account_type") is not None else None
        transaction_type = str(payload["transaction_type"]) if payload.get("transaction_type") is not None else None
        payment_mode = str(enriched_display.get("payment_mode") or transaction_type or "UPI")
        city_name = str(enriched_display.get("city")) if enriched_display.get("city") is not None else None
        vpa_val = str(enriched_display.get("vpa")) if enriched_display.get("vpa") is not None else None
        transaction_direction = (
            str(payload["transaction_direction"]) if payload.get("transaction_direction") is not None else None
        )

        account_balance: Optional[float] = None
        if payload.get("account_balance") is not None:
            try:
                account_balance = float(payload["account_balance"])
            except (ValueError, TypeError):
                account_balance = None

        state_name = str(payload["state"]) if payload.get("state") is not None else None

        credit_score: Optional[int] = None
        if payload.get("credit_score") is not None:
            try:
                credit_score = int(payload["credit_score"])
            except (ValueError, TypeError):
                credit_score = None

        has_loan: Optional[int] = None
        if payload.get("has_loan") is not None:
            try:
                val = payload["has_loan"]
                has_loan = (1 if val else 0) if isinstance(val, bool) else int(val)
            except (ValueError, TypeError):
                has_loan = None

        loan_type = str(payload["loan_type"]) if payload.get("loan_type") is not None else None

        emi_amount: Optional[float] = None
        if payload.get("emi_amount") is not None:
            try:
                emi_amount = float(payload["emi_amount"])
            except (ValueError, TypeError):
                emi_amount = None

        transaction_status = str(payload["transaction_status"]) if payload.get("transaction_status") is not None else None
        channel = str(payload["channel"]) if payload.get("channel") is not None else None
        kyc_status = str(payload["kyc_status"]) if payload.get("kyc_status") is not None else None

        transaction_hour: Optional[int] = None
        if payload.get("transaction_hour") is not None:
            try:
                transaction_hour = int(payload["transaction_hour"])
            except (ValueError, TypeError):
                transaction_hour = None

        transaction_date = str(payload["transaction_date"]) if payload.get("transaction_date") is not None else None
        transaction_time = str(payload["transaction_time"]) if payload.get("transaction_time") is not None else None

        return StreamEnrichedEvent(
            event_id=header.get("event_id", str(now_ts)),
            idempotency_key=header.get("idempotency_key", str(now_ts)),
            transaction_ref=payload.get("transaction_ref") or str(payload.get("TransactionID") or f"TXN-{int(now_ts * 1000)}"),
            user_id=payload.get("user_id"),
            customer_id=customer_id,
            amount=display_amount_inr,
            transaction_amount=transaction_amount_val,
            currency=currency,
            merchant=merchant,
            category=category,
            merchant_category=merchant_category,
            country=country,
            device_fingerprint=device_fp,
            ip_address=ip_addr,
            user_agent=user_agent,
            account_type=account_type,
            transaction_type=transaction_type,
            payment_mode=payment_mode,
            city=city_name,
            vpa=vpa_val,
            transaction_direction=transaction_direction,
            account_balance=account_balance,
            state=state_name,
            credit_score=credit_score,
            has_loan=has_loan,
            loan_type=loan_type,
            emi_amount=emi_amount,
            transaction_status=transaction_status,
            channel=channel,
            kyc_status=kyc_status,
            transaction_hour=transaction_hour,
            transaction_date=transaction_date,
            transaction_time=transaction_time,
            window_metrics=window_metrics,
            ingestion_ts=now_ts,
            ieee_features=extract_ieee_cis_raw_fields(payload),
            pca_features={},
        )
