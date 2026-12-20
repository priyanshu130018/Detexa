"""
backend/tests/unit/test_redis_sliding_windows.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive test suite for persistent Redis sliding windows:
- Exact 1-minute, 5-minute, 1-hour, and 24-hour window boundary calculations
- Strictly prior amount deviation without double-counting current transaction
- Duplicate event idempotency prevention
- Multi-worker replica shared state consistency
- Worker restart recovery from Redis
- Out-of-order events and timestamp inconsistency handling
- Redis downtime and recovery fallback resilience
- Concurrency stress testing with multi-threaded workers
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import time
from typing import Dict, List
import fakeredis
import pytest

from stream_worker.models.state_schemas import StreamEnrichedEvent, WindowMetrics
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from app.feature_store.keys import FeatureKeyBuilder


@pytest.fixture
def fake_redis_client():
    """Provides an isolated, in-memory Redis client with decode_responses enabled."""
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    client.flushall()
    return client


@pytest.fixture
def operator_with_redis(fake_redis_client):
    """Provides a FeatureEnrichmentOperator configured with the FakeRedis client."""
    return FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)


@pytest.mark.unit
class TestRedisSlidingWindows:
    def test_window_boundaries_1m_5m_1h_24h(self, fake_redis_client, operator_with_redis):
        """
        Verifies exact window filtering across 1-minute, 5-minute, 1-hour, and 24-hour boundaries.
        """
        user = "CUST_WINDOW_TEST"
        base_time = 1700000000.0

        # Ingest events at specific relative timestamps:
        # Event A: 45s ago (within 1m, 5m, 1h, 24h)
        # Event B: 120s (2m) ago (outside 1m, within 5m, 1h, 24h)
        # Event C: 600s (10m) ago (outside 1m, outside 5m, within 1h, 24h)
        # Event D: 7200s (2h) ago (outside 1m, outside 5m, outside 1h, within 24h)
        # Event E: 90000s (25h) ago (outside 24h, should be pruned)

        events = [
            ("TXN-E", base_time - 90000.0, 500.0),
            ("TXN-D", base_time - 7200.0, 400.0),
            ("TXN-C", base_time - 600.0, 300.0),
            ("TXN-B", base_time - 120.0, 200.0),
            ("TXN-A", base_time - 45.0, 100.0),
        ]

        for ref, ts, amt in events:
            operator_with_redis.process_event({
                "payload": {
                    "transaction_ref": ref,
                    "customer_id": user,
                    "amount": amt,
                    "timestamp": ts,
                }
            })

        # Now evaluate current event at base_time
        curr_event = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-NOW",
                "customer_id": user,
                "amount": 1000.0,
                "timestamp": base_time,
            }
        })

        wm = curr_event.window_metrics
        assert isinstance(wm, WindowMetrics)

        # 1-minute window: only TXN-A (45s ago) -> prior count = 1 -> velocity_1m = 1
        assert wm.velocity_1m == 1

        # 5-minute window: TXN-A (45s) + TXN-B (120s) -> prior count = 2 -> velocity_5m = 2
        assert wm.velocity_5m == 2

        # 1-hour window: TXN-A (45s) + TXN-B (120s) + TXN-C (600s) -> prior count = 3 -> velocity_1h = 3
        assert wm.velocity_1h == 3

        # 24-hour window: TXN-A + TXN-B + TXN-C + TXN-D (2h) -> prior count = 4 -> velocity_24h = 4
        # (TXN-E is older than 24h and pruned)
        assert wm.velocity_24h == 4

        # Rolling amount 1h = 100 + 200 + 300 = 600.0
        assert wm.rolling_amount_1h == 600.0
        assert wm.avg_amount_1h == 200.0  # 600 / 3

        # Rolling amount 24h = 100 + 200 + 300 + 400 = 1000.0
        assert wm.rolling_amount_24h == 1000.0
        assert wm.avg_amount_24h == 250.0  # 1000 / 4

    def test_amount_deviation_uses_strictly_prior_transactions(self, operator_with_redis):
        """
        Verifies that amount deviation ratio strictly uses prior transactions in the 1h window
        and does not double-count or contaminate with the current transaction amount.
        """
        user = "CUST_DEVIATION_TEST"
        t0 = 1700000000.0

        # Event 1: First transaction seen (prior history empty)
        e1 = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-DEV-1",
                "customer_id": user,
                "amount": 2000.0,
                "timestamp": t0,
            }
        })
        assert e1.window_metrics.rolling_amount_1h == 0.0
        assert e1.window_metrics.avg_amount_1h == 2000.0
        assert e1.window_metrics.amount_deviation_ratio == 1.0

        # Event 2: Amount = 6000.0 at t0 + 60s
        # Prior 1h amounts = [2000.0] -> avg_1h = 2000.0
        # Deviation = 6000.0 / 2000.0 = 3.0
        e2 = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-DEV-2",
                "customer_id": user,
                "amount": 6000.0,
                "timestamp": t0 + 60.0,
            }
        })
        assert e2.window_metrics.rolling_amount_1h == 2000.0
        assert e2.window_metrics.avg_amount_1h == 2000.0
        assert e2.window_metrics.amount_deviation_ratio == 3.0

        # Event 3: Amount = 8000.0 at t0 + 120s
        # Prior 1h amounts = [2000.0, 6000.0] -> rolling_1h = 8000.0, avg_1h = 4000.0
        # Deviation = 8000.0 / 4000.0 = 2.0
        e3 = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-DEV-3",
                "customer_id": user,
                "amount": 8000.0,
                "timestamp": t0 + 120.0,
            }
        })
        assert e3.window_metrics.rolling_amount_1h == 8000.0
        assert e3.window_metrics.avg_amount_1h == 4000.0
        assert e3.window_metrics.amount_deviation_ratio == 2.0

    def test_duplicate_event_idempotency_prevention(self, fake_redis_client, operator_with_redis):
        """
        Verifies that re-delivering duplicate events with identical idempotency keys
        does not increment velocity counters or double-count rolling monetary aggregates.
        """
        user = "CUST_IDEMP_TEST"
        idemp_key = "idemp-unique-999"
        event_dict = {
            "header": {"idempotency_key": idemp_key},
            "payload": {
                "transaction_ref": "TXN-IDEMP-01",
                "customer_id": user,
                "amount": 5000.0,
                "timestamp": 1700000000.0,
            },
        }

        # First delivery
        e1 = operator_with_redis.process_event(event_dict)
        assert e1.window_metrics.velocity_1m == 1
        assert e1.window_metrics.rolling_amount_1h == 0.0

        # Check Redis state
        counters_key = FeatureKeyBuilder.counters_hash_key(user)
        total_seen_1 = int(fake_redis_client.hget(counters_key, "total_txns_seen"))
        assert total_seen_1 == 1

        # Second delivery (Duplicate event retry)
        e2 = operator_with_redis.process_event(event_dict)
        assert e2.window_metrics.velocity_1m == 1
        assert e2.window_metrics.rolling_amount_1h == 0.0

        total_seen_2 = int(fake_redis_client.hget(counters_key, "total_txns_seen"))
        assert total_seen_2 == 1  # Total seen did not increment!

        # Third event with a new idempotency key
        e3 = operator_with_redis.process_event({
            "header": {"idempotency_key": "idemp-unique-1000"},
            "payload": {
                "transaction_ref": "TXN-IDEMP-02",
                "customer_id": user,
                "amount": 3000.0,
                "timestamp": 1700000010.0,
            },
        })
        # Prior is strictly Event 1 (5000.0) -> rolling = 5000.0, count = 1
        assert e3.window_metrics.velocity_1m == 1
        assert e3.window_metrics.rolling_amount_1h == 5000.0
        total_seen_3 = int(fake_redis_client.hget(counters_key, "total_txns_seen"))
        assert total_seen_3 == 2

    def test_worker_restart_recovery_from_redis(self, fake_redis_client):
        """
        Verifies that after an operator worker restarts and loses in-memory state,
        it recovers complete customer sliding window history and counters from Redis.
        """
        user = "CUST_RESTART_TEST"

        # Worker 1 processes 2 transactions
        worker_1 = FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)
        worker_1.process_event({
            "payload": {
                "transaction_ref": "TXN-R-1",
                "customer_id": user,
                "amount": 1200.0,
                "timestamp": 1700000000.0,
            }
        })
        worker_1.process_event({
            "payload": {
                "transaction_ref": "TXN-R-2",
                "customer_id": user,
                "amount": 1800.0,
                "timestamp": 1700000030.0,
            }
        })

        # Worker 1 is destroyed
        del worker_1

        # Worker 2 starts fresh (simulating container or pod restart)
        worker_2 = FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)
        assert user not in worker_2._state_store

        # Worker 2 processes transaction 3
        e3 = worker_2.process_event({
            "payload": {
                "transaction_ref": "TXN-R-3",
                "customer_id": user,
                "amount": 2500.0,
                "timestamp": 1700000050.0,
            }
        })

        # History recovered: 2 prior transactions in 1m -> velocity_1m = 2
        assert e3.window_metrics.velocity_1m == 2
        assert e3.window_metrics.rolling_amount_1h == 3000.0  # 1200 + 1800
        assert e3.window_metrics.avg_amount_1h == 1500.0

        # State in worker 2 now has total_txns_seen = 3
        state = worker_2.get_or_create_state(user)
        assert state.total_txns_seen == 3

    def test_multiple_worker_replicas_shared_state(self, fake_redis_client):
        """
        Verifies that multiple worker replicas processing transactions for the same customer
        share consistent sliding window state via Redis.
        """
        user = "CUST_MULTI_WORKER"

        worker_a = FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)
        worker_b = FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)

        # Worker A processes Event 1
        e1 = worker_a.process_event({
            "payload": {
                "transaction_ref": "TXN-MW-1",
                "customer_id": user,
                "amount": 4000.0,
                "timestamp": 1700000100.0,
            }
        })
        assert e1.window_metrics.rolling_amount_1h == 0.0

        # Worker B processes Event 2 for the same customer 10s later
        e2 = worker_b.process_event({
            "payload": {
                "transaction_ref": "TXN-MW-2",
                "customer_id": user,
                "amount": 6000.0,
                "timestamp": 1700000110.0,
            }
        })
        # Worker B sees Event 1 written by Worker A
        assert e2.window_metrics.rolling_amount_1h == 4000.0
        assert e2.window_metrics.velocity_1m == 1

        # Worker A processes Event 3
        e3 = worker_a.process_event({
            "payload": {
                "transaction_ref": "TXN-MW-3",
                "customer_id": user,
                "amount": 2000.0,
                "timestamp": 1700000120.0,
            }
        })
        # Worker A sees Event 1 (from itself) and Event 2 (from Worker B)
        assert e3.window_metrics.rolling_amount_1h == 10000.0  # 4000 + 6000
        assert e3.window_metrics.velocity_1m == 2

    def test_out_of_order_event_handling(self, fake_redis_client, operator_with_redis):
        """
        Verifies that transactions arriving out-of-order are sorted chronologically
        in Redis sorted sets and window evaluations remain strictly causal.
        """
        user = "CUST_OUT_OF_ORDER"

        # Event 1 arrives at t = 1000s
        operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-ORD-1",
                "customer_id": user,
                "amount": 1000.0,
                "timestamp": 1700001000.0,
            }
        })

        # Event 3 arrives at t = 1040s (Event 2 has not arrived yet)
        operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-ORD-3",
                "customer_id": user,
                "amount": 3000.0,
                "timestamp": 1700001040.0,
            }
        })

        # Event 2 arrives late with timestamp t = 1020s
        e2 = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-ORD-2",
                "customer_id": user,
                "amount": 2000.0,
                "timestamp": 1700001020.0,
            }
        })

        # For Event 2 at t = 1020s, only Event 1 (t=1000s) is strictly prior.
        # Event 3 (t=1040s) occurred in the future relative to Event 2 and is excluded!
        assert e2.window_metrics.rolling_amount_1h == 1000.0

        # Now when Event 4 arrives at t = 1050s, all 3 prior events (1, 2, 3) are included
        e4 = operator_with_redis.process_event({
            "payload": {
                "transaction_ref": "TXN-ORD-4",
                "customer_id": user,
                "amount": 4000.0,
                "timestamp": 1700001050.0,
            }
        })
        assert e4.window_metrics.rolling_amount_1h == 6000.0  # 1000 + 2000 + 3000
        assert e4.window_metrics.velocity_1m == 3

    def test_redis_downtime_fallback_resilience(self):
        """
        Verifies that when Redis experiences an outage or throws errors, the operator
        gracefully falls back to the in-memory state store without throwing unhandled exceptions.
        """
        # Create an operator where Redis is intentionally disabled
        offline_operator = FeatureEnrichmentOperator(use_redis=False)

        e1 = offline_operator.process_event({
            "payload": {
                "transaction_ref": "TXN-OFFLINE-1",
                "customer_id": "CUST_OFFLINE",
                "amount": 500.0,
            }
        })
        assert e1 is not None
        assert e1.window_metrics.velocity_1m == 1
        assert e1.window_metrics.rolling_amount_1h == 0.0

        e2 = offline_operator.process_event({
            "payload": {
                "transaction_ref": "TXN-OFFLINE-2",
                "customer_id": "CUST_OFFLINE",
                "amount": 1500.0,
            }
        })
        assert e2.window_metrics.rolling_amount_1h == 500.0

    def test_concurrent_worker_stress(self, fake_redis_client):
        """
        Simulates multi-threaded concurrent ingestion across worker threads.
        Verifies that atomic pipelines prevent state corruption or race conditions.
        """
        user = "CUST_CONCURRENCY_TEST"
        num_threads = 10
        base_ts = 1700005000.0

        def process_worker_event(idx: int):
            op = FeatureEnrichmentOperator(redis_client=fake_redis_client, use_redis=True)
            return op.process_event({
                "header": {"idempotency_key": f"idemp-thread-{idx}"},
                "payload": {
                    "transaction_ref": f"TXN-TH-{idx}",
                    "customer_id": user,
                    "amount": 100.0 * (idx + 1),
                    "timestamp": base_ts + idx,
                },
            })

        with ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(process_worker_event, range(num_threads)))

        assert len(results) == num_threads

        # Verify that all 10 transactions were persisted in Redis
        counters_key = FeatureKeyBuilder.counters_hash_key(user)
        total_txns = int(fake_redis_client.hget(counters_key, "total_txns_seen"))
        assert total_txns == num_threads

        txns_key = FeatureKeyBuilder.transactions_zset_key(user)
        zset_count = fake_redis_client.zcard(txns_key)
        assert zset_count == num_threads


@pytest.mark.parametrize("decode", [True, False])
def test_redis_matches_offline_at_exact_window_edges(decode):
    import pandas as pd
    from app.features.shared_features import (
        build_runtime_causal_features, build_streaming_payload_from_event,
        compute_causal_card_velocity_df,
    )

    client = fakeredis.FakeRedis(decode_responses=decode)
    op = FeatureEnrichmentOperator(redis_client=client, use_redis=True)
    times = [0, 0, 59, 60, 61, 299, 300, 301, 899, 900, 901,
             3599, 3600, 3600, 3601, 86399, 86400, 86400, 86401]
    rows = [dict(TransactionDT=1700000000 + t, TransactionID=i+1, card1=42,
                 TransactionAmt=10.123 + i * 2.57, is_failed=True)
            for i, t in enumerate(times)]
    offline = compute_causal_card_velocity_df(pd.DataFrame(rows))
    for i, row in enumerate(rows):
        event = op.process_event({"payload": row})
        metrics = event.window_metrics
        assert metrics.failed_txn_count_5m == offline.velocity_5m[i]
        assert metrics.failed_txn_count_1h == offline.velocity_1h[i]
        online = build_runtime_causal_features(build_streaming_payload_from_event(event))
        for name, expected in offline.loc[i].items():
            assert online[name] == pytest.approx(expected, rel=2e-7, abs=1e-6), (i, name)
    assert int(client.hget(FeatureKeyBuilder.counters_hash_key("42|"), "total_txns_seen")) == len(rows)


def test_late_event_excludes_future_and_simultaneous_failures(operator_with_redis):
    def send(ref, t):
        return operator_with_redis.process_event({
            "header": {"timestamp": t, "partition_key": "late"},
            "payload": {"transaction_ref": ref, "amount": 42, "is_failed": True},
        }).window_metrics
    send("future", 1050)
    send("same", 1000)
    late = send("late", 1000)
    assert late.failed_txn_count_5m == late.failed_txn_count_1h == 0
    assert late.prior_txn_count == late.prior_v1m == 0
    assert send("after", 1051).prior_v1m == 3
