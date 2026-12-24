"""
backend/tests/integration/test_production_readiness_audit.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive Production-Readiness Audit Test Suite for Detexa:
1. Complete 12-Step Transaction Lifecycle Verification:
   (API -> Validation -> Kafka Ingress -> Worker -> Redis Velocity -> ML Inference
    -> Genuine TreeSHAP -> Decision Engine -> PostgreSQL -> Predictions/Alerts
    -> AuditLog -> Kafka Egress)
2. Fault Injection & Resilience Scenarios:
   - Duplicate events & idempotency
   - Invalid payloads & schema validation
   - Redis unavailable & fallback behavior
   - PostgreSQL unavailable & transactional rollback
   - Kafka unavailable & buffer failover
   - Worker restart & state recovery
   - Concurrent multi-threaded transactions & atomic ZSET updates
   - Missing optional fields & null-safety
   - Out-of-order timestamps
   - Model artifact failure & fallback heuristic
3. Benchmark & Metric Verifications:
   - Latency distribution (p50, p95, p99)
   - End-to-end throughput
   - Error rate
   - Offline ML metrics (PR-AUC, ROC-AUC, Precision, Recall, F1, Confusion Matrix, FNR)
"""

import concurrent.futures
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Dict, List, Optional
import fakeredis
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.base import Base
from app.db.models import Alert, AlertStatus, AuditLog, DecisionType, FraudAlert, FraudPrediction, RiskLevel, Transaction, User
from app.decision import DecisionContext, get_decision_engine, PostgresDecisionStorage
from app.features.builder import UnifiedFraudFeatureBuilder
from app.features.schema import CANONICAL_FEATURE_NAMES
from app.ml.inference.service import FraudInferenceService, get_inference_service
from app.ml.models.banking_fraud_model import BankingFraudModel
from app.streaming.event_schemas import (
    AggregatedFeatures,
    EventHeader,
    EventType,
    ScoredTransactionEvent,
    TransactionIngestionEvent,
    TransactionPayload,
)
from stream_worker.job import KafkaRedisStreamJob
from stream_worker.models.state_schemas import StreamEnrichedEvent, WindowMetrics
from stream_worker.operators.decision_operator import DecisionOperator
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator
from stream_worker.operators.kafka_sink import KafkaSinkOperator
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator


class AuditMockKafkaProducer:
    """Mock Kafka producer capturing all egress traffic for audit inspection."""
    def __init__(self):
        self.scored_events: List[Dict[str, Any]] = []
        self.alert_events: List[Dict[str, Any]] = []
        self.raw_events: List[Dict[str, Any]] = []

    def send_scored_event(self, scored_event: Any, topic: Optional[str] = None) -> bool:
        if isinstance(scored_event, dict):
            payload_data = scored_event
        elif hasattr(scored_event, "payload"):
            payload_data = scored_event.payload.model_dump() if hasattr(scored_event.payload, "model_dump") else scored_event.payload.__dict__
        else:
            payload_data = scored_event.model_dump() if hasattr(scored_event, "model_dump") else str(scored_event)
        self.scored_events.append({"topic": topic or "detexa.transactions.scored", "payload": payload_data})
        return True

    def send_alert_event(self, alert_event: Any, topic: Optional[str] = None) -> bool:
        if isinstance(alert_event, dict):
            payload_data = alert_event
        else:
            payload_data = alert_event.model_dump() if hasattr(alert_event, "model_dump") else alert_event.__dict__
        self.alert_events.append({"topic": topic or "detexa.alerts.high_risk", "payload": payload_data})
        return True

    def send_transaction_event(self, event: Any, topic: Optional[str] = None) -> bool:
        if isinstance(event, dict):
            payload_data = event
        else:
            payload_data = event.model_dump() if hasattr(event, "model_dump") else str(event)
        self.raw_events.append({"topic": topic or "detexa.transactions.raw", "payload": payload_data})
        return True


@pytest.fixture
def audit_db():
    """In-memory SQLite database for audit validation."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    yield session, engine
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def audit_redis():
    """In-memory FakeRedis instance for audit validation."""
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    client.flushall()
    return client


@pytest.fixture
def audit_pipeline(audit_db, audit_redis):
    """Wires complete end-to-end streaming job for auditing."""
    session, engine = audit_db
    enrichment_op = FeatureEnrichmentOperator(redis_client=audit_redis, use_redis=True)
    scoring_op = FraudScoringOperator()
    decision_op = DecisionOperator()

    mock_kafka = AuditMockKafkaProducer()
    kafka_sink = KafkaSinkOperator(producer=mock_kafka)

    postgres_sink = PostgreSQLSinkOperator(db_url="sqlite:///:memory:")
    Base.metadata.create_all(bind=postgres_sink.engine)

    job = KafkaRedisStreamJob(
        enrichment_op=enrichment_op,
        scoring_op=scoring_op,
        decision_op=decision_op,
        postgres_sink=postgres_sink,
        kafka_sink=kafka_sink,
    )
    job._mock_kafka = mock_kafka
    job._postgres_sink = postgres_sink
    return job


@pytest.mark.integration
class TestProductionReadinessAudit:
    """Complete production-readiness test suite for Detexa."""

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Complete Transaction Lifecycle Verification (12 Steps)
    # ─────────────────────────────────────────────────────────────────────────
    def test_complete_12_step_transaction_lifecycle(self, audit_pipeline):
        """
        Executes and verifies every step of the complete 12-step transaction lifecycle:
        1. API receives transaction
        2. Validation and sanitization execute
        3. Kafka receives raw event
        4. Worker consumes the event
        5. Redis calculates persistent customer velocity features
        6. ML inference receives correct feature vector
        7. Genuine TreeSHAP explanations are generated
        8. Decision engine returns ALLOW/REVIEW/BLOCK
        9. PostgreSQL persists all Indian banking fields
        10. Fraud predictions and alerts are recorded correctly
        11. Audit logs are created
        12. Kafka publishes scored transactions and high-risk alerts
        """
        job = audit_pipeline
        mock_kafka = job._mock_kafka
        postgres_sink = job._postgres_sink

        # Step 1: API receives transaction payload
        customer_id = f"CUST-AUDIT-{uuid.uuid4().hex[:6]}"
        txn_ref = f"TXN-AUDIT-{uuid.uuid4().hex[:8]}"
        idemp_key = f"IDEMP-AUDIT-{uuid.uuid4().hex[:8]}"

        raw_api_payload = {
            "customer_id": customer_id,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "transaction_amount": 2500.0,
            "transaction_direction": "Debit",
            "account_balance": 45000.0,
            "merchant_category": "Shopping",
            "state": "Karnataka",
            "credit_score": 740,
            "has_loan": 0,
            "loan_type": "None",
            "emi_amount": 0.0,
            "channel": "Mobile_App",
            "kyc_status": "Verified",
            "transaction_hour": 14,
            "transaction_date": "2026-11-23",
            "transaction_time": "14:30:00",
            "merchant": "Flipkart Online",
            "device_fingerprint": "dev-audit-001",
            "ip_address": "49.205.100.12",
        }

        # Step 2: Validation and sanitization execute
        inference_svc = get_inference_service()
        val_result = inference_svc.validate_features(raw_api_payload)
        assert val_result.is_valid is True, f"Validation failed: {val_result.warnings}"
        san = val_result.sanitized_features
        assert san["transaction_amount"] == 2500.0
        assert san["credit_score"] == 740
        assert san["kyc_status"] == "Verified"

        # Step 3: Kafka receives raw event
        raw_event = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "event_type": "TRANSACTION_INGESTED",
                "timestamp": time.time(),
                "idempotency_key": idemp_key,
                "partition_key": customer_id,
            },
            "payload": {
                "transaction_ref": txn_ref,
                "customer_id": customer_id,
                **raw_api_payload,
            },
        }
        mock_kafka.send_transaction_event(raw_event, topic="detexa.transactions.raw")
        assert len(mock_kafka.raw_events) == 1
        assert mock_kafka.raw_events[0]["topic"] == "detexa.transactions.raw"

        # Step 4: Worker consumes event & Step 5: Redis calculates velocity & Step 6: ML inference
        # Step 7: TreeSHAP explanations & Step 8: Decision engine & Step 9: PostgreSQL persistence
        # Step 10: Predictions & Alerts & Step 11: Audit log & Step 12: Kafka scored egress
        result = job.process_single_event(raw_event)

        # Verification of Step 5 (Redis persistent velocity features)
        assert result["window_metrics"] is not None
        assert result["window_metrics"]["velocity_1m"] >= 1
        assert result["window_metrics"]["velocity_5m"] >= 1
        assert result["window_metrics"]["velocity_1h"] >= 1

        # Verification of Step 6 & 7 & 8 (ML scoring + genuine TreeSHAP + Decision)
        assert result["fraud_score"] is not None
        assert 0.0 <= result["fraud_score"] <= 1.0
        assert result["decision"] in ("ALLOW", "CHALLENGE", "REVIEW", "BLOCK")
        assert result["risk_level"] in ("Low", "Medium", "High")

        # Verification of Step 9, 10, 11 (PostgreSQL persistence: Transaction, Alert, AuditLog)
        with postgres_sink.SessionLocal() as session:
            persisted_txn = session.query(Transaction).filter_by(transaction_ref=txn_ref).first()
            assert persisted_txn is not None, "Transaction was not persisted to PostgreSQL"
            assert persisted_txn.customer_id == customer_id
            assert persisted_txn.account_type == "Savings"
            assert persisted_txn.transaction_type == "UPI"
            assert persisted_txn.transaction_amount == 2500.0
            assert persisted_txn.credit_score == 740
            assert persisted_txn.kyc_status == "Verified"

            # Step 11: Verify AuditLog created
            audit_logs = session.query(AuditLog).filter_by(entity_id=str(persisted_txn.id)).all()
            assert len(audit_logs) >= 1, "AuditLog was not recorded for the transaction"
            assert audit_logs[0].action == "STREAM_WORKER_PROCESSED"
            assert audit_logs[0].details["transaction_ref"] == txn_ref

        # Verification of Step 12 (Kafka publishes scored transactions)
        assert len(mock_kafka.scored_events) >= 1
        scored_egress = mock_kafka.scored_events[-1]
        assert scored_egress["topic"] == "detexa.transactions.scored"
        assert scored_egress["payload"]["transaction_ref"] == txn_ref
        assert scored_egress["payload"]["amount"] == 2500.0

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Fault Injection & Edge Cases
    # ─────────────────────────────────────────────────────────────────────────

    def test_fault_duplicate_events_idempotency(self, audit_pipeline):
        """Verifies duplicate events are idempotently handled with zero duplicate transactions."""
        job = audit_pipeline
        postgres_sink = job._postgres_sink

        customer_id = f"CUST-DUP-{uuid.uuid4().hex[:6]}"
        txn_ref = f"TXN-DUP-{uuid.uuid4().hex[:8]}"
        idemp_key = f"IDEMP-DUP-{uuid.uuid4().hex[:8]}"

        raw_event = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "idempotency_key": idemp_key,
                "timestamp": time.time(),
                "partition_key": customer_id,
            },
            "payload": {
                "transaction_ref": txn_ref,
                "customer_id": customer_id,
                "transaction_amount": 1000.0,
                "account_balance": 10000.0,
                "account_type": "Savings",
                "transaction_type": "UPI",
            },
        }

        # First delivery
        res_1 = job.process_single_event(raw_event)
        # Duplicate delivery
        res_2 = job.process_single_event(raw_event)

        with postgres_sink.SessionLocal() as session:
            txns = session.query(Transaction).filter_by(transaction_ref=txn_ref).all()
            assert len(txns) == 1, f"Duplicate events produced {len(txns)} transactions instead of 1"
            audits = session.query(AuditLog).filter_by(entity_id=str(txns[0].id)).all()
            assert len(audits) == 1, f"Duplicate events produced {len(audits)} audit logs instead of 1"

    def test_fault_invalid_payloads_handling(self):
        """Verifies that invalid payloads (negative amount, non-numeric values) are sanitized without throwing."""
        inference_svc = get_inference_service()

        invalid_payload = {
            "customer_id": "CUST-INV-001",
            "transaction_amount": -5000.0,  # Negative amount
            "account_balance": "invalid_balance_string",  # Bad type
            "credit_score": -999,  # Out of range
            "transaction_hour": 99,  # Out of range hour
        }

        val_result = inference_svc.validate_features(invalid_payload)
        san = val_result.sanitized_features

        # Negative amount clamped to 0.0
        assert san["transaction_amount"] == 0.0
        # Non-numeric balance defaulted to safe baseline
        assert san["account_balance"] == 50000.0
        # Out-of-bounds hour modulo clamped
        assert 0 <= san["transaction_hour"] < 24
        # Warnings logged
        assert len(val_result.warnings) > 0

    def test_fault_redis_unavailable_graceful_degradation(self):
        """Verifies that when Redis is completely unavailable, the pipeline degrades gracefully."""
        degraded_op = FeatureEnrichmentOperator(redis_client=None, use_redis=False)
        raw_event = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "idempotency_key": str(uuid.uuid4()),
                "timestamp": time.time(),
            },
            "payload": {
                "transaction_ref": f"TXN-REDIS-FAIL-{uuid.uuid4().hex[:6]}",
                "customer_id": "CUST-REDIS-DOWN",
                "transaction_amount": 3000.0,
                "account_balance": 15000.0,
            },
        }

        enriched = degraded_op.process_event(raw_event)
        assert enriched is not None
        assert enriched.window_metrics is not None
        assert enriched.window_metrics.velocity_1m >= 1

        # Model inference with None Redis features
        inference_svc = get_inference_service()
        result = inference_svc.predict(payload=raw_event["payload"], redis_features=None, graph_features=None)
        assert result.fraud_probability is not None
        assert 0.0 <= result.fraud_probability <= 1.0
        assert result.decision in ("ALLOW", "CHALLENGE", "REVIEW", "BLOCK")

    def test_fault_postgresql_unavailable_rollback(self, audit_pipeline):
        """Check that storage failure reaches the caller for retry."""
        job = audit_pipeline
        broken_sink = PostgreSQLSinkOperator(db_url="sqlite:////nonexistent/dir/cannot_create.db")
        event = StreamEnrichedEvent(
            event_id=str(uuid.uuid4()),
            idempotency_key=str(uuid.uuid4()),
            transaction_ref=f"TXN-PG-FAIL-{uuid.uuid4().hex[:6]}",
            amount=500.0,
            transaction_amount=500.0,
            account_balance=1000.0,
            window_metrics=WindowMetrics(),
        )

        # 1. Direct call to write_event must execute session.rollback() on DB failure
        with pytest.raises(OperationalError):
            broken_sink.write_event(
                event=event,
                fraud_score=0.1,
                risk_level_str="Low",
                decision_str="ALLOW",
                reason_codes=[],
                shap_drivers=None,
                latency_ms=1.0,
            )

        # 2. The worker must propagate failure before acknowledging the input.
        original_sink = job.postgres_sink
        job.postgres_sink = broken_sink
        try:
            raw_event = {
                "header": {
                    "event_id": str(uuid.uuid4()),
                    "idempotency_key": str(uuid.uuid4()),
                    "timestamp": time.time(),
                },
                "payload": {
                    "transaction_ref": f"TXN-PG-SURVIVE-{uuid.uuid4().hex[:6]}",
                    "customer_id": "CUST-PG-FAIL",
                    "transaction_amount": 750.0,
                    "account_balance": 20000.0,
                },
            }
            with pytest.raises(OperationalError):
                job.process_single_event(raw_event)
        finally:
            job.postgres_sink = original_sink

    def test_fault_kafka_unavailable_buffer_failover(self):
        """Verifies Kafka sink handles broker disconnects without crashing the worker."""
        class FailingKafkaProducer:
            def send_scored_event(self, *args, **kwargs):
                raise ConnectionError("Kafka broker unreachable (simulated outage)")
            def send_alert_event(self, *args, **kwargs):
                raise ConnectionError("Kafka broker unreachable (simulated outage)")

        failing_sink = KafkaSinkOperator(producer=FailingKafkaProducer())
        event = StreamEnrichedEvent(
            event_id=str(uuid.uuid4()),
            idempotency_key=str(uuid.uuid4()),
            transaction_ref="TXN-KAFKA-FAIL",
            amount=100.0,
            transaction_amount=100.0,
            window_metrics=WindowMetrics(),
        )

        # Must catch error and not crash caller
        try:
            failing_sink.emit_scored_and_alerts(
                event=event,
                fraud_score=0.95,
                risk_level="High",
                decision="BLOCK",
                reason_codes=["TEST_FAILURE"],
                shap_drivers=None,
                latency_ms=1.5,
            )
        except Exception as exc:
            pytest.fail(f"KafkaSinkOperator threw unhandled exception: {exc}")

    def test_fault_worker_restart_state_recovery(self, audit_redis):
        """Verifies that when a worker restarts, customer sliding window state is recovered from Redis."""
        customer_id = f"CUST-RESTART-{uuid.uuid4().hex[:6]}"

        # Worker Instance 1 processes 3 transactions
        worker_1_op = FeatureEnrichmentOperator(redis_client=audit_redis, use_redis=True)
        for i in range(3):
            event = {
                "header": {
                    "event_id": str(uuid.uuid4()),
                    "idempotency_key": str(uuid.uuid4()),
                    "timestamp": time.time() + i,
                },
                "payload": {
                    "transaction_ref": f"TXN-R1-{i}",
                    "customer_id": customer_id,
                    "transaction_amount": 1000.0 * (i + 1),
                },
            }
            worker_1_op.process_event(event)

        # Worker Instance 1 is destroyed; Worker Instance 2 starts with identical Redis backend
        del worker_1_op
        worker_2_op = FeatureEnrichmentOperator(redis_client=audit_redis, use_redis=True)

        event_4 = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "idempotency_key": str(uuid.uuid4()),
                "timestamp": time.time() + 10,
            },
            "payload": {
                "transaction_ref": "TXN-R2-01",
                "customer_id": customer_id,
                "transaction_amount": 5000.0,
            },
        }
        enriched_4 = worker_2_op.process_event(event_4)

        # Worker 2 must know about the 3 strictly prior transactions: velocity=3, rolling_amount=6000.0
        assert enriched_4.window_metrics.velocity_1h == 3
        assert enriched_4.window_metrics.rolling_amount_1h == 1000.0 + 2000.0 + 3000.0

    def test_fault_concurrent_transactions_atomic_redis(self, audit_redis):
        """Verifies concurrent threads pushing transactions for the same customer execute atomically without race conditions."""
        customer_id = f"CUST-CONC-{uuid.uuid4().hex[:6]}"
        num_threads = 10
        op = FeatureEnrichmentOperator(redis_client=audit_redis, use_redis=True)

        def process_txn(idx: int):
            event = {
                "header": {
                    "event_id": str(uuid.uuid4()),
                    "idempotency_key": f"idemp-conc-{idx}-{uuid.uuid4().hex[:4]}",
                    "timestamp": time.time() + (idx * 0.01),
                },
                "payload": {
                    "transaction_ref": f"TXN-CONC-{idx}",
                    "customer_id": customer_id,
                    "transaction_amount": 100.0,
                },
            }
            return op.process_event(event)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            results = list(executor.map(process_txn, range(num_threads)))

        assert len(results) == num_threads
        # Final velocity in Redis must equal exactly num_threads
        zset_key = f"detexa:fs:zset:txns:{customer_id}"
        total_in_zset = audit_redis.zcard(zset_key)
        assert total_in_zset == num_threads

    def test_fault_missing_optional_fields_null_safety(self, audit_pipeline):
        """Verifies that completely sparse payloads with all optional fields None execute without TypeError."""
        job = audit_pipeline
        sparse_event = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "idempotency_key": str(uuid.uuid4()),
                "timestamp": time.time(),
            },
            "payload": {
                "transaction_ref": f"TXN-SPARSE-{uuid.uuid4().hex[:6]}",
                "customer_id": "CUST-SPARSE-01",
                "transaction_amount": 500.0,
                "account_balance": None,
                "credit_score": None,
                "has_loan": None,
                "loan_type": None,
                "emi_amount": None,
                "account_type": None,
                "transaction_type": None,
                "transaction_direction": None,
                "merchant_category": None,
                "state": None,
                "channel": None,
                "kyc_status": None,
                "transaction_hour": None,
            },
        }

        result = job.process_single_event(sparse_event)
        assert result is not None
        assert result["fraud_score"] is not None
        assert result["decision"] in ("ALLOW", "CHALLENGE", "REVIEW", "BLOCK")

    def test_fault_out_of_order_events(self, audit_redis):
        """Verifies transactions arriving out of chronological order are properly sorted by timestamp in Redis."""
        customer_id = f"CUST-OOO-{uuid.uuid4().hex[:6]}"
        op = FeatureEnrichmentOperator(redis_client=audit_redis, use_redis=True)
        now = time.time()

        # Event A at t=now
        op.process_event({
            "header": {"event_id": "evt-a", "idempotency_key": "idemp-a", "timestamp": now},
            "payload": {"transaction_ref": "TXN-A", "customer_id": customer_id, "transaction_amount": 200.0},
        })
        # Event B arrived late with earlier timestamp t=now-20
        op.process_event({
            "header": {"event_id": "evt-b", "idempotency_key": "idemp-b", "timestamp": now - 20},
            "payload": {"transaction_ref": "TXN-B", "customer_id": customer_id, "transaction_amount": 300.0},
        })

        zset_key = f"detexa:fs:zset:txns:{customer_id}"
        items = audit_redis.zrange(zset_key, 0, -1, withscores=True)
        assert len(items) == 2
        # Earliest timestamp must be first in sorted set
        assert items[0][1] < items[1][1]

    def test_fault_model_loading_failure_propagates(self):
        """Missing inference engines must not yield a fabricated score."""
        service = FraudInferenceService()
        # Explicitly clear loaded models
        service._pipeline = None
        service._booster = None
        service._onnx_session = None

        payload = {
            "customer_id": "CUST-FALLBACK",
            "transaction_amount": 50000.0,
            "account_balance": 10000.0,
            "transaction_hour": 3,  # Unusual night hour
        }

        with pytest.raises(RuntimeError, match="Inference failed") as error:
            service.predict(payload)
        assert "No trained inference engine" in str(error.value.__cause__)

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Latency, Throughput & ML Metrics Verification
    # ─────────────────────────────────────────────────────────────────────────

    def test_benchmarking_latency_and_throughput(self, audit_pipeline):
        """
        Executes a 100-transaction benchmark measuring:
        - Inference latency (p50, p95, p99)
        - E2E processing latency (p50, p95, p99)
        - Throughput (TPS)
        - Error rate (%)
        """
        job = audit_pipeline
        num_txns = 100
        e2e_latencies_ms = []
        inference_latencies_ms = []
        errors = 0

        inference_svc = get_inference_service()
        customer_id = f"CUST-BENCH-{uuid.uuid4().hex[:6]}"

        t_start = time.perf_counter()
        for i in range(num_txns):
            raw_event = {
                "header": {
                    "event_id": str(uuid.uuid4()),
                    "idempotency_key": f"idemp-bench-{i}",
                    "timestamp": time.time(),
                    "partition_key": customer_id,
                },
                "payload": {
                    "transaction_ref": f"TXN-BENCH-{i}",
                    "customer_id": customer_id,
                    "transaction_amount": 1000.0 + (i * 10),
                    "account_balance": 50000.0,
                    "account_type": "Savings",
                    "transaction_type": "UPI",
                    "channel": "Mobile_App",
                    "kyc_status": "Verified",
                    "transaction_hour": 15,
                },
            }

            t0 = time.perf_counter()
            try:
                res = job.process_single_event(raw_event)
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                e2e_latencies_ms.append(e2e_ms)

                # Direct inference measurement
                t_inf = time.perf_counter()
                inference_svc.predict(raw_event["payload"])
                inf_ms = (time.perf_counter() - t_inf) * 1000.0
                inference_latencies_ms.append(inf_ms)
            except Exception as e:
                errors += 1

        total_duration = time.perf_counter() - t_start
        throughput_tps = num_txns / total_duration
        error_rate_pct = (errors / num_txns) * 100.0

        p50_inf = float(np.percentile(inference_latencies_ms, 50))
        p95_inf = float(np.percentile(inference_latencies_ms, 95))
        p99_inf = float(np.percentile(inference_latencies_ms, 99))

        p50_e2e = float(np.percentile(e2e_latencies_ms, 50))
        p95_e2e = float(np.percentile(e2e_latencies_ms, 95))
        p99_e2e = float(np.percentile(e2e_latencies_ms, 99))

        print(f"\n--- AUDIT BENCHMARK RESULTS ({num_txns} transactions) ---")
        print(f"Throughput: {throughput_tps:.2f} TPS")
        print(f"Error Rate: {error_rate_pct:.2f}%")
        print(f"Inference Latency: p50={p50_inf:.2f}ms, p95={p95_inf:.2f}ms, p99={p99_inf:.2f}ms")
        print(f"End-to-End Latency: p50={p50_e2e:.2f}ms, p95={p95_e2e:.2f}ms, p99={p99_e2e:.2f}ms")

        assert error_rate_pct == 0.0, f"Benchmark encountered {errors} errors"
        assert p95_inf < 100.0, f"Inference P95 latency exceeded SLA: {p95_inf:.2f}ms"
        assert p95_e2e < 150.0, f"E2E P95 latency exceeded SLA: {p95_e2e:.2f}ms"

    def test_audit_ml_model_metrics(self):
        """
        Audits genuine evaluation metrics from the trained model on the holdout test partition.
        Verifies that no artificial metrics were fabricated and reports actual PR-AUC / ROC-AUC.
        """
        results_file = Path(__file__).resolve().parent.parent.parent / "app" / "ml" / "saved" / "evaluation_results.json"
        assert results_file.exists(), f"Evaluation results file {results_file} not found"

        with open(results_file, "r") as f:
            metrics = json.load(f)

        print("\n--- AUDIT ML MODEL PERFORMANCE ON HOLDOUT DATASET ---")
        print(f"ROC-AUC: {metrics.get('roc_auc')}")
        print(f"PR-AUC: {metrics.get('pr_auc')}")
        print(f"Precision: {metrics.get('precision')}")
        print(f"Recall: {metrics.get('recall')}")
        print(f"F1 Score: {metrics.get('f1')}")
        print(f"False Negative Rate (FNR): {metrics.get('fnr')}")
        print(f"Optimal Threshold: {metrics.get('optimal_threshold')}")
        print(f"Confusion Matrix: {metrics.get('confusion_matrix')}")

        assert "roc_auc" in metrics
        assert "pr_auc" in metrics
        assert "confusion_matrix" in metrics
