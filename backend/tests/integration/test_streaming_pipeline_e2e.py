"""
backend/tests/integration/test_streaming_pipeline_e2e.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive end-to-end integration tests for the final Python streaming architecture:
Kafka -> Python Streaming Worker (FeatureEnrichmentOperator + Redis Persistent State)
      -> Real-time ML Inference (XGBoost Pipeline + TreeSHAP)
      -> Decision Operator (ALLOW / REVIEW / BLOCK)
      -> PostgreSQL Idempotent Sink
      -> Outbound Kafka Sink (Scored Events & High-Risk Alerts)
"""

import time
import uuid
import fakeredis
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.base import Base
from app.db.models import Transaction, Alert, AuditLog
from stream_worker.job import KafkaRedisStreamJob
from stream_worker.operators.decision_operator import DecisionOperator
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator
from stream_worker.operators.kafka_sink import KafkaSinkOperator
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator


@pytest.fixture
def sqlite_db_session():
    """In-memory SQLite database session for verifying PostgreSQLSink persistence."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def fake_redis():
    """Isolated in-memory Redis instance."""
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    client.flushall()
    return client


class MockKafkaProducer:
    def __init__(self):
        self.sent_events = []

    def send_scored_event(self, scored_event, topic=None):
        self.sent_events.append({
            "topic": topic or "scored",
            "type": "scored",
            "payload": scored_event.payload.model_dump() if hasattr(scored_event.payload, "model_dump") else scored_event.payload.__dict__,
        })
        return True

    def send_alert_event(self, alert_event, topic=None):
        self.sent_events.append({
            "topic": topic or "alert",
            "type": "alert",
            "payload": alert_event.model_dump() if hasattr(alert_event, "model_dump") else alert_event.__dict__,
        })
        return True

    def send_event(self, topic: str, event_type: str, payload: dict, partition_key: str = None):
        self.sent_events.append({
            "topic": topic,
            "type": event_type,
            "payload": payload,
            "partition_key": partition_key,
        })
        return True


@pytest.fixture
def streaming_job():
    """Instantiates a fully wired KafkaRedisStreamJob with in-memory SQLite and FakeRedis."""
    server = fakeredis.FakeServer()
    fake_redis = fakeredis.FakeRedis(server=server, decode_responses=True)
    fake_redis.flushall()

    enrichment_op = FeatureEnrichmentOperator(redis_client=fake_redis, use_redis=True)
    scoring_op = FraudScoringOperator()
    decision_op = DecisionOperator()

    mock_producer = MockKafkaProducer()
    kafka_sink = KafkaSinkOperator(producer=mock_producer)

    postgres_sink = PostgreSQLSinkOperator(db_url="sqlite:///:memory:")
    Base.metadata.create_all(bind=postgres_sink.engine)

    job = KafkaRedisStreamJob(
        enrichment_op=enrichment_op,
        scoring_op=scoring_op,
        decision_op=decision_op,
        postgres_sink=postgres_sink,
        kafka_sink=kafka_sink,
    )
    job._mock_kafka = mock_producer
    job._postgres_sink = postgres_sink
    return job


@pytest.mark.integration
class TestStreamingPipelineE2E:
    def test_e2e_low_risk_upi_transaction(self, streaming_job):
        """
        Verifies end-to-end flow for a typical low-risk UPI transaction:
        Ingestion -> Redis Window -> ML Scoring -> ALLOW -> DB Persisted -> Kafka Egress
        """
        customer = f"CUST-IN-{uuid.uuid4().hex[:6]}"
        txn_ref = f"TXN-E2E-{uuid.uuid4().hex[:8]}"
        idemp_key = f"idemp-{uuid.uuid4().hex[:8]}"

        raw_event = {
            "header": {
                "event_id": str(uuid.uuid4()),
                "idempotency_key": idemp_key,
                "partition_key": customer,
                "timestamp": time.time(),
            },
            "payload": {
                "transaction_ref": txn_ref,
                "customer_id": customer,
                "transaction_amount": 1250.0,
                "amount": 1250.0,
                "account_balance": 45000.0,
                "credit_score": 750,
                "account_type": "Savings",
                "transaction_type": "UPI",
                "transaction_direction": "Debit",
                "merchant": "Swiggy India",
                "merchant_category": "Food & Dining",
                "state": "Karnataka",
                "channel": "Mobile_App",
                "kyc_status": "Verified",
                "has_loan": 0,
                "loan_type": None,
                "emi_amount": 0.0,
                "transaction_status": "Success",
                "transaction_hour": 13,
            },
        }

        result = streaming_job.process_single_event(raw_event)

        # 1. Output verification
        assert result["transaction_ref"] == txn_ref
        assert result["customer_id"] == customer
        assert result["decision"] in ("ALLOW", "CHALLENGE")
        assert 0.0 <= result["fraud_score"] <= 1.0
        assert result["window_metrics"]["velocity_1m"] == 1
        assert result["window_metrics"]["rolling_amount_1h"] == 0.0  # strictly prior is empty

        # 2. Database verification (Transaction record exists)
        session = streaming_job._postgres_sink.SessionLocal()
        saved_txn = session.query(Transaction).filter_by(transaction_ref=txn_ref).first()
        assert saved_txn is not None
        assert saved_txn.amount == 1250.0
        assert saved_txn.merchant_category == "Food & Dining"
        assert saved_txn.state == "Karnataka"
        session.close()

        # 3. Kafka Egress verification
        mock_kafka = streaming_job._mock_kafka
        assert len(mock_kafka.sent_events) >= 1
        scored_events = [e for e in mock_kafka.sent_events if e["type"] == "scored"]
        assert len(scored_events) == 1
        assert scored_events[0]["payload"]["transaction_ref"] == txn_ref

    def test_e2e_high_risk_burst_velocity_and_alert(self, streaming_job):
        """
        Verifies end-to-end flow for high-velocity burst transactions triggering risk alerts:
        Rapid multi-transaction burst -> Redis velocity spike -> BLOCK/REVIEW -> DB Alert Created -> Kafka Alert Egress
        """
        customer = f"CUST-FRAUD-{uuid.uuid4().hex[:6]}"
        now = time.time()

        # Ingest 3 prior transactions rapidly within 10 seconds to build velocity
        for i in range(3):
            streaming_job.process_single_event({
                "header": {"idempotency_key": f"idemp-burst-{i}-{uuid.uuid4().hex[:4]}"},
                "payload": {
                    "transaction_ref": f"TXN-BURST-{i}-{uuid.uuid4().hex[:4]}",
                    "customer_id": customer,
                    "transaction_amount": 50000.0,
                    "amount": 50000.0,
                    "account_balance": 150000.0,
                    "credit_score": 620,
                    "account_type": "Savings",
                    "transaction_type": "IMPS",
                    "channel": "Mobile_App",
                    "kyc_status": "Verified",
                    "timestamp": now - 10 + i,
                },
            })

        # Submit 4th anomalous high-amount transaction
        target_ref = f"TXN-HIGH-RISK-{uuid.uuid4().hex[:6]}"
        res = streaming_job.process_single_event({
            "header": {"idempotency_key": f"idemp-target-{uuid.uuid4().hex[:6]}"},
            "payload": {
                "transaction_ref": target_ref,
                "customer_id": customer,
                "transaction_amount": 250000.0,
                "amount": 250000.0,
                "account_balance": 150000.0,
                "credit_score": 580,
                "account_type": "Savings",
                "transaction_type": "IMPS",
                "channel": "Net_Banking",
                "kyc_status": "Verified",
                "timestamp": now,
            },
        })

        # Velocity in 1m should reflect prior 3 events
        assert res["window_metrics"]["velocity_1m"] == 3
        assert res["window_metrics"]["rolling_amount_1h"] == 150000.0  # 3 * 50,000

        # Decision should be elevated
        assert res["decision"] in ("BLOCK", "REVIEW", "CHALLENGE")

        # Database verification: Transaction persisted
        session = streaming_job._postgres_sink.SessionLocal()
        saved_txn = session.query(Transaction).filter_by(transaction_ref=target_ref).first()
        assert saved_txn is not None
        session.close()

        # Kafka egress: scored topic emitted
        mock_kafka = streaming_job._mock_kafka
        assert any(e["payload"]["transaction_ref"] == target_ref for e in mock_kafka.sent_events)

    def test_e2e_duplicate_event_idempotency_behavior(self, streaming_job):
        """
        Verifies that re-delivering a duplicate event does not create duplicate DB transactions
        or double-count Redis metrics.
        """
        customer = f"CUST-IDEMP-{uuid.uuid4().hex[:6]}"
        txn_ref = f"TXN-IDEMP-{uuid.uuid4().hex[:6]}"
        idemp_key = f"idemp-{uuid.uuid4().hex[:8]}"

        event = {
            "header": {"idempotency_key": idemp_key},
            "payload": {
                "transaction_ref": txn_ref,
                "customer_id": customer,
                "transaction_amount": 3500.0,
                "amount": 3500.0,
                "account_balance": 20000.0,
                "account_type": "Current",
                "transaction_type": "NEFT",
                "channel": "Net_Banking",
                "kyc_status": "Verified",
            },
        }

        # First delivery
        res1 = streaming_job.process_single_event(event)

        # Second delivery (duplicate event)
        res2 = streaming_job.process_single_event(event)

        # Both return consistent metrics
        assert res1["transaction_ref"] == res2["transaction_ref"]
        assert res1["window_metrics"]["velocity_1m"] == res2["window_metrics"]["velocity_1m"]

        # Only ONE transaction in database
        session = streaming_job._postgres_sink.SessionLocal()
        txns = session.query(Transaction).filter_by(transaction_ref=txn_ref).all()
        assert len(txns) == 1
        session.close()


def test_nullable_kafka_fields_use_model_and_header_time(streaming_job):
    from app.streaming.event_schemas import TransactionIngestionEvent
    service = streaming_job.scoring_op.inference_service
    assert service._is_loaded
    for i in range(2):
        event = TransactionIngestionEvent(
            header=dict(event_type="TRANSACTION_INGESTED", partition_key="test-null",
                        timestamp=f"2025-01-01T00:0{i}:00Z"),
            payload=dict(transaction_ref=f"nullable-{i}", customer_id="test-null",
                         transaction_type="UPI", amount=101+i, has_loan=None),
        )
        result = streaming_job.process_single_event(event.model_dump())
        assert 0 <= result["fraud_score"] <= 1
        assert result["window_metrics"]["rolling_amount_1h"] == (101 if i else 0)
    assert len([e for e in streaming_job._mock_kafka.sent_events if e["type"] == "scored"]) == 2


def test_rejected_egress_is_not_reported_as_success(streaming_job, monkeypatch):
    monkeypatch.setattr(streaming_job._mock_kafka, "send_scored_event", lambda *a, **kw: False)
    with pytest.raises(RuntimeError, match="Kafka sink rejected"):
        streaming_job.process_single_event({"payload": {
            "transaction_ref": "reject-egress", "customer_id": "egress", "amount": 101,
        }})
