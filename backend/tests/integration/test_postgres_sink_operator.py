"""
backend/tests/integration/test_postgres_sink_operator.py
─────────────────────────────────────────────────────────────────────────────
Integration tests for PostgreSQLSinkOperator:
- Indian banking transaction field persistence
- Dropped PCA columns absence verification
- Idempotency and duplicate prevention
- Foreign key safety and entity resolution (Merchant, Device, IPAddress, User)
- FraudPrediction, FraudAlert, and AuditLog relational integrity
- ACID rollback semantics
"""

import os
import sys
import uuid
import pytest
from datetime import datetime, timezone

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from sqlalchemy.orm import Session
from app.db.base import Base
from app.db.models import (
    AlertStatus,
    AuditLog,
    DecisionType,
    Device,
    FraudAlert,
    FraudPrediction,
    IPAddress,
    Merchant,
    RiskLevel,
    Transaction,
    User,
)
from app.core.security import hash_password
from stream_worker.models.state_schemas import StreamEnrichedEvent, WindowMetrics
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator


@pytest.fixture
def sink_operator(tmp_path):
    """Creates a PostgreSQLSinkOperator bound to an isolated temporary SQLite database."""
    db_file = tmp_path / "test_postgres_sink.db"
    db_url = f"sqlite:///{db_file}"
    operator = PostgreSQLSinkOperator(db_url=db_url)
    Base.metadata.create_all(bind=operator.engine)
    yield operator
    Base.metadata.drop_all(bind=operator.engine)
    operator.engine.dispose()


@pytest.fixture
def db_session_from_sink(sink_operator) -> Session:
    """Provides a direct query session to verify committed state."""
    session = sink_operator.SessionLocal()
    yield session
    session.close()


def test_full_banking_fields_persistence(sink_operator, db_session_from_sink):
    """
    Verify that all Indian banking transaction fields, merchant, device, IP,
    fraud prediction, alert, and audit log are correctly persisted.
    """
    tx_ref = f"TXN-IND-{uuid.uuid4().hex[:8]}"
    idem_key = f"IDEM-{uuid.uuid4().hex[:8]}"

    event = StreamEnrichedEvent(
        event_id=f"evt_{uuid.uuid4().hex[:6]}",
        idempotency_key=idem_key,
        transaction_ref=tx_ref,
        amount=4500.50,
        currency="INR",
        merchant="Croma Electronics",
        category="Consumer Electronics",
        country="IN",
        customer_id="CUST-IND-98765",
        device_fingerprint="device_fp_xyz_999",
        ip_address="103.21.244.15",
        # Indian Banking Attributes
        transaction_amount=4500.50,
        account_type="Savings",
        transaction_type="UPI",
        transaction_direction="Debit",
        account_balance=85000.75,
        merchant_category="Electronics",
        state="Maharashtra",
        credit_score=780,
        has_loan=1,
        loan_type="Personal",
        emi_amount=12500.0,
        transaction_status="Success",
        channel="Mobile App",
        kyc_status="Verified",
        transaction_hour=14,
        transaction_date="2026-11-23",
        transaction_time="14:30:00",
        window_metrics=WindowMetrics(
            velocity_1m=1,
            velocity_5m=3,
            failed_txn_count_5m=0,
            amount_deviation_ratio=1.2,
            is_unusual_hour=False,
        ),
    )

    sink_operator.write_event(
        event=event,
        fraud_score=0.88,
        risk_level_str="High",
        decision_str="BLOCK",
        reason_codes=["VELOCITY_BURST", "HIGH_RISK_MERCHANT"],
        shap_drivers=[{"feature": "transaction_amount", "shap_value": 0.45}],
        latency_ms=15.4,
    )

    # Query back from DB
    txn = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref)
        .first()
    )

    assert txn is not None, "Transaction must be persisted in database"
    assert txn.transaction_ref == tx_ref
    assert txn.customer_id == "CUST-IND-98765"
    assert txn.amount == 4500.50
    assert txn.transaction_amount == 4500.50
    assert txn.currency == "INR"
    assert txn.merchant == "Croma Electronics"
    assert txn.category == "Electronics"
    assert txn.country == "IN"

    # Banking fields
    assert txn.account_type == "Savings"
    assert txn.transaction_type == "UPI"
    assert txn.transaction_direction == "Debit"
    assert txn.account_balance == 85000.75
    assert txn.merchant_category == "Electronics"
    assert txn.state == "Maharashtra"
    assert txn.credit_score == 780
    assert txn.has_loan == 1
    assert txn.loan_type == "Personal"
    assert txn.emi_amount == 12500.0
    assert txn.transaction_status == "Success"
    assert txn.channel == "Mobile App"
    assert txn.kyc_status == "Verified"
    assert txn.transaction_hour == 14
    assert txn.transaction_date == "2026-11-23"
    assert txn.transaction_time == "14:30:00"

    # Decisioning / Fraud fields
    assert txn.fraud_score == 0.88
    assert txn.risk_level == RiskLevel.HIGH
    assert txn.is_fraud is True
    assert txn.label == 1

    # Verify no legacy PCA columns exist on ORM model
    assert not hasattr(txn, "v1"), "Legacy PCA column v1 should not exist on Transaction model"
    assert not hasattr(txn, "v28"), "Legacy PCA column v28 should not exist on Transaction model"

    # Verify Relations
    assert txn.merchant_rel is not None
    assert txn.merchant_rel.name == "Croma Electronics"
    assert txn.device is not None
    assert txn.device.device_fingerprint == "device_fp_xyz_999"
    assert txn.ip_rel is not None
    assert txn.ip_rel.ip_address == "103.21.244.15"

    # Verify FraudPrediction
    pred = (
        db_session_from_sink.query(FraudPrediction)
        .filter(FraudPrediction.transaction_id == txn.id)
        .first()
    )
    assert pred is not None
    assert pred.fraud_score == 0.88
    assert pred.decision == DecisionType.BLOCK
    assert pred.risk_level == RiskLevel.HIGH
    assert pred.is_fraud is True
    assert pred.model_version == "2.0.0"
    assert pred.shap_values == [{"feature": "transaction_amount", "shap_value": 0.45}]

    # Verify FraudAlert
    alert = (
        db_session_from_sink.query(FraudAlert)
        .filter(FraudAlert.transaction_id == txn.id)
        .first()
    )
    assert alert is not None
    assert alert.status == AlertStatus.OPEN
    assert alert.risk_level == RiskLevel.HIGH
    assert "₹4500.50" in alert.description
    assert alert.score == 0.88
    assert alert.metadata_["reason_codes"] == ["VELOCITY_BURST", "HIGH_RISK_MERCHANT"]

    # Verify AuditLog
    audit = (
        db_session_from_sink.query(AuditLog)
        .filter(AuditLog.entity_id == str(txn.id))
        .first()
    )
    assert audit is not None
    assert audit.action == "STREAM_WORKER_PROCESSED"
    assert audit.details["decision"] == "BLOCK"
    assert audit.details["fraud_score"] == 0.88


def test_sparse_event_nullable_fields(sink_operator, db_session_from_sink):
    """
    Verify that an event with missing/nullable optional banking attributes
    inserts cleanly without raising errors or fabricating values.
    """
    tx_ref = f"TXN-SPARSE-{uuid.uuid4().hex[:8]}"

    event = StreamEnrichedEvent(
        event_id=f"evt_{uuid.uuid4().hex[:6]}",
        idempotency_key=f"idem_{uuid.uuid4().hex[:6]}",
        transaction_ref=tx_ref,
        amount=1200.0,
        currency="INR",
        # None of the optional Indian banking fields populated
    )

    sink_operator.write_event(
        event=event,
        fraud_score=0.10,
        risk_level_str="Low",
        decision_str="ALLOW",
        reason_codes=[],
        shap_drivers=None,
        latency_ms=8.0,
    )

    txn = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref)
        .first()
    )

    assert txn is not None
    assert txn.amount == 1200.0
    assert txn.transaction_amount == 1200.0
    assert txn.customer_id is None
    assert txn.account_type is None
    assert txn.transaction_type is None
    assert txn.transaction_direction is None
    assert txn.account_balance is None
    assert txn.credit_score is None
    assert txn.has_loan is None
    assert txn.loan_type is None
    assert txn.emi_amount is None
    assert txn.kyc_status is None
    assert txn.is_fraud is False
    assert txn.risk_level == RiskLevel.LOW

    # For ALLOW and fraud_score < threshold, FraudAlert should NOT be generated
    alert = (
        db_session_from_sink.query(FraudAlert)
        .filter(FraudAlert.transaction_id == txn.id)
        .first()
    )
    assert alert is None, "ALLOW decisions under threshold should not create FraudAlert"


def test_idempotency_duplicate_prevention(sink_operator, db_session_from_sink):
    """
    Verify that duplicate events with identical transaction_ref are dropped idempotently.
    """
    tx_ref = f"TXN-IDEM-{uuid.uuid4().hex[:8]}"

    event = StreamEnrichedEvent(
        event_id="evt_1",
        idempotency_key="idem_1",
        transaction_ref=tx_ref,
        amount=5000.0,
        customer_id="CUST-DUP",
    )

    # First write
    sink_operator.write_event(
        event=event,
        fraud_score=0.92,
        risk_level_str="High",
        decision_str="BLOCK",
        reason_codes=["REPEAT_ALERT"],
        shap_drivers=[],
        latency_ms=10.0,
    )

    # Second write with exact same transaction_ref
    sink_operator.write_event(
        event=event,
        fraud_score=0.92,
        risk_level_str="High",
        decision_str="BLOCK",
        reason_codes=["REPEAT_ALERT"],
        shap_drivers=[],
        latency_ms=10.0,
    )

    txns = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref)
        .all()
    )
    assert len(txns) == 1, "Exactly one Transaction record should exist"

    preds = (
        db_session_from_sink.query(FraudPrediction)
        .filter(FraudPrediction.transaction_id == txns[0].id)
        .all()
    )
    assert len(preds) == 1, "Exactly one FraudPrediction record should exist"

    alerts = (
        db_session_from_sink.query(FraudAlert)
        .filter(FraudAlert.transaction_id == txns[0].id)
        .all()
    )
    assert len(alerts) == 1, "Exactly one FraudAlert record should exist"

    audits = (
        db_session_from_sink.query(AuditLog)
        .filter(AuditLog.entity_id == str(txns[0].id))
        .all()
    )
    assert len(audits) == 1, "Exactly one AuditLog record should exist"


def test_registered_user_linkage_and_unregistered_safety(sink_operator, db_session_from_sink):
    """
    Verify that if a User exists in DB, foreign key is linked.
    If an unknown UUID is provided, it safely falls back to None instead of raising FK violation.
    """
    # 1. Existing user
    existing_user_id = uuid.uuid4()
    user = User(
        id=existing_user_id,
        email="rajesh.kumar@detexa.io",
        hashed_password=hash_password("Pass@123"),
        name="Rajesh Kumar",
        is_active=True,
        is_admin=False,
        created_at=datetime.now(timezone.utc),
    )
    db_session_from_sink.add(user)
    db_session_from_sink.commit()

    tx_ref_1 = f"TXN-USER-VALID-{uuid.uuid4().hex[:6]}"
    event_1 = StreamEnrichedEvent(
        event_id="evt_valid_user",
        idempotency_key="idem_valid",
        transaction_ref=tx_ref_1,
        amount=1500.0,
        user_id=str(existing_user_id),
        customer_id="CUST-RAJESH",
    )
    sink_operator.write_event(
        event=event_1,
        fraud_score=0.2,
        risk_level_str="Low",
        decision_str="ALLOW",
        reason_codes=[],
        shap_drivers=[],
        latency_ms=5.0,
    )

    txn_1 = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref_1)
        .first()
    )
    assert txn_1.user_id == existing_user_id
    assert txn_1.user.name == "Rajesh Kumar"

    # 2. Non-existent user UUID
    fake_user_id = uuid.uuid4()
    tx_ref_2 = f"TXN-USER-FAKE-{uuid.uuid4().hex[:6]}"
    event_2 = StreamEnrichedEvent(
        event_id="evt_fake_user",
        idempotency_key="idem_fake",
        transaction_ref=tx_ref_2,
        amount=1500.0,
        user_id=str(fake_user_id),
        customer_id="CUST-UNKNOWN",
    )
    sink_operator.write_event(
        event=event_2,
        fraud_score=0.2,
        risk_level_str="Low",
        decision_str="ALLOW",
        reason_codes=[],
        shap_drivers=[],
        latency_ms=5.0,
    )

    txn_2 = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref_2)
        .first()
    )
    assert txn_2.user_id is None, "Unregistered user_id must safely fall back to None"


def test_enum_case_insensitivity_and_defaults(sink_operator, db_session_from_sink):
    """
    Verify case-insensitive enum parsing for RiskLevel and DecisionType.
    """
    tx_ref = f"TXN-CASE-{uuid.uuid4().hex[:6]}"
    event = StreamEnrichedEvent(
        event_id="evt_case",
        idempotency_key="idem_case",
        transaction_ref=tx_ref,
        amount=3000.0,
    )

    # Pass lowercase strings
    sink_operator.write_event(
        event=event,
        fraud_score=0.65,
        risk_level_str="medium",
        decision_str="challenge",
        reason_codes=["OTP_REQUIRED"],
        shap_drivers=[],
        latency_ms=11.0,
    )

    txn = (
        db_session_from_sink.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref)
        .first()
    )
    assert txn.risk_level == RiskLevel.MEDIUM
    pred = (
        db_session_from_sink.query(FraudPrediction)
        .filter(FraudPrediction.transaction_id == txn.id)
        .first()
    )
    assert pred.decision == DecisionType.CHALLENGE


def test_acid_rollback_on_session_error(sink_operator, db_session_from_sink, monkeypatch):
    """
    Verify ACID transaction rollback: if an exception occurs mid-write,
    no partial records are left in the database.
    """
    tx_ref = f"TXN-FAIL-{uuid.uuid4().hex[:6]}"
    event = StreamEnrichedEvent(
        event_id="evt_fail",
        idempotency_key="idem_fail",
        transaction_ref=tx_ref,
        amount=9999.0,
    )

    # Monkeypatch session.commit to raise an exception
    orig_session_local = sink_operator.SessionLocal

    def faulty_session_local():
        sess = orig_session_local()
        orig_commit = sess.commit

        def faulty_commit():
            raise RuntimeError("Database connection suddenly dropped!")

        sess.commit = faulty_commit
        return sess

    monkeypatch.setattr(sink_operator, "SessionLocal", faulty_session_local)

    with pytest.raises(RuntimeError, match="Database connection suddenly dropped!"):
        sink_operator.write_event(
            event=event,
            fraud_score=0.99,
            risk_level_str="High",
            decision_str="BLOCK",
            reason_codes=["CRITICAL"],
            shap_drivers=[],
            latency_ms=20.0,
        )

    # Reconnect with real session and verify nothing was committed
    real_session = orig_session_local()
    txn = (
        real_session.query(Transaction)
        .filter(Transaction.transaction_ref == tx_ref)
        .first()
    )
    assert txn is None, "Rollback must ensure no partial transaction was committed"
    real_session.close()
