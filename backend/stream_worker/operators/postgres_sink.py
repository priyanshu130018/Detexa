"""
stream_worker/operators/postgres_sink.py
─────────────────────────────────────────────────────────────────────────────
Idempotent PostgreSQL Sink Operator for Kafka + Redis stream pipelines.
Ensures exactly-once delivery semantics via deterministic idempotency keys and
atomic multi-table SQL transaction blocks.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker, Session

from stream_worker.config import worker_config
from stream_worker.models.state_schemas import StreamEnrichedEvent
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

logger = logging.getLogger("detexa.stream_worker.postgres_sink")


def _parse_risk_level(val: Any) -> RiskLevel:
    """Safely convert strings or enums into RiskLevel."""
    if isinstance(val, RiskLevel):
        return val
    s = str(val).strip().capitalize()
    try:
        return RiskLevel(s)
    except ValueError:
        return RiskLevel.MEDIUM


def _parse_decision(val: Any) -> DecisionType:
    """Safely convert strings or enums into DecisionType."""
    if isinstance(val, DecisionType):
        return val
    s = str(val).strip().upper()
    try:
        return DecisionType(s)
    except ValueError:
        return DecisionType.REVIEW


class PostgreSQLSinkOperator:
    """
    Thread-safe PostgreSQL sink operator with connection pooling and idempotent inserts.
    """

    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or worker_config.database_url
        self.is_sqlite = self.db_url.startswith("sqlite")
        engine_kwargs = {}
        if self.is_sqlite:
            engine_kwargs["connect_args"] = {"check_same_thread": False}
        else:
            engine_kwargs.update({
                "pool_size": 5,
                "max_overflow": 10,
                "pool_pre_ping": True,
            })
        self.engine = create_engine(self.db_url, **engine_kwargs)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def save_shap(self, prediction_id, drivers):
        """Write only the explanation columns in a fresh background transaction."""
        if drivers is None:
            return
        with self.SessionLocal.begin() as db:
            count = db.query(FraudPrediction).filter_by(id=prediction_id).update(
                {FraudPrediction.shap_values: drivers}, synchronize_session=False,
            )
            if count != 1:
                raise LookupError("Prediction missing during SHAP delivery")
            db.query(FraudAlert).filter_by(prediction_id=prediction_id).update(
                {FraudAlert.shap_values: drivers}, synchronize_session=False,
            )

    def write_event(
        self,
        event: StreamEnrichedEvent,
        fraud_score: float,
        risk_level_str: str,
        decision_str: str,
        reason_codes: List[str],
        shap_drivers: Optional[List[Dict[str, Any]]],
        latency_ms: float,
        model_version: str = "2.0.0",
    ):
        """
        Idempotent write into normalized PostgreSQL tables.
        Persists full Indian banking context, related entities, fraud predictions,
        and alerts within an atomic ACID transaction.
        """
        session: Session = self.SessionLocal()
        try:
            # 1. Idempotency Check: if transaction_ref exists, skip duplicate insert
            existing = (
                session.query(Transaction)
                .filter(Transaction.transaction_ref == event.transaction_ref)
                .first()
            )
            if existing:
                return

            user_id_val: Optional[uuid.UUID] = None
            if event.user_id:
                try:
                    candidate_id = uuid.UUID(str(event.user_id))
                    # Verify user exists in DB to prevent foreign key violation
                    user_exists = session.query(User.id).filter(User.id == candidate_id).first()
                    if user_exists:
                        user_id_val = candidate_id
                except (ValueError, TypeError):
                    user_id_val = None

            # 2. Resolve Merchant
            merchant_name = event.merchant or "Online Merchant"
            merchant_category = event.merchant_category or event.category or "Retail"
            merchant = session.query(Merchant).filter(Merchant.name == merchant_name).first()
            if not merchant:
                merchant = Merchant(
                    id=uuid.uuid4(),
                    name=merchant_name,
                    category=merchant_category,
                    risk_score=0.0,
                    created_at=datetime.now(timezone.utc),
                )
                session.add(merchant)
                session.flush()

            # 3. Resolve Device
            device = None
            if event.device_fingerprint:
                device = session.query(Device).filter(Device.device_fingerprint == event.device_fingerprint).first()
                if not device:
                    device = Device(
                        id=uuid.uuid4(),
                        user_id=user_id_val,
                        device_fingerprint=event.device_fingerprint,
                        is_trusted=not event.window_metrics.device_changed,
                        first_seen_at=datetime.now(timezone.utc),
                        last_seen_at=datetime.now(timezone.utc),
                    )
                    session.add(device)
                    session.flush()

            # 4. Resolve IP
            ip_obj = None
            if event.ip_address and event.ip_address not in ("0.0.0.0", ""):
                ip_obj = session.query(IPAddress).filter(IPAddress.ip_address == event.ip_address).first()
                if not ip_obj:
                    ip_obj = IPAddress(
                        id=uuid.uuid4(),
                        ip_address=event.ip_address,
                        geo_country=event.country or "IN",
                        reputation_score=0.0,
                        last_checked_at=datetime.now(timezone.utc),
                    )
                    session.add(ip_obj)
                    session.flush()

            risk_level_enum = _parse_risk_level(risk_level_str)
            decision_enum = _parse_decision(decision_str)
            is_fraud = (decision_enum == DecisionType.BLOCK or fraud_score >= worker_config.fraud_threshold)

            txn_timestamp = (
                datetime.fromtimestamp(event.ingestion_ts, tz=timezone.utc)
                if event.ingestion_ts
                else datetime.now(timezone.utc)
            )

            # 5. Insert Transaction with all supported Indian Banking fields
            txn = Transaction(
                id=uuid.uuid4(),
                user_id=user_id_val,
                customer_id=event.customer_id,
                merchant_id=merchant.id,
                device_id=device.id if device else None,
                ip_id=ip_obj.id if ip_obj else None,
                transaction_ref=event.transaction_ref,
                amount=event.amount,
                transaction_amount=event.transaction_amount if event.transaction_amount is not None else event.amount,
                currency=event.currency or "INR",
                merchant=merchant.name,
                category=merchant.category,
                country=event.country or "IN",
                # Indian Banking Transaction Attributes
                account_type=event.account_type,
                transaction_type=event.transaction_type,
                transaction_direction=event.transaction_direction,
                account_balance=event.account_balance,
                merchant_category=merchant_category,
                state=event.state,
                credit_score=event.credit_score,
                has_loan=event.has_loan,
                loan_type=event.loan_type,
                emi_amount=event.emi_amount,
                transaction_status=event.transaction_status,
                channel=event.channel,
                kyc_status=event.kyc_status,
                transaction_hour=event.transaction_hour,
                transaction_date=event.transaction_date,
                transaction_time=event.transaction_time,
                # ML / Decisioning Outputs
                fraud_score=fraud_score,
                risk_level=risk_level_enum,
                is_fraud=is_fraud,
                label=int(decision_enum == DecisionType.BLOCK),
                timestamp=txn_timestamp,
            )
            session.add(txn)
            session.flush()

            # 6. Insert FraudPrediction Log
            pred = FraudPrediction(
                id=uuid.uuid4(),
                transaction_id=txn.id,
                endpoint="/stream-worker/job",
                input_hash=event.idempotency_key,
                fraud_score=fraud_score,
                anomaly_score=None,
                risk_level=risk_level_enum,
                is_fraud=is_fraud,
                decision=decision_enum,
                shap_values=shap_drivers,
                latency_ms=round(latency_ms, 2),
                model_version=model_version,
                created_at=datetime.now(timezone.utc),
            )
            session.add(pred)
            session.flush()

            # 7. Insert FraudAlert if elevated risk
            if decision_enum != DecisionType.ALLOW or fraud_score >= worker_config.fraud_threshold:
                curr_symbol = "₹" if (event.currency or "INR").upper() == "INR" else f"{event.currency} "
                alert = FraudAlert(
                    id=uuid.uuid4(),
                    user_id=txn.user_id,
                    transaction_id=txn.id,
                    prediction_id=pred.id,
                    alert_type="kafka_redis_stream_fraud",
                    risk_level=risk_level_enum,
                    score=fraud_score,
                    description=(
                        f"Stream worker alert on {curr_symbol}{txn.amount:.2f} at {merchant.name} "
                        f"[Decision: {decision_enum.value}, Triggers: {', '.join(reason_codes)}]"
                    ),
                    status=AlertStatus.OPEN,
                    shap_values=shap_drivers,
                    metadata_={
                        "window_metrics": {
                            "velocity_1m": event.window_metrics.velocity_1m,
                            "velocity_5m": event.window_metrics.velocity_5m,
                            "failed_5m": event.window_metrics.failed_txn_count_5m,
                            "deviation": event.window_metrics.amount_deviation_ratio,
                            "is_unusual_hour": event.window_metrics.is_unusual_hour,
                        },
                        "reason_codes": reason_codes,
                    },
                    created_at=datetime.now(timezone.utc),
                )
                session.add(alert)

            # 8. Insert AuditLog
            audit = AuditLog(
                id=uuid.uuid4(),
                user_id=txn.user_id,
                action="STREAM_WORKER_PROCESSED",
                entity_type="transaction",
                entity_id=str(txn.id),
                ip_address=event.ip_address,
                details={
                    "transaction_ref": event.transaction_ref,
                    "decision": decision_enum.value,
                    "risk_level": risk_level_enum.value,
                    "fraud_score": fraud_score,
                    "reason_codes": reason_codes,
                },
                created_at=datetime.now(timezone.utc),
            )
            session.add(audit)

            prediction_id = pred.id
            session.commit()
            return prediction_id
        except IntegrityError as ie:
            session.rollback()
            # If a concurrent worker inserted the same transaction_ref, ignore duplicate
            err_msg = str(ie).lower()
            if "transaction_ref" in err_msg or "unique" in err_msg or "uq" in err_msg:
                logger.warning(f"Duplicate transaction_ref {event.transaction_ref} caught during commit: {ie}")
                return
            raise ie
        except Exception as exc:
            session.rollback()
            raise exc
        finally:
            session.close()
