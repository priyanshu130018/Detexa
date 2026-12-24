"""
stream_worker/operators/kafka_sink.py
─────────────────────────────────────────────────────────────────────────────
Kafka Sink Operator for emitting scored transaction and alert events.
"""

import logging
from typing import Any, Dict, List, Optional
import uuid

logger = logging.getLogger("detexa.kafka_sink")

from stream_worker.config import worker_config
from stream_worker.models.state_schemas import StreamEnrichedEvent
from app.streaming.event_schemas import (
    AggregatedFeatures,
    EventHeader,
    EventType,
    FraudAlertEvent,
    ScoredTransactionEvent,
    TransactionPayload,
)
from app.streaming.kafka_producer import KafkaEventProducer


class KafkaSinkOperator:
    """
    Egress sink producing scored events and alert messages back to Kafka topics.
    """

    def __init__(self, producer: Optional[Any] = None):
        self.producer = producer or KafkaEventProducer.get_instance()

    def emit_scored_and_alerts(
        self,
        event: StreamEnrichedEvent,
        fraud_score: float,
        risk_level: str,
        decision: str,
        reason_codes: List[str],
        shap_drivers: Optional[List[Dict[str, Any]]],
        latency_ms: float,
        model_version: str = "2.0.0",
        messages=None,
    ):
        partition_key = event.customer_id or event.user_id or event.transaction_ref

        # 1. Emit Scored Transaction Event
        header = EventHeader(
            event_id=str(uuid.uuid4()),
            idempotency_key=event.idempotency_key,
            event_type=EventType.TRANSACTION_SCORED,
            source="detexa-kafka-redis-stream-worker",
            partition_key=partition_key,
        )

        payload = TransactionPayload(
            transaction_ref=event.transaction_ref,
            customer_id=event.customer_id,
            user_id=event.user_id,
            amount=event.amount,
            transaction_amount=event.transaction_amount if event.transaction_amount is not None else event.amount,
            currency=event.currency,
            merchant=event.merchant,
            category=event.category,
            merchant_category=event.merchant_category or event.category,
            country=event.country,
            device_fingerprint=event.device_fingerprint,
            user_agent=event.user_agent,
            ip_address=event.ip_address,
            account_type=event.account_type,
            transaction_type=event.transaction_type,
            payment_mode=event.payment_mode or event.transaction_type,
            city=event.city,
            vpa=event.vpa,
            transaction_direction=event.transaction_direction,
            account_balance=event.account_balance,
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
        )

        streaming_features = AggregatedFeatures(
            velocity_1m=event.window_metrics.velocity_1m,
            velocity_5m=event.window_metrics.velocity_5m,
            velocity_1h=event.window_metrics.velocity_1h,
            rolling_amount_1h=event.window_metrics.rolling_amount_1h,
            avg_amount_1h=event.window_metrics.avg_amount_1h,
            amount_deviation_ratio=event.window_metrics.amount_deviation_ratio,
            distinct_merchants_1h=event.window_metrics.distinct_merchants_1h,
            is_foreign_transaction=bool(event.country and event.country.upper() != "IN"),
            is_new_device=event.window_metrics.device_changed,
        )

        scored_event = ScoredTransactionEvent(
            header=header,
            payload=payload,
            streaming_features=streaming_features,
            fraud_score=fraud_score,
            risk_level=risk_level,
            decision=decision,
            reason_codes=reason_codes,
            shap_top_features=shap_drivers,
            latency_ms=round(latency_ms, 2),
            model_version=model_version,
        )

        try:
            if messages is not None:
                messages.append((worker_config.kafka_transactions_scored_topic, partition_key,
                                 scored_event.model_dump(mode="json")))
            elif self.producer.send_scored_event(scored_event, topic=worker_config.kafka_transactions_scored_topic) is False:
                return False

            # 2. Emit Alert if needed
            if decision != "ALLOW" or fraud_score >= worker_config.fraud_threshold:
                alert_header = EventHeader(
                    event_id=str(uuid.uuid4()),
                    idempotency_key=event.idempotency_key,
                    event_type=EventType.ALERT_GENERATED,
                    source="detexa-kafka-redis-stream-worker",
                    partition_key=partition_key,
                )
                currency_symbol = "₹" if event.currency == "INR" else f"{event.currency} "
                alert_event = FraudAlertEvent(
                    header=alert_header,
                    alert_id=str(uuid.uuid4()),
                    transaction_id=event.transaction_ref,
                    transaction_ref=event.transaction_ref,
                    user_id=event.user_id,
                    customer_id=event.customer_id,
                    score=fraud_score,
                    risk_level=risk_level,
                    decision=decision,
                    description=(
                        f"Stream Worker Alert on {currency_symbol}{event.amount:,.2f} at {event.merchant} "
                        f"[{decision}, Velocity: {event.window_metrics.velocity_1m}/min, Reason: {', '.join(reason_codes)}]"
                    ),
                    reason_codes=reason_codes,
                    shap_drivers=shap_drivers,
                )
                if messages is not None:
                    messages.append((worker_config.kafka_alerts_topic, event.user_id or event.transaction_ref,
                                     alert_event.model_dump(mode="json")))
                elif self.producer.send_alert_event(alert_event, topic=worker_config.kafka_alerts_topic) is False:
                    return False
            return True
        except Exception as exc:
            logger.error(f"KafkaSinkOperator emission error for {event.transaction_ref}: {exc}")
            return False
