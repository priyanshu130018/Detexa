"""
stream_worker/job.py
─────────────────────────────────────────────────────────────────────────────
Kafka + Redis Stream Worker Processing Job for Real-Time Fraud Detection.

Orchestrates the end-to-end streaming DAG:
Kafka Source (`detexa.transactions.raw`)
  ──► Watermark & Timestamp Assignor
  ──► KeyBy (`user_id` / `partition_key`)
  ──► Stateful Window & Behavioral Feature Enrichment
  ──► Real-Time ML Fraud Scoring (XGBoost Pipeline)
  ──► Rule-Based Multi-Tier Decision Engine
  ──► Sinks:
        ├── PostgreSQL Idempotent Sink (`transactions`, `predictions`, `alerts`)
        └── Kafka Scored & Alert Sink (`detexa.transactions.scored`, `detexa.alerts.high_risk`)
"""

from functools import partial
import json
import logging
import time
from typing import Any, Callable, Dict, Optional

from stream_worker.config import worker_config
from stream_worker.operators.decision_operator import DecisionOperator
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator
from stream_worker.operators.kafka_sink import KafkaSinkOperator
from app.ml.inference.shap_jobs import shap_executor
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator

logger = logging.getLogger("detexa.stream_worker.job")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class KafkaRedisStreamJob:
    """
    Main Kafka + Redis Stream Worker Coordinator for Detexa.
    Encapsulates stateful operators and stream pipeline logic.
    """

    def __init__(
        self,
        enrichment_op: Optional[FeatureEnrichmentOperator] = None,
        scoring_op: Optional[FraudScoringOperator] = None,
        decision_op: Optional[DecisionOperator] = None,
        postgres_sink: Optional[PostgreSQLSinkOperator] = None,
        kafka_sink: Optional[KafkaSinkOperator] = None,
    ):
        self.enrichment_op = enrichment_op or FeatureEnrichmentOperator()
        self.scoring_op = scoring_op or FraudScoringOperator()
        self.decision_op = decision_op or DecisionOperator()
        self.postgres_sink = postgres_sink or PostgreSQLSinkOperator()
        self.kafka_sink = kafka_sink or KafkaSinkOperator()
        self.is_running = False

    def process_single_event(self, raw_event_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Processes a single incoming transaction event through the complete pipeline:
        1. Feature Enrichment (Velocity, Monetary, Behavioral, Diurnal Windows)
        2. ML Scoring (XGBoost Pipeline Inference)
        3. Multi-tier Decisioning (ALLOW / REVIEW / BLOCK)
        4. Idempotent PostgreSQL persistence
        5. Kafka outbound emission
        """
        start_ts = time.time()

        # Step 1: Stateful Feature Enrichment
        enriched_event = self.enrichment_op.process_event(raw_event_dict)

        # Step 2: ML Model Scoring
        tasks = []
        # In-memory SQLite connections are thread-local. Keep their inline behavior.
        defer = worker_config.async_shap and not (
            self.postgres_sink.is_sqlite and self.postgres_sink.engine.url.database in (None, "", ":memory:")
        )
        fraud_score, shap_drivers = self.scoring_op.score(
            enriched_event, defer_shap=tasks.append if defer else None,
        )

        # Step 3: Rule & ML Decision Synthesis
        decision, risk_level, reason_codes = self.decision_op.evaluate(
            event=enriched_event,
            ml_fraud_score=fraud_score,
        )

        latency_ms = (time.time() - start_ts) * 1000.0

        # Step 4: Idempotent Database Sink
        try:
            prediction_id = self.postgres_sink.write_event(
                event=enriched_event,
                fraud_score=fraud_score,
                risk_level_str=risk_level,
                decision_str=decision,
                reason_codes=reason_codes,
                shap_drivers=shap_drivers,
                latency_ms=latency_ms,
                model_version=self.scoring_op.inference_service.MODEL_VERSION,
            )
        except Exception as exc:
            logger.error(f"PostgreSQL Sink Error for {enriched_event.transaction_ref}: {exc}")
            raise

        # Never attach a replayed event's explanation to an earlier prediction.
        if prediction_id is not None and tasks:
            deliver = partial(self.postgres_sink.save_shap, prediction_id)
            if shap_executor.submit(tasks[0], deliver) is None:
                shap_executor.run(tasks[0], deliver)

        # Step 5: Outbound Kafka Sink
        try:
            emitted = self.kafka_sink.emit_scored_and_alerts(
                event=enriched_event,
                fraud_score=fraud_score,
                risk_level=risk_level,
                decision=decision,
                reason_codes=reason_codes,
                shap_drivers=shap_drivers,
                latency_ms=latency_ms,
                model_version=self.scoring_op.inference_service.MODEL_VERSION,
            )
            if emitted is False:
                raise RuntimeError("Kafka sink rejected output")
        except Exception as exc:
            logger.error(f"Kafka Sink Error for {enriched_event.transaction_ref}: {exc}")
            raise

        return {
            "transaction_ref": enriched_event.transaction_ref,
            "user_id": enriched_event.user_id,
            "customer_id": enriched_event.customer_id,
            "amount": enriched_event.amount,
            "transaction_amount": enriched_event.transaction_amount,
            "currency": enriched_event.currency,
            "merchant": enriched_event.merchant,
            "category": enriched_event.category,
            "country": enriched_event.country,
            "payment_mode": enriched_event.payment_mode or enriched_event.transaction_type,
            "transaction_type": enriched_event.transaction_type,
            "city": enriched_event.city,
            "vpa": enriched_event.vpa,
            "fraud_score": fraud_score,
            "risk_level": risk_level,
            "decision": decision,
            "is_fraud": decision == "BLOCK",
            "reason_codes": reason_codes,
            "shap_values": shap_drivers,
            "latency_ms": round(latency_ms, 2),
            "window_metrics": {
                "velocity_1m": enriched_event.window_metrics.velocity_1m,
                "velocity_5m": enriched_event.window_metrics.velocity_5m,
                "velocity_1h": enriched_event.window_metrics.velocity_1h,
                "rolling_amount_1h": enriched_event.window_metrics.rolling_amount_1h,
                "amount_deviation_ratio": enriched_event.window_metrics.amount_deviation_ratio,
                "failed_txn_count_5m": enriched_event.window_metrics.failed_txn_count_5m,
                "is_unusual_hour": enriched_event.window_metrics.is_unusual_hour,
                "device_changed": enriched_event.window_metrics.device_changed,
                "ip_changed": enriched_event.window_metrics.ip_changed,
            },
        }

def create_streaming_job() -> KafkaRedisStreamJob:
    """Factory function for creating the Kafka + Redis stream worker job."""
    return KafkaRedisStreamJob()
