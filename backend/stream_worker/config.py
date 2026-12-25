"""
stream_worker/config.py
─────────────────────────────────────────────────────────────────────────────
Kafka + Redis Stream Worker Configuration for Indian Banking Fraud System.
"""

import os
from dataclasses import dataclass

from app.core.config import settings


@dataclass
class StreamWorkerConfig:
    # ── Kafka Source & Sink ──────────────────────────────────────────────────
    kafka_bootstrap_servers: str = settings.kafka_bootstrap_servers
    kafka_transactions_raw_topic: str = os.getenv("KAFKA_TRANSACTIONS_TOPIC", "detexa.transactions.raw")
    kafka_transactions_topic: str = os.getenv("KAFKA_TRANSACTIONS_TOPIC", "detexa.transactions.raw")
    kafka_transactions_scored_topic: str = os.getenv("KAFKA_SCORED_TOPIC", "detexa.transactions.scored")
    kafka_alerts_topic: str = os.getenv("KAFKA_ALERTS_TOPIC", "detexa.alerts.high_risk")
    kafka_dlq_topic: str = os.getenv("KAFKA_DLQ_TOPIC", "detexa.dlq")
    kafka_consumer_group: str = os.getenv("KAFKA_CONSUMER_GROUP", "detexa-stream-worker-group")
    kafka_enabled: bool = settings.kafka_enabled

    # ── PostgreSQL Sink ──────────────────────────────────────────────────────
    database_url: str = settings.database_url

    # ── ML Model Configuration ───────────────────────────────────────────────
    async_shap: bool = os.getenv("ASYNC_SHAP", "true").lower() in ("true", "1", "yes")
    model_path: str = os.getenv("MODEL_PATH", "app/ml/saved")
    banking_model_filename: str = os.getenv("BANKING_MODEL_FILENAME", "banking_fraud_pipeline.pkl")
    credit_model_filename: str = os.getenv("CREDIT_MODEL_FILENAME", "banking_fraud_pipeline.pkl")
    fraud_threshold: float = float(os.getenv("FRAUD_THRESHOLD", "0.50"))
    high_risk_threshold: float = float(os.getenv("HIGH_RISK_THRESHOLD", "0.75"))


worker_config = StreamWorkerConfig()
