"""
stream_worker/run_job.py
─────────────────────────────────────────────────────────────────────────────
Standalone CLI Runner for the Detexa Kafka + Redis Stream Worker.

Executes continuous real-time stream processing on incoming transaction events:
- Subscribes to `detexa.transactions.raw` Kafka topic.
- Evaluates sliding velocity, monetary, and behavioral windows per user.
- Performs XGBoost real-time fraud scoring.
- Executes multi-tier decision logic (ALLOW, REVIEW, BLOCK).
- Idempotently writes to PostgreSQL and emits scored events to Kafka.
- Provides graceful shutdown and health reporting.

Usage:
  python -m stream_worker.run_job
  python backend/stream_worker/run_job.py
"""

import logging
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Dict

# Ensure backend root is on sys.path
backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from stream_worker.config import worker_config
from stream_worker.job import KafkaRedisStreamJob
from app.streaming.kafka_consumer import KafkaEventConsumer
from app.core.config import settings
from stream_worker.batch import process_batch

logger = logging.getLogger("detexa.stream_worker.runner")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class StreamWorkerRunner:
    """
    Continuous streaming worker runner that connects Kafka consumer to the Kafka + Redis Stream Worker pipeline.
    """

    def __init__(self):
        self.job = KafkaRedisStreamJob()
        self.consumer = KafkaEventConsumer(
            topic=worker_config.kafka_transactions_topic,
            group_id=worker_config.kafka_consumer_group,
            on_event_callback=self._handle_event,
            batch_callback=(self._handle_batch if worker_config.async_shap and settings.redis_enabled
                            and self.job.postgres_sink.engine.dialect.name == "postgresql" else None),
        )
        self.is_running = False
        self.total_processed = 0
        self.total_frauds_detected = 0
        self._setup_signals()

    def _setup_signals(self):
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _handle_shutdown(self, signum, frame):
        logger.info(f"Received shutdown signal ({signum}). Gracefully stopping Kafka + Redis stream worker pipeline...")
        self.stop()

    def stop(self):
        self.is_running = False
        self.consumer.stop()
        logger.info(
            f"Kafka + Redis stream worker stopped. Summary: {self.total_processed} processed, "
            f"{self.total_frauds_detected} high-risk flags."
        )

    def _handle_batch(self, events):
        processed, flagged = process_batch(self.job, events, with_counts=True)
        self.total_processed += processed
        self.total_frauds_detected += flagged

    def _handle_event(self, event_data: Any):
        try:
            if hasattr(event_data, "model_dump"):
                raw_event_dict = event_data.model_dump()
            elif hasattr(event_data, "dict"):
                raw_event_dict = event_data.dict()
            elif isinstance(event_data, dict):
                raw_event_dict = event_data
            else:
                raw_event_dict = dict(event_data)

            res = self.job.process_single_event(raw_event_dict)
            self.total_processed += 1
            if res.get("decision") in ("BLOCK", "REVIEW"):
                self.total_frauds_detected += 1
                logger.warning(
                    f"⚠️ [STREAM WORKER ALERT] Txn: {res.get('transaction_ref')} | Decision: {res.get('decision')} | "
                    f"Score: {res.get('fraud_score', 0.0):.4f} | Reasons: {res.get('reason_codes')} | "
                    f"Latency: {res.get('latency_ms', 0.0)}ms"
                )
            else:
                logger.info(
                    f"✅ [STREAM WORKER OK] Txn: {res.get('transaction_ref')} | User: {res.get('user_id')} | "
                    f"Amount: ₹{res.get('amount', 0.0):.2f} | Score: {res.get('fraud_score', 0.0):.4f} | "
                    f"Velocity(1m): {res.get('window_metrics', {}).get('velocity_1m', 0)} | "
                    f"Latency: {res.get('latency_ms', 0.0)}ms"
                )
            return res
        except Exception as exc:
            logger.error(f"Error processing streaming event: {exc}", exc_info=True)
            raise

    def start(self):
        self.is_running = True
        logger.info("=" * 70)
        logger.info("🚀 Starting Detexa Kafka + Redis Stream Worker")
        logger.info(f"   Kafka Source Topic : {worker_config.kafka_transactions_topic}")
        logger.info(f"   Consumer Group     : {worker_config.kafka_consumer_group}")
        logger.info(f"   PostgreSQL Target  : {worker_config.database_url.split('@')[-1] if '@' in worker_config.database_url else worker_config.database_url}")
        logger.info(f"   Kafka Scored Topic : {worker_config.kafka_transactions_scored_topic}")
        logger.info(f"   Fraud Threshold    : {worker_config.fraud_threshold}")
        logger.info("=" * 70)

        # Start continuous Kafka event stream consumption with Redis sliding windows
        try:
            self.consumer.start()
            while self.is_running:
                heartbeat = os.getenv("WORKER_HEARTBEAT_FILE")
                if heartbeat and self.consumer.is_polling():
                    Path(heartbeat).touch()
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()


def main():
    runner = StreamWorkerRunner()
    runner.start()


if __name__ == "__main__":
    main()
