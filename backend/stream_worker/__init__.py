"""
Detexa Kafka + Redis Stream Worker Subsystem
─────────────────────────────────────────────────────────────────────────────
Real-time stateful stream processing for multi-scale velocity windows,
behavioral monitoring, ML fraud scoring, and idempotent sinks.
"""

from stream_worker.config import worker_config

__all__ = ["worker_config"]
