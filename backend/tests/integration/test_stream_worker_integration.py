"""
backend/tests/integration/test_stream_worker_integration.py
─────────────────────────────────────────────────────────────────────────────
Integration tests for the Kafka + Redis stream worker and sliding window processor.
"""

import time
import pytest

from app.streaming.stream_worker_processor import (
    KafkaRedisStreamProcessor,
    SlidingWindowState,
)
from stream_worker.job import create_streaming_job
from stream_worker.run_job import StreamWorkerRunner


@pytest.mark.integration
class TestKafkaRedisStreamWorkerIntegration:
    def test_stream_worker_runner_and_job_initialization(self):
        job = create_streaming_job()
        assert job.enrichment_op is not None
        assert job.scoring_op is not None
        assert job.decision_op is not None

        runner = StreamWorkerRunner()
        assert runner.job is not None
        assert runner.consumer is not None
        assert KafkaRedisStreamProcessor.get_instance() is not None

    def test_sliding_window_state_windowed_aggregations(self):
        window = SlidingWindowState()
        user_key = "user-window-test-01"
        now = time.time()

        window.record_and_compute(user_key, 100.0, "M1", "IN", "d1", now - 200)
        window.record_and_compute(user_key, 200.0, "M2", "IN", "d1", now - 50)
        f3 = window.record_and_compute(user_key, 300.0, "M3", "IN", "d1", now)

        assert f3.velocity_1h == 3
        assert f3.velocity_5m == 3
        assert f3.velocity_1m == 2
        assert f3.rolling_amount_1h == 600.0
        assert f3.avg_amount_1h == 200.0
        assert f3.distinct_merchants_1h == 3
