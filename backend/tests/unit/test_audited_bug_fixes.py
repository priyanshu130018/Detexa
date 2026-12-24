import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.features.schema import CANONICAL_FEATURE_DEFINITIONS, FeatureGroup
from app.ml.pipelines.training_pipeline import DEFAULT_SAVED_DIR, IeeeCisTrainingPipeline
from app.streaming.event_schemas import TransactionIngestionEvent
from app.streaming.kafka_consumer import KafkaEventConsumer


REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.unit
def test_worker_healthcheck_checks_redis():
    dockerfile = (REPO_ROOT / "backend/Dockerfile.worker").read_text(encoding="utf-8")
    probe = (REPO_ROOT / "backend/stream_worker/health.py").read_text(encoding="utf-8")
    assert "/app/stream_worker/health.py" in dockerfile
    assert "redis.Redis.from_url" in probe and ".ping()" in probe


@pytest.mark.unit
def test_kafka_consumer_processes_flat_json_without_dlq(monkeypatch):
    received = []
    dlq_events = []


    def on_event(evt: TransactionIngestionEvent):
        received.append(evt)

    fake_producer = SimpleNamespace(send_dlq_event=lambda evt: dlq_events.append(evt))
    monkeypatch.setattr("app.streaming.kafka_consumer.KafkaEventProducer.get_instance", lambda: fake_producer)

    flat_payload = {
        "transaction_ref": "TXN-FLAT-001",
        "customer_id": "CUST-FLAT-1",
        "amount": 1250.0,
        "transaction_type": "UPI",
    }

    consumer = KafkaEventConsumer(on_event_callback=on_event)
    consumer.process_raw_message(json.dumps(flat_payload).encode("utf-8"))

    assert len(dlq_events) == 0, f"Unexpected DLQ routing: {dlq_events}"
    assert len(received) == 1
    assert received[0].payload.transaction_ref == "TXN-FLAT-001"
    assert received[0].payload.amount == 1250.0
    assert received[0].header.event_id
    assert received[0].header.idempotency_key


@pytest.mark.api
def test_feature_schema_metadata_endpoint_returns_grouped_definitions(client: TestClient):
    resp = client.get("/api/v1/features/schema/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_features"] == len(CANONICAL_FEATURE_DEFINITIONS)
    for group in FeatureGroup:
        assert group.value in data["groups"]
        assert data["group_counts"][group.value] == len(data["groups"][group.value])
    returned_names = [
        item["name"] for items in data["groups"].values() for item in items
    ]
    assert set(returned_names) == {f.name for f in CANONICAL_FEATURE_DEFINITIONS}


@pytest.mark.unit
def test_training_pipeline_save_path_is_absolute_from_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    pipeline = IeeeCisTrainingPipeline()
    assert pipeline.output_dir.is_absolute()
    assert pipeline.output_dir == DEFAULT_SAVED_DIR.resolve()
    assert pipeline.output_dir == (REPO_ROOT / "backend" / "app" / "ml" / "saved").resolve()

    rel_pipeline = IeeeCisTrainingPipeline(output_dir="backend/app/ml/saved")
    assert rel_pipeline.output_dir.is_absolute()
    assert rel_pipeline.output_dir == (REPO_ROOT / "backend" / "app" / "ml" / "saved").resolve()
