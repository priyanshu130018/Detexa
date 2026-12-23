"""Deferred explanations must use the original row, stay bounded, and never alter verdicts."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.api.v1.endpoints import predict
from app.db.base import Base
from app.db.models import FraudAlert, FraudPrediction
from app.ml.inference.service import get_inference_service
from app.ml.inference.shap_jobs import ShapExecutor, ShapTask
from stream_worker.job import KafkaRedisStreamJob
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator


def test_deferred_snapshot_and_decision_parity():
    service = get_inference_service()
    payload = {"transaction_amount": 150.25, "transaction_type": "UPI", "timestamp": 1710000123}
    expected = service.predict(payload)
    tasks = []
    result = service.predict(payload, defer_shap=tasks.append)
    assert result.shap_drivers is None
    assert (result.fraud_probability, result.decision, result.risk_level) == (
        expected.fraud_probability, expected.decision, expected.risk_level
    )
    payload["transaction_amount"] = 98000
    assert not tasks[0].matrix.flags.writeable
    assert tasks[0]() == expected.shap_drivers


def test_executor_limits_failures_and_recovery():
    executor = ShapExecutor(workers=1, capacity=1)
    release = Event()
    delivered = []
    try:
        future = executor.submit(lambda: release.wait(5), delivered.append)
        assert executor.submit(lambda: [], delivered.append) is None
        release.set()
        assert future.result(timeout=5)
        assert delivered == [True]
        assert not executor.run(lambda: 1 / 0, delivered.append)
        assert delivered[-1] is None
        assert not executor.run(lambda: [], lambda _: 1 / 0)
    finally:
        release.set()
        executor.pool.shutdown(wait=True)


def test_api_ticket_is_private_and_matches_inline(client, auth_headers, monkeypatch):
    cache = {}
    release, completed = Event(), Event()
    original = ShapTask.__call__

    def hold(task):
        assert release.wait(10)
        return original(task)

    def write(key, value, ttl_seconds):
        assert ttl_seconds == 300
        cache[key] = value
        if value["status"] != "pending":
            completed.set()
        return True

    monkeypatch.setattr(predict, "cache_set", write)
    monkeypatch.setattr(predict, "cache_get", cache.get)
    url = "/api/v1/predict/realtime"
    payload = {"transaction_amount": 150.25, "transaction_hour": 14}
    inline = client.post(url, json=payload, headers=auth_headers).json()
    assert inline["shap_drivers"]
    monkeypatch.setattr(ShapTask, "__call__", hold)
    try:
        response = client.post(url + "?defer_shap=true", json=payload, headers=auth_headers)
        assert response.status_code == 200
        ticket = response.json()
        assert ticket["shap_status"] == "pending" and ticket["shap_drivers"] is None
        assert ticket["fraud_probability"] == inline["fraud_probability"]
        path = url + "/shap/" + ticket["explanation_id"]
        assert client.get(path, headers=auth_headers).json()["status"] == "pending"
        assert client.get(path).status_code in (401, 403)
        with pytest.raises(predict.HTTPException) as exc:
            predict.realtime_shap(ticket["explanation_id"], SimpleNamespace(id=uuid4()))
        assert exc.value.status_code == 404
    finally:
        release.set()
    assert completed.wait(5)
    stored = client.get(path, headers=auth_headers).json()
    assert stored["status"] == "ready"
    assert stored["shap_drivers"] == inline["shap_drivers"]
    cache.clear()
    assert client.get(path, headers=auth_headers).status_code == 404


def test_no_redis_returns_inline_result(client, auth_headers, monkeypatch):
    monkeypatch.setattr(predict, "cache_set", lambda *a, **kw: False)
    response = client.post("/api/v1/predict/realtime?defer_shap=true",
                           json={"transaction_amount": 100}, headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["shap_status"] == "ready" and body["shap_drivers"]
    assert "explanation_id" not in body


def test_committed_prediction_and_alert_receive_same_drivers(tmp_path, monkeypatch):
    sink = PostgreSQLSinkOperator(db_url=f"sqlite:///{tmp_path / 'shap.db'}")
    Base.metadata.create_all(sink.engine)
    job = KafkaRedisStreamJob(enrichment_op=FeatureEnrichmentOperator(use_redis=False),
                              postgres_sink=sink, kafka_sink=Mock())
    monkeypatch.setattr(job.decision_op, "evaluate", lambda **kw: ("BLOCK", "High", ["TEST"]))
    release, completed = Event(), Event()
    original = sink.save_shap
    calls = []

    def store(prediction_id, drivers):
        calls.append(prediction_id)
        assert release.wait(10)
        original(prediction_id, drivers)
        completed.set()

    monkeypatch.setattr(sink, "save_shap", store)
    event = {"transaction_ref": "async-1", "customer_id": "x", "amount": 120.0}
    try:
        result = job.process_single_event(event)
        assert result["decision"] == "BLOCK" and result["shap_values"] is None
        with sink.SessionLocal() as db:
            assert db.query(FraudPrediction).one().shap_values is None
        job.process_single_event(event)
    finally:
        release.set()
    assert completed.wait(5)
    with sink.SessionLocal() as db:
        prediction = db.query(FraudPrediction).one()
        assert calls == [prediction.id]
        assert prediction.shap_values == db.query(FraudAlert).one().shap_values
        assert len(prediction.shap_values) == 5
        assert prediction.fraud_score == result["fraud_score"]
        assert prediction.decision.value == result["decision"]
    sink.engine.dispose()
