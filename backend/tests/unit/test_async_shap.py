"""Deferred explanations must use the original row, stay bounded, and never alter verdicts."""
from threading import Event
from datetime import timedelta
from sqlalchemy.orm import sessionmaker
from app.db.shap import ShapJob
from app.ml.inference.shap_queue import claim, finish, process_once, clock, make_job, purge_expired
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


@pytest.fixture
def factory(db_session):
    return sessionmaker(bind=db_session.connection(), join_transaction_mode="create_savepoint")


def test_api_ticket_is_private_and_matches_inline(client, auth_headers, db_session, factory):
    url = "/api/v1/predict/realtime"
    payload = {"transaction_amount": 150.25, "transaction_hour": 14}
    inline = client.post(url, json=payload, headers=auth_headers).json()
    ticket = client.post(url + "?defer_shap=true", json=payload, headers=auth_headers).json()
    assert ticket["shap_status"] == "pending" and ticket["shap_drivers"] is None
    assert ticket["fraud_probability"] == inline["fraud_probability"]
    path = url + "/shap/" + ticket["explanation_id"]
    assert client.get(path, headers=auth_headers).json()["status"] == "pending"
    assert client.get(path).status_code in (401, 403)
    with pytest.raises(predict.HTTPException) as exc:
        predict.realtime_shap(ticket["explanation_id"], SimpleNamespace(id=uuid4()), db_session)
    assert exc.value.status_code == 404
    assert process_once(factory, get_inference_service()) == 1
    stored = client.get(path, headers=auth_headers).json()
    assert stored["status"] == "ready"
    assert stored["shap_drivers"] == inline["shap_drivers"]
    db_session.query(ShapJob).one().expires_at = clock(db_session) - timedelta(seconds=1)
    db_session.flush()
    assert client.get(path, headers=auth_headers).status_code == 404
    purge_expired(factory)
    assert db_session.query(ShapJob).count() == 0


def test_retry_and_fencing(factory, test_user):
    service = get_inference_service()
    tasks = []
    service.predict({"transaction_amount": 100}, defer_shap=tasks.append)
    with factory.begin() as db:
        job = make_job(tasks[0], service.MODEL_VERSION, owner_id=test_user.id)
        key = job.id
        db.add(job)
    old, rows = claim(factory, lease_seconds=-1)
    assert len(rows) == 1
    token, rows = claim(factory)
    assert len(rows) == 1 and not claim(factory)[1]
    assert finish(factory, old, {key: []}, {}) == 0
    assert finish(factory, token, {}, {key: "Transient"}) == 1
    assert not claim(factory)[1]
    with factory.begin() as db:
        db.get(ShapJob, key).available_at = clock(db) - timedelta(seconds=1)
    assert process_once(factory, service) == 1
    assert finish(factory, old, {key: []}, {}) == 0
    with factory() as db:
        job = db.get(ShapJob, key)
        assert job.result == tasks[0]() and job.attempts == 3 and job.features is None


def test_wrong_model_exhausts_retries(factory, test_user):
    service = get_inference_service()
    tasks = []
    service.predict({"transaction_amount": 100}, defer_shap=tasks.append)
    with factory.begin() as db:
        job = make_job(tasks[0], "old", owner_id=test_user.id)
        key = job.id
        db.add(job)
    for _ in range(5):
        with factory.begin() as db:
            db.get(ShapJob, key).available_at = clock(db) - timedelta(seconds=1)
        assert process_once(factory, service) == 1
    with factory() as db:
        job = db.get(ShapJob, key)
        assert job.state == "failed" and job.error == "ModelMismatch"
        assert job.features is None and job.attempts == 5


def test_submission_failure_returns_inline_result(client, auth_headers, monkeypatch):
    monkeypatch.setattr(predict, "make_job", Mock(side_effect=RuntimeError))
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
    event = {"transaction_ref": "async-1", "customer_id": "x", "amount": 120.0}
    result = job.process_single_event(event)
    assert result["decision"] == "BLOCK" and result["shap_values"] is None
    job.process_single_event(event)
    with sink.SessionLocal() as db:
        assert db.query(FraudPrediction).one().shap_values is None
        assert db.query(ShapJob).one().prediction_id == db.query(FraudPrediction).one().id
    assert process_once(sink.SessionLocal, get_inference_service()) == 1
    with sink.SessionLocal() as db:
        prediction = db.query(FraudPrediction).one()
        assert prediction.shap_values == db.query(FraudAlert).one().shap_values
        assert len(prediction.shap_values) == 5
        assert prediction.fraud_score == result["fraud_score"]
        assert prediction.decision.value == result["decision"]
    sink.engine.dispose()


def test_queue_monitor(client, auth_headers, db_session, test_user):
    url = "/api/v1/system/shap-queue"
    assert client.get(url).status_code in (401, 403)
    service = get_inference_service()
    tasks = []
    service.predict({"transaction_amount": 100}, defer_shap=tasks.append)
    now = clock(db_session)
    for state, delay, attempts in [
        ("running", -10, 2), ("queued", 60, 1), ("failed", 0, 5),
        ("ready", 0, 1), ("queued", -20, 0),
    ]:
        job = make_job(tasks[0], service.MODEL_VERSION, owner_id=test_user.id,
                       now=now + timedelta(seconds=delay))
        job.state, job.attempts = state, attempts
        db_session.add(job)
    db_session.flush()
    stats = client.get(url, headers=auth_headers).json()
    assert stats.pop("oldest_due_seconds") >= 20
    assert stats == dict(queued=2, running=1, backlog=3, delayed=1,
                         expired_leases=1, retried=2, ready=1, failed=1)
    test_user.is_admin = False
    db_session.flush()
    assert client.get(url, headers=auth_headers).status_code == 403
