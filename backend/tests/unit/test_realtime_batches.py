"""Batch scoring must preserve per-payment semantics and delivery guarantees."""
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pytest

from app.db.shap import ShapJob
from app.feature_store.service import RedisFeatureStoreService
from app.ml.inference.service import get_inference_service
from app.streaming.kafka_producer import KafkaEventProducer

SCORE = "/api/v1/predict/realtime"
INGEST = "/api/v1/streaming/transactions"


def test_batch_matches_single_rows():
    model = get_inference_service()
    rows = [({"transaction_amount": 10 + i * 183, "transaction_type": "UPI",
              "timestamp": 1710000123 + i}, None, None) for i in range(64)]
    batch = model.predict_deferred_batch(rows)
    assert len(batch) == len(rows)
    for row, (actual, task) in zip(rows, batch):
        tasks = []
        expected = model.predict(*row, defer_shap=tasks.append)
        assert actual.fraud_probability == expected.fraud_probability
        assert actual.decision == expected.decision
        assert actual.risk_level == expected.risk_level
        assert not task.matrix.flags.writeable
        np.testing.assert_array_equal(task.matrix, tasks[0].matrix)


def test_batch_tickets(client, auth_headers, db_session, test_user):
    payments = [{"transaction_amount": n, "transaction_type": "UPI"} for n in (10, 9000, 45)]
    response = client.post(SCORE + "/batch", json=payments, headers=auth_headers)
    assert response.status_code == 200
    tickets = response.json()
    assert len({r["explanation_id"] for r in tickets}) == len(payments)
    for payment, ticket in zip(payments, tickets):
        inline = client.post(SCORE, json=payment, headers=auth_headers).json()
        assert ticket["fraud_probability"] == inline["fraud_probability"]
        assert ticket["decision"] == inline["decision"]
        assert ticket["shap_status"] == "pending"
        job = db_session.get(ShapJob, UUID(ticket["explanation_id"]))
        assert job.owner_id == test_user.id and job.features


@pytest.mark.parametrize("path", [SCORE, INGEST])
def test_requires_auth_and_valid_size(client, auth_headers, path):
    payments = [{"transaction_ref": str(i), "amount": 10} for i in range(65)]
    assert client.post(path + "/batch", json=payments[:1]).status_code in (401, 403)
    for invalid in ([], payments):
        assert client.post(path + "/batch", json=invalid, headers=auth_headers).status_code == 422


def test_one_pipeline_separate_histories(monkeypatch):
    store = RedisFeatureStoreService()
    redis = Mock()
    monkeypatch.setattr(store, "_get_client", lambda: redis)
    pipe = redis.pipeline.return_value
    tail = [[], set(), set(), set(), set(), set(), {}, {}]
    pipe.execute.return_value = [[('{"amt":7}', 1)], *tail, [], *tail]
    hot = store.get_hot_batch([dict(user_key=k, current_amount=10) for k in ("a", "b")])
    assert [r.velocity.velocity_24h for r in hot] == [2, 1]
    assert [r.monetary.rolling_amount_24h for r in hot] == [17, 10]
    pipe.execute.assert_called_once()


def test_ingest_waits_for_every_ack(client, auth_headers, monkeypatch):
    producer = KafkaEventProducer.get_instance()
    broker = Mock(spec=["send"])
    monkeypatch.setattr(producer, "_enabled", True)
    monkeypatch.setattr(producer, "_producer", broker)
    payments = [{"amount": 25, "transaction_ref": str(i)} for i in range(3)]
    futures = [Mock() for _ in payments]
    broker.send.side_effect = futures
    response = client.post(INGEST + "/batch", headers=auth_headers, json=payments)
    assert response.status_code == 202
    assert [r["idempotency_key"] for r in response.json()] == ["0", "1", "2"]
    for future in futures:
        future.get.assert_called_once()
    assert client.post(INGEST + "/batch", headers=auth_headers,
                       json=payments[:1] * 2).status_code == 422
    broker.send.side_effect = None
    broker.send.return_value.get.side_effect = TimeoutError()
    assert client.post(INGEST + "/batch", headers=auth_headers, json=payments).status_code == 503
    assert client.post(INGEST, headers=auth_headers, json=payments[0]).status_code == 503
