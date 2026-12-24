"""Partition order, crash recovery, duplicate suppression and offset fencing."""
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import fakeredis
from kafka.structs import TopicPartition
import pytest
from sqlalchemy.dialects import postgresql

from app.db.base import Base
from app.db.models import AlertStatus, AuditLog, FraudAlert, FraudPrediction, Merchant, Transaction
from app.db.shap import ShapJob
from app.db.stream_delivery import StreamDelivery
from app.feature_store.keys import FeatureKeyBuilder
from app.streaming.kafka_consumer import KafkaEventConsumer
from stream_worker.batch import process_batch
from stream_worker.job import KafkaRedisStreamJob
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.kafka_sink import KafkaSinkOperator
from stream_worker.operators.postgres_sink import PostgreSQLSinkOperator


def event(ref, user="alpha", ts=10):
    return dict(header=dict(partition_key=user, idempotency_key=ref, event_id=ref,
                            event_type="TRANSACTION_INGESTED", timestamp=str(ts)),
                payload=dict(transaction_ref=ref, customer_id=user, amount=125, transaction_type="UPI"))


def test_order_and_replay_across_redis_waves():
    operator = FeatureEnrichmentOperator(redis_client=fakeredis.FakeRedis(decode_responses=True))
    rows = [event("a"), event("b", "beta"), event("c", ts=20), event("d", ts=30)]
    enriched = operator.process_batch(rows)
    assert [e.transaction_ref for e in enriched] == list("abcd")
    assert [e.window_metrics.prior_v1m for e in enriched] == [0, 0, 1, 2]
    retry = operator.process_batch(rows)
    assert [e.window_metrics.to_dict() for e in retry] == [e.window_metrics.to_dict() for e in enriched]
    assert int(operator._get_redis().hget(FeatureKeyBuilder.counters_hash_key("alpha"),
                                          "total_txns_seen")) == 3


@pytest.mark.parametrize("dashboard_timeout", [False, True])
def test_recover_after_db_commit(tmp_path, monkeypatch, dashboard_timeout, caplog):
    sink = PostgreSQLSinkOperator(db_url=f"sqlite:///{tmp_path / 'batch.db'}")
    Base.metadata.create_all(sink.engine)
    with sink.SessionLocal.begin() as db:
        db.add(Merchant(id=uuid.uuid4(), name="Online Merchant", category="Retail"))
    cache = fakeredis.FakeRedis(decode_responses=True)
    producer = Mock()
    producer.send_records.side_effect = [False, True]
    job = KafkaRedisStreamJob(enrichment_op=FeatureEnrichmentOperator(redis_client=cache),
                              postgres_sink=sink, kafka_sink=KafkaSinkOperator(producer))
    monkeypatch.setattr(job.decision_op, "evaluate", lambda **kw: ("BLOCK", "High", ["TEST"]))
    decoder = KafkaEventConsumer()
    rows = [decoder._decode_event(event("a")), decoder._decode_event(event("b", ts=20))]
    with pytest.raises(RuntimeError, match="acknowledgement"):
        process_batch(job, [rows[0], *rows])
    with sink.SessionLocal() as db:
        for model in (StreamDelivery, Transaction, FraudPrediction, FraudAlert, AuditLog, ShapJob):
            assert db.query(model).count() == 2
    monkeypatch.setattr(job.enrichment_op, "process_batch", Mock(side_effect=AssertionError))
    if dashboard_timeout:
        from redis.exceptions import TimeoutError as RedisTimeout
        notifications = Mock()
        notifications.pipeline.return_value.execute.side_effect = RedisTimeout()
        monkeypatch.setattr(job.enrichment_op, "_get_redis", lambda: notifications)
    assert process_batch(job, rows) == 2
    if dashboard_timeout:
        assert "Dashboard notification failure for 2 committed payments" in caplog.text
    assert process_batch(job, rows) == 0
    first, second = [call.args[0] for call in producer.send_records.call_args_list]
    assert len(first) == 4
    assert [m[2] for m in first] == [m[2] for m in second]
    with sink.SessionLocal() as db:
        assert not db.query(StreamDelivery).count()
        assert db.query(FraudPrediction).count() == 2
    sink.engine.dispose()


def test_partition_failure_cannot_advance_other_offsets():
    callback = Mock(side_effect=[1, RuntimeError("database offline")])
    worker = KafkaEventConsumer(batch_callback=callback)
    worker._running = True
    worker._consumer = Mock()
    first, second = TopicPartition("raw", 0), TopicPartition("raw", 1)
    worker._consumer.poll.return_value = {
        first: [SimpleNamespace(offset=5, value=event("a")), SimpleNamespace(offset=6, value=event("b"))],
        second: [SimpleNamespace(offset=9, value=event("c"))],
    }
    with pytest.raises(RuntimeError, match="database offline"):
        worker._poll_batch()
    worker._consumer.commit.assert_called_once()
    offsets = worker._consumer.commit.call_args.args[0]
    assert list(offsets) == [first] and offsets[first].offset == 7


def test_postgres_alert_labels_match_initial_migration():
    dialect = postgresql.dialect()
    column = FraudAlert.__table__.c.status.type.dialect_impl(dialect)
    for status in AlertStatus:
        assert column.bind_processor(dialect)(status) == status.value


def test_bad_row_requires_confirmed_dead_letter():
    callback = Mock()
    worker = KafkaEventConsumer(batch_callback=callback)
    worker._producer = Mock()
    worker._producer.send_dlq_event.side_effect = [False, True]
    invalid = event("bad")
    invalid["payload"]["merchant"] = "x" * 121
    with pytest.raises(RuntimeError, match="dead letter"):
        worker._process_batch([invalid, event("good")])
    callback.assert_not_called()
    worker._process_batch([invalid, event("good")])
    assert [e.payload.transaction_ref for e in callback.call_args.args[0]] == ["good"]


def test_batch_matches_sequential_features():
    first = FeatureEnrichmentOperator(redis_client=fakeredis.FakeRedis(decode_responses=True))
    second = FeatureEnrichmentOperator(redis_client=fakeredis.FakeRedis(decode_responses=True))
    rows = [event("a"), event("b", ts=12), event("c", ts=8), event("d", ts=5000)]
    rows[1]["payload"]["transaction_status"] = "Failed"
    expected = [first.process_event(row).window_metrics.to_dict() for row in rows]
    assert [e.window_metrics.to_dict() for e in second.process_batch(rows)] == expected
