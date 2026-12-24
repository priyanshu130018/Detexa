"""Ordered microbatches for the PostgreSQL + Redis stream worker."""
import logging
import time

from redis.exceptions import RedisError
from sqlalchemy import delete, insert, select, text

from app.core.realtime_broadcaster import publish_scored_transaction_to_redis
from app.db.models import Transaction
from app.db.stream_delivery import StreamDelivery
from app.features.shared_features import build_streaming_payload_from_event


def prepare(job, db, events):
    """Serialize overlapping references, including races across consumer partitions."""
    indexed = {}
    for event in events:
        indexed.setdefault(event.payload.transaction_ref, event)
    refs = list(indexed)
    if db.get_bind().dialect.name == "postgresql":
        db.execute(text("""
            SELECT pg_advisory_xact_lock(k) FROM (
                SELECT DISTINCT hashtextextended(ref, 20) AS k
                FROM unnest(CAST(:refs AS text[])) AS ref ORDER BY k
            ) locks
        """), {"refs": refs})
    existing = set(db.scalars(select(Transaction.transaction_ref).where(
        Transaction.transaction_ref.in_(refs))))
    pending = {}
    if existing:
        pending = {row.transaction_ref: dict(transaction_ref=row.transaction_ref,
                    messages=row.messages, dashboard=row.dashboard)
                   for row in db.scalars(select(StreamDelivery).where(
                       StreamDelivery.transaction_ref.in_(existing)))}
    raw = [event.model_dump() for ref, event in indexed.items() if ref not in existing]
    if raw:
        started = time.monotonic()
        enriched = job.enrichment_op.process_batch(raw)
        service = job.scoring_op.inference_service
        rows = [({k: v for k, v in build_streaming_payload_from_event(e).items() if v is not None},
                 e.window_metrics.to_dict(), None) for e in enriched]
        scored = service.predict_deferred_batch(rows)
        records, deliveries = [], []
        for event, (result, task) in zip(enriched, scored, strict=True):
            score = float(result.fraud_probability)
            decision, risk, reasons = job.decision_op.evaluate(event=event, ml_fraud_score=score)
            latency = (time.monotonic() - started) * 1000
            args = (event, score, risk, decision, reasons, None, latency)
            messages = []
            if not job.kafka_sink.emit_scored_and_alerts(*args, result.model_version, messages=messages):
                raise RuntimeError("Could not prepare outbound Kafka messages")
            records.append(dict(event=event, fraud_score=score, risk_level_str=risk,
                                decision_str=decision, reason_codes=reasons, shap_drivers=None,
                                latency_ms=latency, model_version=result.model_version, shap_task=task))
            delivery = dict(transaction_ref=event.transaction_ref, messages=messages,
                            dashboard=job.dashboard(*args))
            pending[event.transaction_ref] = delivery
            deliveries.append(delivery)
        job.postgres_sink.write_batch(db, records)
        db.execute(insert(StreamDelivery), deliveries)
    return [pending[ref] for ref in refs if ref in pending]


def process_batch(job, events, *, with_counts=False):
    """Offset commit is the caller's last step. Replays reuse the original message IDs."""
    factory = job.postgres_sink.SessionLocal
    with factory.begin() as db:
        pending = prepare(job, db, events)
    if not pending:
        return (0, 0) if with_counts else 0
    # DELETE RETURNING claims the rows without another round trip. Keep the
    # deletion uncommitted until send succeeds. A competing replay waits,
    # then sees no rows, or takes ownership if this transaction rolls back.
    with factory.begin() as db:
        ref = StreamDelivery.transaction_ref
        claimed = set(db.scalars(delete(StreamDelivery).where(
            ref.in_([row["transaction_ref"] for row in pending])).returning(ref)))
        owned = [row for row in pending if row["transaction_ref"] in claimed]
        if not owned:
            return (0, 0) if with_counts else 0
        messages = [message for row in owned for message in row["messages"]]
        if not job.kafka_sink.producer.send_records(messages):
            raise RuntimeError("Outbound acknowledgement missing, retry partition")

    # Kafka has acknowledged delivery and the outbox deletion has committed.
    # A transient dashboard outage must not replay durable messages.
    try:
        client = job.enrichment_op._get_redis()
        if client is None:
            raise RedisError("Redis unavailable")
        pipe = client.pipeline(transaction=False)
        for row in owned:
            publish_scored_transaction_to_redis(row["dashboard"], redis_client=pipe)
        pipe.execute()
    except (RedisError, OSError) as exc:
        logging.getLogger(__name__).warning(
            "Dashboard notification failure for %d committed payments (%s)",
            len(owned), type(exc).__name__)
    if with_counts:
        return len(owned), sum(row["dashboard"]["decision"] in ("BLOCK", "REVIEW") for row in owned)
    return len(owned)
