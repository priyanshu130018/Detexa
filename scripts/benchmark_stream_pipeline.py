"""Run only in a disposable Compose backend with its actual Kafka consumers online."""
import asyncio
import json
import os
import secrets
import time
import uuid
from urllib.parse import urlparse

import httpx
from kafka import KafkaConsumer
import psycopg2
from psycopg2.extras import execute_values
import redis

from app.core.config import settings
from app.feature_store.keys import FeatureKeyBuilder
from stream_worker.config import worker_config


async def exercise(client, db, cache, rate, seconds):
    tag = secrets.token_hex(6)
    total = rate * seconds
    users = [str(uuid.uuid4()) for _ in range(min(total, 4096))]
    with db.cursor() as cur:
        execute_values(cur, """INSERT INTO users
            (id,name,email,hashed_password,is_active,is_admin,created_at) VALUES %s""",
            [(u, u + "@example.invalid") for u in users],
            template="(%s,'Synthetic',%s,'disabled',false,false,now())", page_size=1000)
    registration = await client.post("auth/register", json={
        "name": "Benchmark", "email": tag + "@example.com", "password": secrets.token_hex(16)})
    registration.raise_for_status()
    client.headers["Authorization"] = "Bearer " + registration.json()["access_token"]
    slots = asyncio.Semaphore(24)
    sent, accepted = [], []
    expected = {f"{tag}-{i}" for i in range(total)}
    print("start", tag, rate, total, flush=True)
    start = time.monotonic()

    def payments(first):
        return [dict(transaction_ref=f"{tag}-{i}", user_id=users[i % len(users)],
                     customer_id=f"{tag}-{i % len(users)}", amount=10 + i * 71 % 50000,
                     merchant=f"shop-{i % 32}", transaction_type="UPI", currency="INR")
                for i in range(first, first + 50)]

    async def submit(first):
        await asyncio.sleep(max(0, start + first / rate - time.monotonic()))
        async with slots:
            rows = payments(first)
            sent.append(time.monotonic() - start)
            response = await client.post("streaming/transactions/batch", json=rows)
            response.raise_for_status()
            assert [r["transaction_ref"] for r in response.json()] == [r["transaction_ref"] for r in rows]
            accepted.append(time.monotonic() - start)

    def snapshot():
        with db.cursor() as cur:
            cur.execute("""
                SELECT count(*), count(p.id), count(*) FILTER (
                    WHERE jsonb_array_length(p.shap_values)=5), count(d.transaction_ref)
                FROM transactions t LEFT JOIN fraud_predictions p ON p.transaction_id=t.id
                LEFT JOIN stream_deliveries d ON t.transaction_ref=d.transaction_ref
                WHERE t.transaction_ref LIKE %s
            """, (tag + "-%",))
            return cur.fetchone()

    tasks = [asyncio.create_task(submit(i)) for i in range(0, total, 50)]
    await asyncio.sleep(max(0, start + seconds - time.monotonic()))
    print("window", rate, "sent", sum(t <= seconds for t in sent)*50, "acked",
          sum(t <= seconds for t in accepted)*50, "txn/pred/shap/pending", snapshot(), flush=True)
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    print("submitted", len(sent)*50, "acknowledged", len(accepted)*50,
          "errors", len(errors), "last ack", max(accepted, default=0), flush=True)
    if errors:
        raise errors[0]
    last = persisted = 0
    while True:
        counts = snapshot()
        elapsed = time.monotonic() - start
        if counts[1] == total and not persisted:
            persisted = elapsed
        if counts == (total, total, total, 0):
            break
        if elapsed - last >= 30:
            print("draining", round(elapsed), counts, flush=True)
            last = elapsed
        if elapsed > 1800 or (elapsed > seconds + 30 and counts[0] == 0):
            raise RuntimeError(counts)
        await asyncio.sleep(1)
    print("persisted", persisted, "complete", elapsed, "TPS", total/elapsed, flush=True)

    # Replay a full batch and wait for all partition offsets before checking counts.
    response = await client.post("streaming/transactions/batch", json=payments(0))
    response.raise_for_status()
    from kafka import TopicPartition
    consumer = KafkaConsumer(bootstrap_servers="kafka:9092", api_version=(3, 7, 0),
                             enable_auto_commit=False, group_id=worker_config.kafka_consumer_group)
    try:
        topic = settings.kafka_transactions_topic
        parts = [TopicPartition(topic, i) for i in consumer.partitions_for_topic(topic)]
        ends = consumer.end_offsets(parts)
        for _ in range(120):
            if all((consumer.committed(tp) or 0) >= end for tp, end in ends.items()):
                break
            await asyncio.sleep(.5)
        else:
            raise RuntimeError("Consumer lag did not drain")
    finally:
        consumer.close()
    assert snapshot() == (total, total, total, 0)
    pipe = cache.pipeline(transaction=False)
    for u in users:
        pipe.hget(FeatureKeyBuilder.counters_hash_key(u), "total_txns_seen")
    counters = pipe.execute()
    assert [int(x or 0) for x in counters] == [len(range(i, total, len(users))) for i in range(len(users))]
    with db.cursor() as cur:
        cur.execute("""SELECT t.transaction_ref, p.decision, p.fraud_score
            FROM transactions t JOIN fraud_predictions p ON t.id=p.transaction_id
            WHERE t.transaction_ref LIKE %s""", (tag + "-%",))
        stored = {ref: (decision, float(score)) for ref, decision, score in cur.fetchall()}
        cur.execute("""
            SELECT count(*), count(DISTINCT a.id), count(f.id),
                   count(*) FILTER (WHERE (p.decision <> 'ALLOW' OR p.fraud_score >= %s)
                                     IS DISTINCT FROM (f.id IS NOT NULL)),
                   count(*) FILTER (WHERE f.id IS NOT NULL AND f.shap_values IS DISTINCT FROM p.shap_values)
            FROM transactions t JOIN fraud_predictions p ON p.transaction_id=t.id
            LEFT JOIN audit_logs a ON a.entity_id=t.id::text AND a.action='STREAM_WORKER_PROCESSED'
            LEFT JOIN fraud_alerts f ON f.prediction_id=p.id
            WHERE t.transaction_ref LIKE %s
        """, (worker_config.fraud_threshold, tag + "-%"))
        checks = cur.fetchone()
        print("rows/audits/alerts/wrong alerts/SHAP mismatches", checks, flush=True)
        assert checks[:2] == (total, total) and checks[3:] == (0, 0)
    assert set(stored) == expected
    topic = worker_config.kafka_transactions_scored_topic
    reader = KafkaConsumer(bootstrap_servers="kafka:9092", api_version=(3, 7, 0),
                           group_id=None, enable_auto_commit=False, auto_offset_reset="earliest")
    seen = set()
    duplicates = 0
    try:
        parts = [TopicPartition(topic, i) for i in reader.partitions_for_topic(topic)]
        reader.assign(parts)
        reader.seek_to_beginning(*parts)
        ends = reader.end_offsets(parts)
        deadline = time.monotonic() + 120
        while any(reader.position(p) < end for p, end in ends.items()):
            if time.monotonic() > deadline:
                raise RuntimeError("Scored output read timed out")
            for messages in reader.poll(timeout_ms=1000).values():
                for msg in messages:
                    data = json.loads(msg.value)
                    ref = data["payload"]["transaction_ref"]
                    if ref in expected:
                        duplicates += int(ref in seen)
                        seen.add(ref)
                        decision, score = stored[ref]
                        assert decision.upper() == data["decision"].upper()
                        assert abs(score - data["fraud_score"]) < .00001
    finally:
        reader.close()
    print("verified", len(seen), "duplicate outputs", duplicates, "lag=0 redis=ok", flush=True)
    assert seen == expected and duplicates == 0


async def main(rates=(500, 1000), seconds=60):
    url = os.environ["DATABASE_URL"]
    if (urlparse(url).hostname != "postgres-local" or urlparse(os.environ["REDIS_URL"]).hostname != "redis"
            or os.environ["KAFKA_BOOTSTRAP_SERVERS"] != "kafka:9092"):
        raise SystemExit("Disposable Compose services required")
    db = psycopg2.connect(url)
    db.autocommit = True
    try:
        cache = redis.Redis.from_url(os.environ["REDIS_URL"])
        async with httpx.AsyncClient(base_url="http://backend:8000/api/v1/",
                                     timeout=120, trust_env=False) as client:
            for rate in rates:
                await exercise(client, db, cache, rate, seconds)
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())
