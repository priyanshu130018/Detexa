"""Run only in a disposable Compose backend with its actual Kafka consumers online."""
import asyncio
import json
import os
import secrets
import time
import uuid
from urllib.parse import urlparse

import httpx
import numpy as np
from kafka import KafkaConsumer
import psycopg2
from psycopg2.extras import execute_values
import redis

from app.core.config import settings
from app.feature_store.keys import FeatureKeyBuilder
from stream_worker.config import worker_config


def report_latency(db, tag, total, rate, epoch, seconds, acknowledgements):
    """On a fresh benchmark DB, t is inserted once and p is last updated by SHAP."""
    prediction = np.full(total, np.nan)
    explanation = np.full(total, np.nan)
    with db.cursor() as cur:
        cur.execute("""
            SELECT t.transaction_ref,
                   extract(epoch FROM pg_xact_commit_timestamp(t.xmin))::float8,
                   extract(epoch FROM pg_xact_commit_timestamp(p.xmin))::float8
            FROM transactions t JOIN fraud_predictions p ON p.transaction_id=t.id
            WHERE t.transaction_ref LIKE %s
        """, (tag + "-%",))
        for ref, predicted, explained in cur:
            i = int(ref.rsplit("-", 1)[1])
            prediction[i], explanation[i] = predicted, explained
    due = np.arange(total) // 50 * 50 / rate
    for stage, commits in (("ack", acknowledgements), ("prediction", prediction - epoch),
                           ("explanation", explanation - epoch)):
        latency = commits - due
        if not np.isfinite(latency).all() or (latency < 0).any():
            raise RuntimeError(f"Missing or invalid {stage} timestamps")
        print(stage, "p50/p95/p99 ms", np.percentile(latency * 1000, [50, 95, 99]).round(2).tolist(),
              "by cutoff", int((commits <= seconds).sum()), "last s", round(float(commits.max()), 3),
              flush=True)
    if (explanation < prediction).any():
        raise RuntimeError("Invalid commit ordering")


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
    sent, accepted, retries = [], [], []
    expected = {f"{tag}-{i}" for i in range(total)}
    print("start", tag, rate, total, flush=True)
    with db.cursor() as cur:
        cur.execute("SHOW track_commit_timestamp")
        timing = cur.fetchone()[0] == "on"
    if seconds >= 300 and not timing:
        raise RuntimeError("Start disposable PostgreSQL with track_commit_timestamp=on")
    acknowledgements = np.full(total, np.nan)
    # Driver and database containers share a kernel clock on this Compose host.
    epoch, start = time.time(), time.monotonic()
    print("anchor epoch", epoch, flush=True)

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
            # A lost HTTP response leaves broker delivery ambiguous. Reuse the
            # exact reference and account for every retry in scheduled latency.
            for attempt in range(3):
                try:
                    response = await client.post("streaming/transactions/batch", json=rows)
                    break
                except httpx.TransportError as exc:
                    if attempt == 2:
                        raise
                    retries.append(first)
                    print("transport retry", first, type(exc).__name__, flush=True)
                    await asyncio.sleep(.25 * (attempt + 1))
            response.raise_for_status()
            assert [r["transaction_ref"] for r in response.json()] == [r["transaction_ref"] for r in rows]
            accepted.append(time.monotonic() - start)
            acknowledgements[first:first + 50] = accepted[-1]

    def snapshot():
        nonlocal db
        for attempt in range(31):
            try:
                return read_counts()
            except (psycopg2.OperationalError, psycopg2.InterfaceError):
                if attempt == 30:
                    raise
                print("monitor disconnected, retrying", attempt + 1, flush=True)
                time.sleep(5)
                try:
                    db = open_monitor()
                except psycopg2.OperationalError:
                    continue

    def read_counts():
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
    for tick in range(60, seconds, 60):
        await asyncio.sleep(max(0, start + tick - time.monotonic()))
        print("progress", rate, tick, "sent", len(sent)*50, "acked", len(accepted)*50, flush=True)
    await asyncio.sleep(max(0, start + seconds - time.monotonic()))
    # Keep the synchronous aggregate query off the HTTP event loop while
    # outstanding responses arrive. No other task touches this connection.
    window = await asyncio.to_thread(snapshot)
    print("window", rate, "sent", sum(t <= seconds for t in sent)*50, "acked",
          sum(t <= seconds for t in accepted)*50, "txn/pred/shap/pending", window, flush=True)
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [r for r in results if isinstance(r, Exception)]
    print("submitted", len(sent)*50, "acknowledged", len(accepted)*50,
          "errors", len(errors), "batch retries", len(retries), "last ack", max(accepted, default=0), flush=True)
    if errors:
        raise errors[0]
    print("ack ms", np.percentile((acknowledgements - np.arange(total) // 50 * 50 / rate) * 1000, [50,95,99]), flush=True)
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
        if elapsed > max(1800, 12 * seconds) or (elapsed > seconds + 30 and counts[0] == 0):
            raise RuntimeError(counts)
        await asyncio.sleep(15 if seconds >= 300 else 1)
    print("persisted", persisted, "complete", elapsed, "TPS", total/elapsed, flush=True)

    if timing:
        # Commit timestamps use wall time. A sleeping host can advance that
        # clock without advancing the driver's monotonic schedule.
        with db.cursor() as cur:
            cur.execute("SELECT extract(epoch FROM clock_timestamp())::float8")
            skew = (cur.fetchone()[0] - epoch) - (time.monotonic() - start)
        print("database clock skew seconds", round(skew, 4), flush=True)
        if abs(skew) > 1:
            raise RuntimeError("Clock discontinuity, discard timings and rerun on an awake host")
        report_latency(db, tag, total, rate, epoch, seconds, acknowledgements)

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
    return db


def open_monitor():
    # Restrict only this read-heavy measurement session, never the worker pool.
    db = psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=10,
                          options="-c max_parallel_workers_per_gather=0")
    db.autocommit = True
    return db


async def main(rates=(500, 1000), seconds=60):
    url = os.environ["DATABASE_URL"]
    if (urlparse(url).hostname != "ci-db" or urlparse(os.environ["REDIS_URL"]).hostname != "redis"
            or os.environ["KAFKA_BOOTSTRAP_SERVERS"] != "kafka:9092"):
        raise SystemExit("The isolated CI database and brokers are required")
    db = open_monitor()
    try:
        cache = redis.Redis.from_url(os.environ["REDIS_URL"])
        async with httpx.AsyncClient(base_url="http://backend:8000/api/v1/",
                                     timeout=120, trust_env=False) as client:
            for rate in rates:
                db = await exercise(client, db, cache, rate, seconds)
    finally:
        db.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--rate", type=int, choices=(500, 1000))
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("duration must be positive")
    asyncio.run(main((args.rate,) if args.rate else (500, 1000), args.seconds))
