"""Run inside a disposable backend container with only synthetic traffic."""
import asyncio
from collections import Counter
import os
import secrets
import time
from urllib.parse import urlparse

import httpx
import psycopg2

BATCH = 50


async def exercise(client, db, rate, seconds, ingest):
    tag = secrets.token_hex(8)
    registration = await client.post("auth/register", json={
        "name": "Benchmark", "email": f"{tag}@example.com", "password": secrets.token_hex(16)})
    registration.raise_for_status()
    user = registration.json()
    client.headers["Authorization"] = "Bearer " + user["access_token"]
    total = seconds * rate
    path = "streaming/transactions/batch" if ingest else "predict/realtime/batch"
    slots = asyncio.Semaphore(12)
    accepted, ready, latency, sent, errors = {}, set(), [], [], Counter()
    start = time.monotonic()

    async def submit(first):
        due = start + first / rate
        await asyncio.sleep(max(0, due - time.monotonic()))
        async with slots:
            payload = []
            for i in range(first, first + BATCH):
                amount = 10 + (i * 71) % 50000
                row = dict(customer_id=f"{tag}-{i % 500}", transaction_type="UPI")
                if ingest:
                    row.update(transaction_ref=f"{tag}-{i}", amount=amount, timestamp=int(time.time()))
                else:
                    row.update(transaction_amount=amount, transaction_hour=i % 24)
                payload.append(row)
            sent.append(time.monotonic() - start)
            try:
                response = await client.post(path, json=payload)
                response.raise_for_status()
                rows = response.json()
                assert len(rows) == BATCH
                elapsed = time.monotonic() - start
                for i, result in enumerate(rows):
                    if ingest:
                        key = result["transaction_ref"]
                        assert key == payload[i]["transaction_ref"] and result["status"] == "QUEUED"
                    else:
                        key = result["explanation_id"]
                        assert result["shap_status"] == "pending" and 0 <= result["fraud_probability"] <= 1
                    accepted[key] = elapsed
                latency.append(time.monotonic() - due)
            except Exception as exc:
                errors[str(getattr(getattr(exc, "response", None), "status_code", type(exc).__name__))] += BATCH

    def snapshot():
        with db.cursor() as cur:
            cur.execute("""
                SELECT id::text FROM shap_jobs WHERE owner_id=%s AND state='ready'
                AND jsonb_array_length(result)=5
            """, (user["user_id"],))
            ready.update(row[0] for row in cur)

    print(path, rate, "starting", total, flush=True)
    tasks = [asyncio.create_task(submit(i)) for i in range(0, total, BATCH)]
    await asyncio.sleep(max(0, start + seconds - time.monotonic()))
    if not ingest:
        snapshot()
    print(rate, "window sent", sum(t <= seconds for t in sent) * BATCH,
          "accepted", sum(t <= seconds for t in accepted.values()), "ready", len(ready), flush=True)
    await asyncio.gather(*tasks)
    latency.sort()
    print(rate, "sent", len(sent) * BATCH, "last send", round(max(sent), 3),
          "accepted", len(accepted), "errors", errors, "last response", round(max(accepted.values(), default=0), 3),
          "scheduled p95 ms", round(latency[int(.95 * len(latency))] * 1000, 2) if latency else None, flush=True)
    if errors or len(accepted) != total:
        raise RuntimeError("Missing receipts")
    if ingest:
        from kafka import KafkaConsumer
        from app.core.config import settings
        import json
        consumer = KafkaConsumer(settings.kafka_transactions_topic, bootstrap_servers="kafka:9092",
                                 api_version=(3, 7, 0), auto_offset_reset="earliest",
                                 enable_auto_commit=False, group_id=None, consumer_timeout_ms=15000)
        try:
            for msg in consumer:
                ref = json.loads(msg.value)["payload"]["transaction_ref"]
                if ref in accepted:
                    ready.add(ref)
                if len(ready) == total:
                    break
        finally:
            consumer.close()
    else:
        while len(ready) < total and time.monotonic() - start < seconds + 900:
            await asyncio.sleep(1)
            snapshot()
        result = await client.get("predict/realtime/shap/" + next(reversed(accepted)))
        assert result.json()["status"] == "ready"
    print(rate, "verified", len(ready), "including verification seconds",
          round(time.monotonic() - start, 3), flush=True)
    assert ready == set(accepted)


async def main(seconds=60):
    url = os.environ["DATABASE_URL"]
    if urlparse(url).hostname != "postgres-local" or os.environ["KAFKA_BOOTSTRAP_SERVERS"] != "kafka:9092":
        raise SystemExit("Requires disposable Compose stack")
    db = psycopg2.connect(url)
    db.autocommit = True
    try:
        async with httpx.AsyncClient(base_url="http://backend:8000/api/v1/",
                                     timeout=120, trust_env=False) as client:
            for ingest in (True, False):
                for rate in (500, 1000):
                    await exercise(client, db, rate, seconds, ingest)
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())
