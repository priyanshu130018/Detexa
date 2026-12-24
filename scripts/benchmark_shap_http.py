"""Run inside the backend container of a disposable Compose stack."""
import asyncio
from collections import Counter
import os
import secrets
import time
from urllib.parse import urlparse

import httpx
import psycopg2


async def exercise(client, db, rate, seconds=60, concurrency=96):
    tag = secrets.token_hex(8)
    registration = await client.post("auth/register", json={
        "name": "Benchmark", "email": f"{tag}@example.com", "password": secrets.token_hex(16)})
    registration.raise_for_status()
    user = registration.json()
    client.headers["Authorization"] = "Bearer " + user["access_token"]
    active, tickets, latency, errors = set(), set(), [], Counter()
    start = time.monotonic()

    async def submit(i):
        before = time.monotonic()
        try:
            response = await client.post("predict/realtime?defer_shap=true", json={
                "customer_id": f"{tag}-{i % 500}", "transaction_type": "UPI",
                "transaction_amount": 10 + (i * 71) % 50000, "transaction_hour": i % 24})
            if response.status_code != 200:
                errors[str(response.status_code)] += 1
                return
            body = response.json()
            if body.get("shap_status") != "pending":
                errors["inline"] += 1
                return
            tickets.add(body["explanation_id"])
            latency.append(time.monotonic() - before)
        except Exception as exc:
            errors[type(exc).__name__] += 1

    def snapshot():
        with db.cursor() as cur:
            cur.execute("""
                SELECT id::text, state, CASE WHEN state='ready' THEN jsonb_array_length(result)
                ELSE 0 END FROM shap_jobs WHERE owner_id=%s
            """, (user["user_id"],))
            rows = cur.fetchall()
        return {key for key, state, n in rows if state == "ready" and n == 5}, Counter(
            state for _, state, _ in rows)

    sent = 0
    for tick in range(seconds * 100):
        await asyncio.sleep(max(0, start + tick / 100 - time.monotonic()))
        for i in range(tick * rate // 100, (tick + 1) * rate // 100):
            if len(active) >= concurrency:
                break
            task = asyncio.create_task(submit(i))
            active.add(task)
            task.add_done_callback(active.discard)
            sent += 1
    await asyncio.sleep(max(0, start + seconds - time.monotonic()))
    print(rate, "offered", rate * seconds, "sent", sent, "client_dropped", rate * seconds - sent,
          "pending_http", len(active), "window", time.monotonic() - start, snapshot()[1], flush=True)
    await asyncio.gather(*active)
    while True:
        ready, states = snapshot()
        elapsed = time.monotonic() - start
        if tickets <= ready or elapsed > seconds + 180 or states["failed"]:
            break
        await asyncio.sleep(.5)
    latency.sort()
    print(rate, "tickets", len(tickets), "errors", errors, "completed", len(ready & tickets),
          "elapsed", elapsed, "completed_tps", len(ready & tickets) / elapsed,
          "http_p95_ms", latency[int(.95 * len(latency))] * 1000 if latency else None, flush=True)
    assert tickets and tickets == ready and len(tickets) == len(latency)
    result = await client.get("predict/realtime/shap/" + next(iter(tickets)))
    assert result.json()["status"] == "ready"


async def main():
    url = os.environ["DATABASE_URL"]
    if urlparse(url).hostname != "postgres-local":
        raise SystemExit("Requires disposable Compose database")
    db = psycopg2.connect(url)
    db.autocommit = True
    try:
        async with httpx.AsyncClient(base_url="http://backend:8000/api/v1/",
                                     timeout=30, trust_env=False) as client:
            for rate in (500, 1000):
                await exercise(client, db, rate)
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())
