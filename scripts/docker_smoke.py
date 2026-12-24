"""Run inside the API container on a disposable stack. Creates one user and three payments."""
import os
import secrets
import time
from urllib.parse import urlparse

import httpx
import psycopg2
import redis

from app.feature_store.keys import FeatureKeyBuilder


def main():
    database = os.environ["DATABASE_URL"]
    cache = os.environ["REDIS_URL"]
    if (urlparse(database).hostname != "postgres-local" or
            urlparse(cache).hostname != "redis" or
            os.environ["KAFKA_BOOTSTRAP_SERVERS"] != "kafka:9092"):
        raise SystemExit("This smoke test requires local Compose services.")

    tag = secrets.token_hex(8)
    with httpx.Client(base_url="http://frontend/api/v1/", timeout=20, trust_env=False) as client:
        registration = client.post("auth/register", json={
            "name": "Docker Test", "email": f"{tag}@example.com",
            "password": secrets.token_hex(16),
        })
        registration.raise_for_status()
        user = registration.json()
        client.headers["Authorization"] = "Bearer " + user["access_token"]
        response = client.post("predict/realtime?defer_shap=true", json={
            "customer_id": tag, "transaction_amount": 200, "transaction_type": "UPI",
        })
        response.raise_for_status()
        ticket = response.json()
        assert ticket["shap_status"] == "pending" and ticket["shap_drivers"] is None
        for _ in range(50):
            result = client.get(f"predict/realtime/shap/{ticket['explanation_id']}")
            result.raise_for_status()
            if result.json()["status"] != "pending":
                break
            time.sleep(0.1)
        assert result.json()["status"] == "ready" and len(result.json()["shap_drivers"]) == 5
        payments = [
            {"customer_id": tag, "transaction_ref": f"{tag}-{i}", "amount": 200 + i,
             "transaction_type": "UPI", "timestamp": int(time.time()) + i}
            for i in range(3)
        ]
        batch = client.post("predict/realtime/batch", json=payments)
        batch.raise_for_status()
        tickets = batch.json()
        assert len(tickets) == 3
        for item in tickets:
            for _ in range(50):
                reply = client.get(f"predict/realtime/shap/{item['explanation_id']}")
                reply.raise_for_status()
                if reply.json()["status"] == "ready":
                    break
                time.sleep(.1)
            assert len(reply.json()["shap_drivers"]) == 5
        first = client.post("streaming/transactions", json=payments[0])
        first.raise_for_status()
        assert first.status_code == 202
        batch = client.post("streaming/transactions/batch", json=payments[1:])
        batch.raise_for_status()
        assert batch.status_code == 202
        assert [r["transaction_ref"] for r in batch.json()] == [f"{tag}-1", f"{tag}-2"]

    with psycopg2.connect(database, connect_timeout=5) as conn, conn.cursor() as cur:
        for _ in range(30):
            cur.execute("""
                SELECT t.transaction_ref, p.decision, p.fraud_score, p.shap_values
                FROM transactions t JOIN fraud_predictions p ON p.transaction_id = t.id
                WHERE t.transaction_ref LIKE %s ORDER BY t.transaction_ref
            """, (tag + "-%",))
            rows = cur.fetchall()
            if len(rows) == 3 and all(row[3] for row in rows):
                break
            time.sleep(1)
    assert [row[0] for row in rows] == [f"{tag}-{i}" for i in range(3)], rows
    assert all(decision and 0 <= score <= 1 and len(drivers) == 5 for _, decision, score, drivers in rows)
    client = redis.Redis.from_url(cache, socket_timeout=5)
    count = client.zcard(FeatureKeyBuilder.transactions_zset_key(user["user_id"]))
    assert count == 3, count
    print("Three payments accepted, scored, persisted and explained. Redis counts verified.")


if __name__ == "__main__":
    main()
