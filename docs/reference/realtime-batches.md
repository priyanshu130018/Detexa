# Real-time batches

Both endpoints require the same bearer token as their single-payment counterparts.
Submit a JSON array of 1 to 64 payments. Results follow input order. Keep using
single-payment routes for isolated arrivals. Waiting to fill a batch adds latency.

## Scoring

`POST /api/v1/predict/realtime/batch` accepts TransactionIn objects. Example body

```json
[
  {"customer_id":"sample-1","transaction_amount":275,"transaction_type":"UPI"},
  {"customer_id":"sample-2","transaction_amount":810,"transaction_type":"UPI"}
]
```

Each payment uses the existing validation, live features and decision thresholds.
The service reads Redis with a shared time cutoff and a non-transactional
pipeline, then runs native XGBoost once. This read-only scoring call does not
advance customer history. Two payments for the same customer can see the
same prior transactions. Use streaming ingestion for stateful processing.

The response includes decisions and private pending SHAP tickets after the
database commit. Poll `GET /api/v1/predict/realtime/shap/{explanation_id}`.
Completed tickets expire after five minutes. An unavailable native engine
returns HTTP 503. Request latency includes feature reads and persistence.
The model's latency_ms field measures inference work within the batch.

## Ingestion

`POST /api/v1/streaming/transactions/batch` accepts TransactionPayload objects.
Use stable unique transaction references.

```json
[
  {"transaction_ref":"demo-001","amount":275,"transaction_type":"UPI"},
  {"transaction_ref":"demo-002","amount":810,"transaction_type":"UPI"}
]
```

With Kafka enabled, HTTP 202 means all sends were acknowledged by the broker.
It does not confirm scoring. HTTP 503 can mean partial delivery. Preserve the
original references on retry. Consumers can encounter duplicates. Offline mode
only buffers records in process and is unsuitable for durability tests.

## Reproduce

Use the disposable `ci-db` service from the [CI workflow](../../.github/workflows/ci.yml)
with isolated Kafka and Redis instances. Run from the repository root using a POSIX shell.

```sh
export COMPOSE_PROJECT_NAME=detexa-batch-test
docker compose up -d --build --wait --scale shap-worker=5 backend shap-worker
docker compose exec -T backend python - < scripts/benchmark_realtime_batches.py
```

The local run used two API processes with OMP_NUM_THREADS and OPENBLAS_NUM_THREADS
set to 1, five SHAP containers, Redis, PostgreSQL and Kafka on one Docker host.
The client ran inside the API container. Each 60-second window scheduled 50
payments per request with up to 12 concurrent requests. Scheduled requests
wait for a slot and are never discarded. The reported p95 measures scheduled
batch arrival to HTTP response and includes client queueing.

The ingestion test reads back all unique references from Kafka. The scoring
test uses separate synthetic payments, queries stored five-driver results by
ticket and checks a sample through the polling API. The load test bypasses
Nginx and the stateful Kafka consumer. The Docker smoke test exercises that
consumer with three payments including a two-payment batch.

## Results

| Route | Target TPS | Sent by 60 s | Responses by 60 s | Last response (s) | Scheduled p95 (ms) | Verified total |
|---|---:|---:|---:|---:|---:|---:|
| Ingestion | 500 | 30,000 | 30,000 | 59.959 | 96.85 | 30,000 |
| Ingestion | 1,000 | 60,000 | 60,000 | 59.971 | 117.15 | 60,000 |
| Scoring | 500 | 30,000 | 30,000 | 59.975 | 990.79 | 30,000 |
| Scoring | 1,000 | 60,000 | 59,950 | 60.088 | 90.85 | 60,000 |

There were zero client drops and zero HTTP errors. The scoring test used
synthetic UPI requests across 500 repeating customer keys with empty
Redis histories. These are throughput measurements, not accuracy estimates.
The first scoring window included startup effects. The p95 difference needs
repeat runs before drawing conclusions about latency at higher rates.

At the cutoff, 19,200 and 19,122 explanations respectively were ready.
All five-driver results were verified by 90.121 and 167.161 seconds
including polling. The SHAP workers did not keep up with either rate.
Queue capacity must account for the difference between arrival and
completion rates. These results do not demonstrate sustained full
Kafka-to-prediction throughput or multi-host performance.
