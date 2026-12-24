# Deferred TreeSHAP explanations

## Real-time API

Authenticated requests to `POST /api/v1/predict/realtime?defer_shap=true`
receive the decision, risk level and probability immediately after scoring and
queue submission. A pending response has `shap_status="pending"`, a UUID in
`explanation_id` and null `shap_drivers`. Only the same authenticated user can
retrieve the result through `GET /api/v1/predict/realtime/shap/{explanation_id}`.
Check the returned `status` for `pending`, `ready` or `failed`. Use bounded
polling with backoff. Completed results expire after five minutes. Missing,
expired and other users' IDs return HTTP 404.

If submission fails, the API attempts inline computation without issuing
a ticket. The default synchronous endpoint behavior remains unchanged.

## Deploy and operate

Apply `alembic upgrade head` from backend before starting producers. Run
`python -m app.ml.inference.shap_worker` with the same PostgreSQL database
and model artifacts as the API and stream worker. Compose starts one worker.
Scale with `docker compose up -d --scale shap-worker=6` after building the
backend image. Use PostgreSQL for concurrent consumers. In-memory SQLite
streaming runs inline. Set `ASYNC_SHAP=false` for inline stream explanations.

Stream predictions, alerts and explanation jobs commit together. Replays
cannot schedule another job for an existing prediction. Kafka events can
contain null SHAP fields. Read the saved prediction for the completed result.
Workers update only explanation fields on predictions and alerts.

Workers claim up to 16 rows with SKIP LOCKED. A 60-second lease permits
recovery after a crash. Execution is at least once. Only the current lease
holder can commit a result. Computation failures retry after 1, 2, 4 and
8 seconds. A fifth failure or expired fifth lease marks the job failed.
Each attempt checks the model version and ordered feature names. Use a
unique version for every model release and drain outstanding jobs before
switching versions. Jobs retain transformed float32 inputs until terminal
status. Protect the database and backups accordingly. Workers purge terminal
jobs after five minutes. Saved predictions retain their explanations.

Monitor queued count, overdue leases, disk usage and failures. The queue has
no admission limit. Alert on sustained backlog growth and collect failure
counts before cleanup. Worker heartbeats only indicate a responsive loop.

## Load and crash benchmark

From backend, set DATABASE_URL to a disposable PostgreSQL instance on
127.0.0.1, set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1, then run
`python ../scripts/benchmark_durable_shap.py <IEEE-CIS-data-directory>`.
The harness creates and drops its own schema, forces a process to exit
after claiming eight jobs with a two-second test lease, and verifies the
recovered results. It then submits preprocessed holdout rows in 50 ms
batches over two 30-second windows. Six independent consumers run on one
host. This measures queue delivery and exact TreeSHAP for API jobs.
It excludes HTTP, scoring, Kafka and stream prediction writes. The older
benchmark_shap.py measures only the in-process executor baseline.

| Queue index | Offered jobs/s | Ready at 30 s | Backlog | Extra drain (s) | Completed/s including drain |
|---|---:|---:|---:|---:|---:|
| Initial | 500 | 10,722 | 4,278 | 13.02 | 348.7 |
| Initial | 1,000 | 6,562 | 23,438 | 154.44 | 162.7 |
| Final | 500 | 8,619 | 6,381 | 21.55 | 291.0 |
| Final | 1,000 | 10,642 | 19,358 | 56.42 | 347.1 |

Both runs recovered 8/8 abandoned jobs and finished all 45,000 submitted
jobs each. Host load varied and some tests overlapped the initial run.
These single runs cannot isolate the index effect. Neither sustained
the offered rates. Measure across hosts before sizing production workers.

## Historical in-process benchmark


Detexa 3.0.0-ieee-cis on Windows, 16 logical CPUs, Python 3.11.6.
The same scoring path ran with inline and deferred explanations.
Each rate ran for 60 seconds per mode. These are local measurements,
not a production service-level guarantee.

| Offered TPS | Mode | Completed TPS | Decision work p95 (ms) | Arrival to decision p95 (ms) | Arrival to SHAP p95 (ms) | Arrival to SHAP p99 (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 60 | synchronous | 59.91 | 31.34 | 4725.06 | 4725.06 | 4785.31 |
| 60 | asynchronous | 60.01 | 4.48 | 4.98 | 30.08 | 52.87 |
| 100 | synchronous | 89.88 | 21.33 | 7165.96 | 7165.96 | 7283.60 |
| 100 | asynchronous | 100.00 | 4.13 | 4.69 | 40.76 | 88.27 |

All 9,600 paired events across the two rates matched in score, decision,
risk, reason codes and exact SHAP drivers. No submission fell back to
inline processing. The 100 TPS run drained its last jobs in about 119 ms.
Scheduled arrivals can accumulate a backlog even when average throughput
is close to the target. Compare decision work separately from waiting time.

All 88,581 original holdout probabilities matched the saved baseline.
At threshold 0.338085 the model caught 1,522 frauds, missed 1,561 and
flagged 1,480 legitimate payments. A separate check against commit
9508994 matched all 200 replayed scores and top-five explanations.

## Reproduce the sustained comparison

From the backend directory, with the original IEEE-CIS data available, run

```sh
python ../scripts/benchmark_shap.py --rate 60 --seconds 60
python ../scripts/benchmark_shap.py --rate 100 --seconds 60
```

Each run uses the last rate times duration payments from the chronological
holdout. The two rates overlap. One consumer replays the same rows inline
and then deferred. Timings start at scheduled arrival, including backlog.
Decision work excludes waiting for scheduled arrival. Throughput counts
decisions over elapsed time through the final decision. All jobs must finish
before comparing scores, decisions, reasons and exact top-five drivers.
The replay uses local enrichment and in-memory result collection. Broker,
database, Redis and HTTP latency are excluded.
