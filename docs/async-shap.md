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

When Redis cannot accept a pending record or the queue is full, the caller
computes the explanation inline. The response then includes `shap_status`
and no ticket. Requests without the query flag and the existing transaction
endpoint retain inline explanations.

## Stream worker

By default the worker commits the prediction and any alert before queuing
TreeSHAP. Scored Kafka events may have null explanation fields. Consumers
that need the drivers immediately can set `ASYNC_SHAP=false` in the worker
environment and restart it. In-memory SQLite uses inline explanations.

A background thread writes only the prediction and alert SHAP columns in a
separate transaction keyed by prediction ID. Duplicate deliveries do not
schedule new work against the original prediction. There is no second Kafka
decision event. An explanation failure does not reverse a fraud decision.

Each process uses two threads with a combined limit of 128 outstanding jobs.
The job holds the original model reference, feature names and a read-only
copy of the transformed row. It never re-reads changing Redis features. When
saturated, the stream worker computes inline before sending the Kafka event.

The queue is process-local. A crash can lose queued work. If Redis or the
database fails during result delivery, the failure is logged and a ticket can
remain pending until expiry. Use a durable outbox before relying on this for
guaranteed explanation delivery.

## Local sustained benchmark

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
