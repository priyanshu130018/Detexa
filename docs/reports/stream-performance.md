# Five-minute streaming measurements

These historical measurements used a dedicated PostgreSQL server with commit
timestamps enabled and 256 MB of shared memory. For reproduction, use the
isolated `ci-db` environment in the [CI workflow](../../.github/workflows/ci.yml)
and enable commit timestamps on that test service. The benchmark overlay adjusts
the web ports and Redis limits. The normal deployment stores data in Neon.

```sh
export COMPOSE_PROJECT_NAME=detexa-profile
export COMPOSE_FILE=docker-compose.yml:docker-compose.benchmark.yml
docker compose up -d --build --wait backend
docker compose exec -T backend python - < scripts/profile_stream_worker.py
```

The profile assumes no concurrent consumers and an idle queue. For a fresh
load test, use a separate project after stopping the profiling stack. From
the repository root in a POSIX shell, keeping COMPOSE_FILE set, run

```sh
docker compose down
export COMPOSE_PROJECT_NAME=detexa-five-minute
docker compose up -d --build --wait --scale streaming-worker=4 --scale shap-worker=3 backend streaming-worker shap-worker
docker compose exec -T backend python - --seconds 300 < scripts/benchmark_stream_pipeline.py
```

Use `--rate 500` or `--rate 1000` after the duration for one window. The
default duration stays at 60 seconds. The scripts create synthetic records
and Kafka topics. Do not run them against a production stack.

## Profile

The worker profile runs one warm-up batch then measures 16 batches of 128
synthetic payments on one process. Times are cumulative seconds from
cProfile and include nested calls. The measurements are separate runs with
profiling overhead, and are useful for attribution rather than sizing.

| Stage | Commit 20 | Optimized |
|---|---:|---:|
| Total | 28.662 | 11.039 |
| Exact TreeSHAP calculation | 17.794 | 3.599 |
| Batched SHAP result writes | 1.875 | 0.382 |
| Single-row feature encoding | 0.638 | 0.100 |
| Redis enrichment | 1.750 | 1.340 |
| Database batch preparation and inserts | 1.784 | 1.850 |

The numerical XGBoost worker reuses an explanation only when every split
in every tree, including off-path nodes, has the same comparison outcome.
Missing inputs get a separate bin. The per-worker cache holds at most 8,192
entries and belongs to one immutable booster. Replace the worker on a model
change. Other booster types, categorical splits and unsupported model formats
fall back to ordinary exact TreeSHAP. Cache entries hold bin signatures and
top drivers in memory. Treat both as sensitive. In the synthetic profile
1,722 of 2,176 rows including warm-up reused results. Different traffic
can produce a much lower hit rate.

PostgreSQL now receives typed JSONB recordsets for result writes. This
avoids compiling a separate SQL expression per bound cell. Feature encoding
reuses column positions and still reads the active model's fitted maps.
Window metrics contain only scalars, so a shallow copy suffices.

## Measurement method

Each window schedules 50-payment HTTP batches with at most 24 outstanding
requests. The driver waits for capacity without dropping scheduled arrivals.
It uses 4,096 recurring customers and 32 merchants per window. The driver,
API, Kafka, Redis, PostgreSQL, four partition consumers and three explanation
workers ran on one Docker host. The test exercises the API directly without
Nginx. A separate Kafka reader verifies each output after the drain.

Latencies start at the batch's scheduled time, including client waiting.
Acknowledgement ends at the HTTP response confirming Kafka delivery.
Prediction ends at the PostgreSQL commit inserting the transaction and
prediction together. Explanation ends at the commit updating the prediction
with its five SHAP drivers. The database timestamps use the transaction row's
xmin and the updated prediction row's xmin on an isolated database with no
other writers to those rows. A later unrelated update would invalidate that
measurement. Percentiles cover every scheduled payment, including those
finishing after 300 seconds. Separate checks for audit, alert, Redis and
Kafka consistency are excluded from latency. Completion throughput divides
the payment count by time to the final explanation commit.

## Verification and limitations

On 512 held-out IEEE-CIS rows the optimized encoder matched the previous
feature vectors and scores exactly. Comparing the original rows, adjacent
float32 inputs and reversed rows produced 1,536 exact matches for the top
five drivers, including 1,024 hits. These checks cover implementation parity,
not real-world UPI detection quality.

A preliminary load run found 256 repeated scored records with unchanged
event IDs following a worker timeout. A Redis notification timeout could
roll back the outbox deletion after Kafka acknowledgement. Publication to
the dashboard now happens after that database commit. The dashboard can
miss a notification during an outage. Kafka remains at least once across
a crash between broker acknowledgement and database commit.

The results below exclude a run interrupted by a large host clock jump,
the duplicate-output run and a run that lost one HTTP response. The driver
checks wall-clock continuity, moves the cutoff query off the HTTP event
loop and counts up to two retries per batch on transport failure, preserving
references. The successful 500 TPS run preceded the transport retry update
and required no retries. The 1,000 TPS run used a fresh stack.


An earlier monitoring disconnect also interrupted a trial. The final
1,000 TPS run includes a PostgreSQL interruption during the drain. The
reader reconnected after database recovery. This is a recovery-inclusive
measurement on a resource-constrained host (16 logical CPUs, 7.58 GiB),
so it cannot establish uninterrupted steady-state capacity.

## Five-minute results

Elapsed latency in milliseconds from scheduled arrival

| Offered TPS | Endpoint | p50 | p95 | p99 |
|---:|---|---:|---:|---:|
| 500 | HTTP acknowledgement | 53.82 | 445.74 | 1,394.94 |
| 500 | Stored prediction | 7,548.34 | 17,426.13 | 19,254.91 |
| 500 | Stored explanation | 10,379.84 | 20,027.89 | 22,535.15 |
| 1,000 | HTTP acknowledgement | 417.35 | 4,130.58 | 7,431.03 |
| 1,000 | Stored prediction | 153,539.82 | 412,923.39 | 437,057.93 |
| 1,000 | Stored explanation | 154,022.68 | 413,345.70 | 437,596.27 |

| Offered TPS | Scheduled | Sent by 300 s | Acknowledged | Predicted | Explained | Final explanation (s) | Completion TPS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 150,000 | 150,000 | 149,650 | 142,859 | 141,849 | 317.401 | 472.6 |
| 1,000 | 300,000 | 299,400 | 298,200 | 147,814 | 147,606 | 756.931 | 396.3 |

All intermediate counts use the 300 second cutoff. The last acknowledgements
arrived at 301.195 and 301.832 seconds respectively. The final prediction
commits occurred at 317.330 and 756.892 seconds. Both windows completed
without client drops, HTTP errors or retries. Neither sustained the offered
rate through storage. At 1,000 TPS, 152,186 predictions were outstanding at
the cutoff, before database recovery, while only 208 stored predictions
still needed explanations. Profile partition lag, Redis time and database
write waits under concurrent load before scaling explanation workers.

After replaying 50 payments per window, both checks found zero duplicate
Kafka outputs, zero final consumer lag, correct Redis counters and one audit
per payment. All decisions and scores matched storage within the benchmark
tolerance. The 130,781 and 280,781 alerts reflect artificial traffic velocity.
Alert consistency and explanation checks passed in both runs.
