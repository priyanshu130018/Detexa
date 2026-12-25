# Kafka-to-PostgreSQL worker

## Deployment

Apply Alembic migration `0005_stream_delivery` before starting the new workers.
The supplied Compose configuration uses Neon PostgreSQL, Redis, kafka-python,
native XGBoost and asynchronous SHAP. With these settings each worker polls up
to 128 records and processes each partition in order. The single-record path
remains available for SQLite, offline development and inline explanations.

New topics on the local Compose broker default to four partitions. Existing
topics keep their partition counts. Check partition assignments before
scaling. Keep all records for a given account on the same partition. Changing
the partition count can change key routing and requires a planned cutover.

## Processing and replay

1. Decode and validate each record. Malformed records require a confirmed
   dead-letter message before the partition can advance.
2. Take ordered PostgreSQL advisory locks on transaction references. Ignore
   completed references and reuse any pending publication on replay.
3. Pipeline Redis reads and writes for independent keys. For repeated keys
   within a batch, apply the earlier payment before reading the next one.
   Cache the window result with the Redis writes for retry after a crash.
4. Score the ordered rows with native XGBoost and apply the existing decision
   operator. Resolve related database entities in groups. Persist transactions,
   predictions, alerts, audits, SHAP jobs and pending outbound messages in one
   transaction. The PostgreSQL alert enum uses the lowercase labels in the
   original migration.
5. Claim pending messages using a transactional delete. Commit the deletion
   after Kafka acknowledgements. Send best-effort Redis dashboard notifications
   after that commit so a Redis timeout cannot cause durable records to be
   republished. Finally commit the next offset for that partition only.

Use a unique, stable transaction reference across retries. Reusing an existing
reference for another payment suppresses that payment. PostgreSQL enforces
uniqueness. A crash after Redis writes but before database commit depends on
Redis retaining the cached window result for up to 24 hours. Monitor eviction
and persistence. Outbound Kafka delivery is at least once. If the worker dies
after the broker accepts a message but before deletion commits, downstream
consumers may receive the same event ID again. Deduplicate by event ID. Redis
Pub/Sub notifications are transient.

Monitor lag with the Kafka consumer group tool, track the row count in
`stream_deliveries` and check `GET /api/v1/system/shap-queue`. Persistent
pending rows require checking the broker, database and Redis, then replaying
the uncommitted input. Do not advance the offsets manually during recovery.

## Reproduce on an isolated CI runner

The scripts insert synthetic data and require the isolated GitHub Actions database
(`ci-db`). Use the [CI workflow](../../.github/workflows/ci.yml) for the test network.
Run from the repository root using a POSIX shell.

```sh
export COMPOSE_PROJECT_NAME=detexa-pipeline-benchmark
docker compose up -d --build --wait --scale streaming-worker=2 --scale shap-worker=5 backend streaming-worker shap-worker
docker compose exec -T backend python - < scripts/check_stream_recovery.py
docker compose exec -T backend python - < scripts/benchmark_stream_pipeline.py
```

The crash test uses a separate topic and two input offsets for one payment.
It exits the consumer process after Redis updates and again after database
commit, before sending outbound records. The third process recovers pending
work. Check the Redis counter, database rows, pending messages and committed
offset at every stage.

The load driver uses authenticated HTTP batches of 50 synthetic INR payments
across 4,096 recurring users and 32 merchants per run. Up to 24 requests can
be in flight. Scheduled batches wait for a slot. Each 60-second window is
followed by a full drain and replay of the first 50 payments. A separate
consumer verifies scored Kafka messages by reference, decision and score.
The driver checks Redis counters, prediction and audit counts, alert matching,
five-driver explanations, pending deliveries and final consumer lag.

## Local results

For the longer test with scheduled-arrival percentiles, see the
[five-minute profiling report](../reports/stream-performance.md).

One Docker host with 16 logical CPUs and about 8 GB assigned to Docker ran
two stream workers, five SHAP workers, four Kafka partitions and one local
PostgreSQL instance. The API container hosted the driver. Timings in seconds
are approximate observations from the start of each window. The driver polls
for database completion at one-second intervals. Separate consistency checks
and replay verification run after the timed drain.

| Metric | 500 TPS offered | 1,000 TPS offered |
|---|---:|---:|
| Sent by 60 s | 30,000 | 60,000 |
| Acknowledged by 60 s | 30,000 | 59,600 |
| Last HTTP acknowledgement (s) | 59.94 | 60.26 |
| Predictions at 60 s | 24,703 | 15,582 |
| Explained at 60 s | 14,689 | 10,910 |
| All predictions persisted (s) | 73.57 | 186.91 |
| All predictions explained and no pending deliveries (s) | 107.87 | 247.79 |
| End-to-end completions/s including drain | 278.1 | 242.1 |
| Unique scored outputs and audits | 30,000 | 60,000 |
| Matching alerts | 10,781 | 40,781 |
| Duplicate scored outputs after replay | 0 | 0 |
| Final input lag | 0 | 0 |

There were zero client drops, HTTP errors, missing predictions or mismatched
alert explanations. Both runs accumulated work faster than the system could
finish it. The high alert counts reflect the synthetic recurring-user workload.
They are not estimates of real-world fraud prevalence or model accuracy.

An earlier 500 TPS run stalled when PostgreSQL rejected the ORM's uppercase
alert status. After correcting the mapping and restarting both stream workers
against the existing offsets, all 30,000 unique outputs were recovered. The
table above uses new uninterrupted runs after the fix.
