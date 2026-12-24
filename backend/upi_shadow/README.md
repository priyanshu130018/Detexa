# Detexa UPI shadow observer

The worker runs separately from the existing API and Kafka decision consumer. It has its own group and only writes shadow state and observations to a dedicated Redis. Leave it off for normal application operation. No decision, alert, email or payment action is published.

## Local dual-model dashboard

Open [the synthetic comparison](http://127.0.0.1:8771/shadow) or use **UPI shadow comparison** in the local Overview. This standalone process serves the compiled React dashboard and a read-only event stream. It runs the original D model and improved ensemble against the same features. No primary topics or transaction services are used.

January–May requests initialise Redis in batches. June streams via an isolated Kafka topic at up to ten payments per second, then the monitor advances to the last delayed outcome and displays Complete. The display refreshes twice per second. Pause freezes the display only. The report count reflects confirmations received so far. Performance metrics use the 45-day mature cohort and include training history. They are monitoring diagnostics, not held-out performance estimates.

To repeat after stopping the prior run, use these commands from the repository root with Ubuntu WSL Docker. Build the frontend first if needed. The two disposable brokers bind only to loopback.

```powershell
wsl -d Ubuntu -- docker run --rm -d --name detexa-upi-local-redis -p 127.0.0.1:16475:6379 redis:7-alpine redis-server --appendonly no --save '""'
wsl -d Ubuntu -- docker run --rm -d --name detexa-upi-local-kafka -p 127.0.0.1:19175:9092 -e KAFKA_NODE_ID=1 -e KAFKA_PROCESS_ROLES=broker,controller -e KAFKA_LISTENERS=PLAINTEXT://:9092,CONTROLLER://:9093 -e KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://127.0.0.1:19175 -e KAFKA_CONTROLLER_LISTENER_NAMES=CONTROLLER -e KAFKA_CONTROLLER_QUORUM_VOTERS=1@localhost:9093 -e KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR=1 -e KAFKA_LOG_RETENTION_HOURS=8 apache/kafka:3.9.1
Start-Process -FilePath wsl.exe -ArgumentList '-d','Ubuntu','--','docker','wait','detexa-upi-local-kafka' -WindowStyle Hidden
Set-Location backend
$env:UPI_SHADOW_ENABLED = '1'
./.venv/Scripts/python.exe -m upi_shadow.local
```

Stop the foreground replay with Ctrl+C. For a hidden launch, identify the process by its exact module before stopping it. Stop only these disposable brokers with `wsl -d Ubuntu -- docker stop detexa-upi-local-kafka detexa-upi-local-redis`. Stopping the brokers discards the replay state.

## Run from backend

Use Python 3.11 and the pinned backend dependencies. Supply the trusted, locally generated combined_reports bundle at the path defined in engine.py. Its SHA-256 and ordered feature schema are pinned. Use a dedicated standalone Redis with persistence and no eviction, a separate scope per institution and exactly one ordered partition. Use a mirror if the primary topic has multiple partitions. The current consumer targets a trusted local plaintext Kafka network.

```powershell
$env:UPI_SHADOW_ENABLED = "1"
$env:UPI_SHADOW_REDIS_URL = "redis://127.0.0.1:16385/0"
$env:UPI_SHADOW_BROKERS = "127.0.0.1:29092"
$env:UPI_SHADOW_SCOPE = "pilot1"
./.venv/Scripts/python.exe -m upi_shadow.worker
```

The default input is `detexa.transactions.raw`. Override with `UPI_SHADOW_TOPIC`. Stop this process to stop shadow scoring. Start a new scope with history replay if rebuilding state. Scores appear in `detexa:shadow:v1:pilot1:scores` and skip counts in `detexa:shadow:v1:pilot1:skips`. The score stream is capped at approximately 100,000. Lifetime aggregates and transaction references persist, so plan capacity and retire expired pilot scopes. Redis failures stop this worker independently.

## Source contract

Use Detexa's TransactionIngestionEvent with verified payload values. The existing payload schema supports the extra upi_context object. Use stable pseudonymous identifiers and one immutable transaction_ref per payment. Example payload:

```json
{
  "transaction_ref": "tx1001", "customer_id": "payer17", "device_fingerprint": "device07",
  "amount": 249.50, "currency": "INR", "transaction_type": "UPI", "transaction_direction": "Debit",
  "upi_context": {
    "event_time": "2025-06-02T10:30:01+05:30", "opened_date": "2024-02-12",
    "recipient_id": "shop31", "category": "grocery", "payment_type": "P2M", "initiation": "qr"
  }
}
```

P2P uses category person. P2M accepts bills, food, grocery, retail, services or transport. Initiation is direct, intent or qr. Missing or unsupported payloads, out-of-order events and a second payment by the same payer in one second are skipped. Use verified producer fields rather than display-enriched identifiers. Start at the beginning of the desired history. Feature time is strictly earlier than the current whole second.

Connect a trusted outcomes source using `enqueue_feedback(state, kind, transaction_ref, available_at)` in worker.py with failed results or confirmed fraud and an ISO timestamp. The kind is `failed` or `confirmed`. Enqueue before processing subsequent payments with later timestamps. Unknown or late outcomes require replay. The app does not infer confirmation from a primary block. Without a complete feed, report and failure counts will be incomplete. No external bank feed is configured.

## Verification

Use isolated disposable loopback services. From backend run `python -m upi_shadow.parity --redis redis://127.0.0.1:16385` for all 600,000 rows. It uses the pinned rolling.pkl training cache. [Per-field errors](parity.json) include zero member and ensemble probability deltas. Use `python -m upi_shadow.benchmark` with Redis on 16385 and single-partition Kafka on 19095. It creates a unique test topic and scope. Discard those isolated services after testing.

[Latency results](latency.json) cover event serialization, Kafka, Redis feature state, calibrated inference and Redis score write. The test waits for 50 startup events to finish before measuring 500 more. Startup peaked at 2.14 seconds. With concurrent bulk replay an earlier unoptimised run reached 1.92 seconds at p95. Kafka offsets now commit in batches. Warm timings exclude HTTP, external enrichment, database work and bank authorisation. The decision regression compares the existing decision engine with fixed primary scores before and after, and verifies payload immutability. It does not replay the complete bank stack.
