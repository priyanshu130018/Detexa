# Detexa API reference

The API runs at `http://127.0.0.1:8000` by default. Open [Swagger UI](http://127.0.0.1:8000/docs) to try a request or download the [OpenAPI specification](http://127.0.0.1:8000/api/v1/openapi.json) for the running server.

## Try a payment in Postman

1. Import the [collection](../postman/Detexa.postman_collection.json) and [local environment](../postman/Detexa.postman_environment.json). Select **Detexa | Local API** and check `base_url`.
2. Send `GET /health` and `GET /health/ready`. Open a request's saved example to see its response without contacting a server.
3. For a disposable test database, set `email`, `password` and `allow_writes=true` locally. Register once or log in with an existing account. Both requests save the bearer token and user ID. The profile request refreshes the administrator flag.
4. Send `POST /api/v1/predict/transaction`. Check the fraud score, risk level and decision. The request checks that the score is between 0 and 1.
5. Run the list requests to populate transaction, alert, decision and behavior IDs. Set an ID manually to inspect a particular record. Use `defer_shap=true` on the real-time scoring request to capture an explanation ID when the server queues a job.

The collection skips protected requests without a token and administrator requests without an administrator session. It skips all writes by default. Running all folders with writes enabled can create accounts, submit payments, change alerts and override decisions. Use a fresh test account for registration. Clear the local password and token before sharing an environment.

## Responses and live events

Each example uses synthetic records from an isolated test database. Login tokens are redacted. The examples include an administrator, a flagged payment, its alert, a fraud decision, a behavior log and a pending explanation. Redis and Kafka were disabled during capture. Scores, timings and IDs vary by run.

The collection skips the open event stream by default. Set `skip_stream=false`, send `GET /api/v1/events/stream` individually and stop after the connected message. Restore `skip_stream=true` before a collection run. For a WebSocket client use `ws://127.0.0.1:8000/api/v1/ws/events`.

## HTTP endpoints

All paths below include their full prefix. The status column shows the sample HTTP response. For validation failures, check the submitted fields against Swagger. If a request returns 401, log in again. For a missing record, refresh the relevant list and check the selected ID.

### Health & discovery

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | Public | 200 | Health |
| `GET` | `/health/ready` | Public | 200 | Readiness |
| `GET` | `/` | Public | 200 | Root |

### Auth

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/auth/register` | Public | 201 | Register a new user account |
| `POST` | `/api/v1/auth/login` | Public | 200 | User Login |
| `GET` | `/api/v1/auth/me` | Signed in | 200 | Current User Profile |
| `GET` | `/api/v1/auth/users` | Admin | 200 | List Users (Admin Only) |
| `PATCH` | `/api/v1/auth/users/{user_id}/status` | Admin | 200 | Update User Status (Admin Only) |

### Transactions

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/transactions` | Signed in | 200 | List & Filter Transactions |
| `GET` | `/api/v1/transactions/{transaction_id}` | Signed in | 200 | Get Transaction by ID |
| `GET` | `/api/v1/transactions/ref/{transaction_ref}` | Signed in | 200 | Get Transaction by Reference Code |

### Streaming

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/streaming/transactions` | Signed in | 202 | Ingest Transaction to Kafka Stream (Async) |
| `POST` | `/api/v1/streaming/transactions/batch` | Signed in | 202 | Ingest Batch |
| `POST` | `/api/v1/streaming/transactions/process-sync` | Signed in | 200 | Process Transaction via Real-Time Pipeline (Sync Roundtrip) |
| `GET` | `/api/v1/streaming/metrics` | Signed in | 200 | Get Streaming Pipeline Diagnostics |

### Events

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/events/stream` | Public | 200 | Server-Sent Events (SSE) Stream |

### Realtime

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/realtime/simulate` | Public | 200 | Simulate Real-Time Push Event |

### Features

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/features/{user_key}` | Signed in | 200 | Get real-time hot features for user/card |
| `DELETE` | `/api/v1/features/{user_key}` | Signed in | 200 | Purge user feature store keys |
| `GET` | `/api/v1/features/{user_key}/summary` | Signed in | 200 | Get live feature store summary |
| `POST` | `/api/v1/features/{user_key}/failure` | Signed in | 201 | Record auth or card decline failure |
| `GET` | `/api/v1/features/schema/metadata` | Public | 200 | Get canonical feature schema specification |
| `GET` | `/api/v1/features/vector/{user_key}` | Signed in | 200 | Get unified full feature vector |
| `GET` | `/api/v1/features/health/status` | Public | 200 | Redis Feature Store health check |

### Graph

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/graph/features/{user_id}` | Signed in | 200 | Get graph-derived risk features |
| `GET` | `/api/v1/graph/fraud-rings` | Signed in | 200 | Detect shared entity fraud rings |
| `GET` | `/api/v1/graph/subgraph/{entity_type}/{entity_id}` | Signed in | 200 | Get multi-hop subgraph for visualization |
| `GET` | `/api/v1/graph/health` | Public | 200 | Entity Link Graph (Redis + PostgreSQL) health status |

### Predict

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `POST` | `/api/v1/predict/transaction` | Signed in | 200 | Predict Indian Banking Transaction Fraud (Single) |
| `POST` | `/api/v1/predict/transaction/batch` | Signed in | 200 | Predict Indian Banking Transaction Fraud (Batch) |
| `POST` | `/api/v1/predict/behavior` | Signed in | 200 | Predict Behavioral Anomaly |
| `POST` | `/api/v1/predict/realtime` | Signed in | 200 | Real-time fraud inference |
| `GET` | `/api/v1/predict/realtime/shap/{explanation_id}` | Signed in | 200 | Retrieve your deferred SHAP result |
| `POST` | `/api/v1/predict/realtime/batch` | Signed in | 200 | Score up to 64 payments with deferred explanations |

### Alerts

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/alerts` | Signed in | 200 | List & Filter Alerts |
| `GET` | `/api/v1/alerts/stats` | Signed in | 200 | Alerts & Dashboard Statistics |
| `GET` | `/api/v1/alerts/{alert_id}` | Signed in | 200 | Get Alert by ID |
| `PATCH` | `/api/v1/alerts/{alert_id}/status` | Signed in | 200 | Update Alert Status (PATCH) |
| `PUT` | `/api/v1/alerts/{alert_id}/status` | Signed in | 200 | Update Alert Status (PUT) |
| `PATCH` | `/api/v1/alerts/{alert_id}/assign` | Signed in | 200 | Assign Alert to Analyst |
| `POST` | `/api/v1/alerts/{alert_id}/resolve` | Signed in | 200 | Resolve Alert |
| `POST` | `/api/v1/alerts/{alert_id}/feedback` | Admin | 200 | Submit Analyst Feedback on Alert |

### Decisions

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/decisions` | Signed in | 200 | List AI Decisions |
| `GET` | `/api/v1/decisions/stats` | Signed in | 200 | Decision Statistics Summary |
| `GET` | `/api/v1/decisions/{decision_id}` | Signed in | 200 | Get Decision by ID |
| `POST` | `/api/v1/decisions/{decision_id}/override` | Signed in | 200 | Override AI Decision (Analyst/Admin Only) |
| `POST` | `/api/v1/decisions/evaluate/context` | Signed in | 200 | Evaluate Fraud Decision Rules against Context |
| `GET` | `/api/v1/decisions/rules/policy` | Signed in | 200 | Get Configured Decision Rules & Active Thresholds |

### Dashboard

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/dashboard/stats` | Signed in | 200 | Dashboard Summary KPIs |
| `GET` | `/api/v1/dashboard/trends` | Signed in | 200 | Transaction & Fraud Volume Time-Series Trends |
| `GET` | `/api/v1/dashboard/risk-distribution` | Signed in | 200 | Risk Tier Distribution |
| `GET` | `/api/v1/dashboard/categories` | Signed in | 200 | Risk Breakdown by Industry Category |
| `GET` | `/api/v1/dashboard/geo` | Signed in | 200 | Geographic Risk & Transaction Distribution |

### Behavior

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/behavior/logs` | Signed in | 200 | List Behavioral Session Logs |
| `GET` | `/api/v1/behavior/logs/{log_id}` | Signed in | 200 | Get Behavior Log by ID |
| `GET` | `/api/v1/behavior/stats` | Signed in | 200 | Behavioral Analytics Summary Stats |

### System

| Method | Path | Access | Status | Purpose |
| --- | --- | --- | --- | --- |
| `GET` | `/api/v1/system/health` | Public | 200 | Liveness Probe |
| `GET` | `/api/v1/system/readiness` | Public | 200 | Readiness Probe |
| `GET` | `/api/v1/system/models` | Signed in | 200 | List Active ML Models |
| `GET` | `/api/v1/system/evaluation` | Signed in | 200 | Get Offline Model Evaluation Results |
| `GET` | `/api/v1/system/drift` | Admin | 200 | Get Feature & Score Drift (PSI) |
| `GET` | `/api/v1/system/shap-queue` | Admin | 200 | Inspect retained SHAP jobs and due work |
