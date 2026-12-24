# 🛡️ Detexa – Real-Time Banking Fraud Detection Platform

### Where to start

- **Existing decisions** run in [backend/app](backend/app). Keep the IEEE-CIS inputs under `backend/data/raw` and the existing saved models for the current tests and application.
- **India UPI V2 research** includes the [dataset generator and audit](research/upi/india_v2/README.md) and [28-model comparison](research/upi/india_v2/comparison.md). Install the offline dependencies with `python -m pip install -r research/upi/india_v2/requirements.txt` in a separate Python 3.11 environment. The shadow service still uses V1.
- **UPI shadow scoring** lives in [backend/upi_shadow](backend/upi_shadow/README.md). It is off by default and runs in its own process.
- **Local synthetic dataset** (excluded from Git) lives in `backend/data/synthetic/india_upi_v1`. Its `comparison/first_payment/combined_reports.joblib` is the shadow ensemble. [India V1 research](research/upi/india/README.md) contains generation and training code.
- **Historical experiments** live under `research/archive` and `research/upi`. Older downloadable data and redundant candidate outputs have been removed. To reproduce the old public benchmark, run `research/upi/download.py`, `audit.py` and `compare.py` in order. To rebuild the separate replication dataset, run `research/upi/india/replication.py`. To regenerate all V1 candidates start with `research/upi/india/train.py` and follow the [comparison instructions](research/upi/india/combined_comparison.md). Regenerate in a separate checkout to preserve the pinned model.

Detexa is an enterprise-grade, real-time fraud detection and risk scoring platform. It combines Kafka event streaming, a **Kafka + Redis stream worker**, Redis Sets + PostgreSQL entity link analysis, explainable XGBoost + TreeSHAP fraud scoring, Isolation Forest behavioral anomaly detection, and a live React + TypeScript triage dashboard with `₹` INR localization.

---

## 🏛️ System Architecture

```
                                  DETEXA PLATFORM ARCHITECTURE

  ┌──────────────────┐       ┌─────────────────┐       ┌──────────────────────────┐
  │   React + Vite   │ <───> │ FastAPI Backend │ ────> │   Apache Kafka Broker    │
  │ Frontend (Nginx) │  WS/  │  REST & WS Hub  │       │ (detexa.transactions.raw)│
  └──────────────────┘  SSE  └────────▲────────┘       └────────────┬─────────────┘
           ▲                          │ Redis Pub/Sub               │
           │ (REST / Auth)            │ (detexa:realtime:events)    ▼
           │                 ┌────────┴────────┐       ┌──────────────────────────┐
           ├───────────────> │  Redis Feature  │ <───> │ Kafka + Redis Stream     │
           │                 │  Store & Sets   │       │ Worker (stream_worker)   │
           │                 └────────▲────────┘       └────────────┬─────────────┘
           │                          │                             │
           ▼                          ▼                             ▼
  ┌──────────────────┐       ┌─────────────────┐       ┌──────────────────────────┐
  │   PostgreSQL     │ <───> │ Entity Link     │ <───> │ ML Inference & Decision  │
  │  (Neon / Local)  │       │ Graph (Redis+PG)│       │ (XGBoost+TreeSHAP+IF)    │
  └──────────────────┘       └─────────────────┘       └──────────────────────────┘
```

### End-to-End Data Flow

$$\text{Transaction Event} \longrightarrow \text{FastAPI Ingestion} \longrightarrow \text{Kafka Raw Topic} \longrightarrow \text{Kafka + Redis Stream Worker} \longrightarrow \text{Redis Sliding Windows \& Entity Sets} \longrightarrow \text{ML Inference (XGBoost + TreeSHAP)} \longrightarrow \text{Decision Engine} \longrightarrow \text{PostgreSQL + Redis Pub/Sub} \longrightarrow \text{RealtimeBroadcaster (/ws/events)} \longrightarrow \text{React Dashboard}$$

---

## 🚦 Decision Engine Outcomes

Every transaction evaluated by Detexa is routed to one of four authoritative decision states:

| Outcome | Risk Level | Description | Action Taken |
| :--- | :--- | :--- | :--- |
| **`ALLOW`** | **Low** | Legitimate transaction passing all behavioral, velocity, and ML checks. | Approved immediately. |
| **`CHALLENGE`** | **Medium** | Elevated anomaly or velocity score; suspicious IP or unseen device. | Step-up authentication (OTP / 2FA / biometric). |
| **`REVIEW`** | **High** | High fraud probability, network risk indicators, or pattern anomalies. | Queued into Fraud Analyst triage console. |
| **`BLOCK`** | **Critical** | Velocity burst ($\ge 5\text{ tx/min}$), TOR/VPN high-risk node, shared-entity fraud ring, or critical ML score ($\ge 0.85$). | Automated instant decline & alert generation. |

---

## 📂 Project Structure

```
Detexa/
├── backend/
│   ├── alembic/                      # Database migrations & versions
│   │   ├── versions/
│   │   │   └── 0001_initial_neon_schema.py
│   │   └── env.py
│   ├── app/
│   │   ├── api/                      # REST & WebSocket/SSE API endpoints
│   │   │   └── v1/endpoints/         # auth, predict, streaming, realtime, alerts, transactions, graph, features, system
│   │   ├── core/                     # Config, security (JWT/bcrypt), logging, Redis client, RealtimeBroadcaster
│   │   ├── db/                       # SQLAlchemy ORM models & session management
│   │   ├── decision/                 # Multi-rule Decision Engine & risk policy evaluators
│   │   ├── feature_store/            # Redis sorted-set sliding-window feature store
│   │   ├── features/                 # Shared IEEE-CIS + streaming features & synthetic Indian ingest enrichment
│   │   ├── graph/                    # Redis Sets + PostgreSQL Entity Link Graph repository & service
│   │   ├── ml/                       # XGBoost classifier (TreeSHAP) & Isolation Forest behavior model
│   │   │   ├── inference/            # Low-latency inference service & validation
│   │   │   ├── models/               # Model wrappers
│   │   │   ├── pipelines/            # IEEE-CIS preprocessing & time-split training pipeline
│   │   │   └── saved/                # Trained artifacts (.pkl, evaluation_results.json, feature_metadata.json)
│   │   ├── models/                   # Pydantic v2 API request/response schemas
│   │   ├── repositories/             # SQLAlchemy repository layer
│   │   ├── services/                 # Orchestration (fraud, behavior, alert, auth, graph, transaction)
│   │   └── streaming/                # Kafka producer, Kafka consumer, stream_worker_processor, event schemas
│   ├── data/                         # Datasets & evaluation inputs (ignored by Git)
│   ├── stream_worker/                # Kafka + Redis Stream Worker (sliding windows, ML scoring, Postgres & Kafka sinks)
│   │   ├── config.py
│   │   ├── job.py
│   │   └── run_job.py
│   ├── scripts/                      # Seeding, diagnostics & offline IEEE-CIS training scripts
│   ├── tests/                        # Backend test suite (unit, api, integration, e2e)
│   ├── Dockerfile                    # Multi-stage FastAPI backend container
│   ├── Dockerfile.worker             # Multi-stage Kafka + Redis stream worker container (`python -m stream_worker.run_job`)
│   ├── entrypoint.sh                 # Container startup with optional Alembic migration
│   ├── requirements.txt              # Core production runtime dependencies
│   ├── requirements-worker.txt       # Lightweight Kafka + Redis stream worker dependencies
│   └── requirements-dev.txt          # Development and pytest dependencies
├── frontend/
│   ├── src/
│   │   ├── components/               # Navbar, SHAPChart, ScoreGauge, badges, modals
│   │   ├── pages/                    # Overview, Transactions, Alerts, Predict, Behavior, Graph, ModelStatistics
│   │   └── services/                 # Typed Axios API clients & WebSocket/SSE services
│   ├── nginx.conf                    # Production Nginx SPA & reverse proxy config
│   ├── Dockerfile                    # Multi-stage Nginx production container
│   ├── package.json                  # React + Vite dependencies
│   ├── tailwind.config.js            # Tailwind CSS configuration
│   └── vite.config.ts                # Vite build configuration
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions CI/CD pipeline
├── docs/
│   ├── DOCKER_AND_CI.md              # Docker & CI documentation
│   └── NEO4J_AUDIT.md                # Architectural record of Neo4j -> Redis Sets + Postgres migration
├── docker-compose.yml                # Docker Compose stack
├── .env.example                      # Environment configuration template
├── .gitignore                        # Git exclusion rules
└── README.md                         # Platform documentation
```

---

## ⚙️ Core Implemented Features

- **Real-Time Inference:** In-process XGBoost Booster evaluation backed by unified causal feature calculation (`app/features/shared_features.py`) and persisted schema order validation.
- **Distributed Event Ingestion & Streaming:** Asynchronous publication to Kafka topic `detexa.transactions.raw` (`/api/v1/streaming/transactions`), consumed by the **Kafka + Redis Stream Worker** (`stream_worker.run_job`) and routed over Redis Pub/Sub (`detexa:realtime:events`) into `RealtimeBroadcaster` for live WebSocket (`/api/v1/ws/events`) and SSE (`/api/v1/events/stream`) delivery.
- **Entity Link Graph with Redis Sets & PostgreSQL:** Computes shared device and IP risk metrics, fraud ring clusters, and entity subgraphs directly via Redis O(1) Sets (`SADD`/`SCARD`) and indexed PostgreSQL relational joins (`devices`, `ip_addresses`, `transactions`, `merchants`, `users`).
- **Sub-Millisecond Redis Feature Store:** Sliding-window sorted sets (`1m`, `5m`, `15m`, `1h`, `24h`) and counters tracking velocity, rolling sums, and auth failures.
- **Explainable Machine Learning (IEEE-CIS + Synthetic Indian Enrichment):**
  - **Transaction Fraud Classifier:** Supervised XGBoost model trained chronologically on Kaggle IEEE-CIS (`train_transaction.csv` + `train_identity.csv`) with native XGBoost TreeSHAP attribution; metrics loaded dynamically from `backend/app/ml/saved/evaluation_results.json`.
  - **Synthetic Indian Display & Ingest Enrichment:** Raw USD IEEE-CIS `TransactionAmt` is converted to Indian Rupees (`₹`) at ingest using a single named exchange rate constant (`USD_TO_INR_RATE = 83.5` in `app/features/shared_features.py`). Indian banking display fields (`payment_mode` such as `UPI`/`IMPS`, `city`, and `vpa` handles) are **synthetic display enrichments** attached deterministically at ingest time for UI localization and are not raw features from Kaggle IEEE-CIS.
  - **Behavioral Anomaly Detector:** Unsupervised Isolation Forest (fitted on legitimate rows and min-max calibrated) analyzing login hours, typing speed, mouse velocity, failed logins, and VPN/TOR indicators.
- **Live React + TypeScript Dashboard:** Nginx-served SPA displaying IEEE-CIS prediction inputs in `₹`, live SHAP bars across Overview/Transactions/Alerts, Redis+PostgreSQL entity link subgraphs, real evaluation metrics, and live WebSocket streaming.

---

## 🔧 Environment Configuration

Copy the example environment configuration to create your local `.env`:

```bash
cp .env.example .env
cp .env.example backend/.env
```

### Key Environment Variables

| Variable | Default / Example Value | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `production` | Application environment (`development` / `production`). |
| `DATABASE_URL` | `postgresql://detexa_user:detexa_pass@postgres-local:5432/detexa_db` | PostgreSQL / Neon connection string. |
| `REDIS_URL` | `redis://redis:6379/0` | Redis feature store, entity sets & pub/sub URL. |
| `KAFKA_BOOTSTRAP_SERVERS` | `kafka:9092` | Apache Kafka broker address. |
| `KAFKA_CONSUMER_GROUP` | `detexa-stream-worker-group` | Consumer group ID for the Kafka + Redis stream worker. |
| `SECRET_KEY` | `replace_with_a_secure_random_secret_key_...` | Secret key used for JWT tokens. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `120` | JWT token expiration duration. |
| `FRAUD_THRESHOLD` | `0.50` | Fraud probability threshold for elevated risk flagging. |
| `HIGH_RISK_THRESHOLD` | `0.75` | High-risk probability threshold. |

---

## 🚀 Quick Start with Docker

Compose starts PostgreSQL by default. Leave DATABASE_URL unset for local use and set a private SECRET_KEY.

```bash
docker compose up --build -d --wait
```

### Running Services (`docker-compose.yml`)

| Service | Compose service | URL / Port | Purpose |
| :--- | :--- | :--- | :--- |
| **Frontend Dashboard** | `frontend` | [http://localhost:5173](http://localhost:5173) | Production Nginx React SPA |
| **FastAPI Backend** | `backend` | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive Swagger OpenAPI & WebSocket Hub |
| **Kafka + Redis Stream Worker** | `streaming-worker` | Internal | `stream_worker.run_job` Kafka consumer, Redis windows & Postgres/Kafka sinks |
| **SHAP worker** | `shap-worker` | Internal | Processes queued explanations |
| **Apache Kafka** | `kafka` | `kafka:9092` / `localhost:29092` | Distributed event broker (KRaft mode) |
| **Redis** | `redis` | `localhost:6379` | Feature store, sliding windows, entity sets & pub/sub |
| **DB Migration** | `db-migrate` | One-shot | Automated Alembic migration runner (`alembic upgrade head`) |
| **Local PostgreSQL** | `postgres-local` | `localhost:5432` | Local PostgreSQL |

Check status of all running containers:
```bash
docker compose ps
```

---

## 🤖 Continuous Integration & Testing

The repository includes a GitHub Actions CI/CD pipeline (`.github/workflows/ci.yml`):
- **Backend Checks:** Python 3.11 dependency and import checks, unit and API tests, selected integration tests and the existing smoke check.
- **Frontend Checks:** Node.js 20 `npm ci`, and the production build via `npm run build`.
- **Docker validation** builds the services and verifies migrations, health checks, delivery and crash recovery.

Run unit and API tests locally:
```bash
cd backend
python -m pip install -r requirements-dev.txt
python -m pytest tests/unit tests/api -q
```

---

## 🔌 API Reference Overview

All versioned endpoints below are mounted under `/api/v1` unless noted otherwise:

| Method | Endpoint | Description | Auth Required |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/auth/login` | Authenticate user and receive JWT Bearer token | No |
| `POST` | `/api/v1/auth/register` | Register new user account | No |
| `GET` | `/api/v1/auth/me` | Fetch authenticated user profile | Yes |
| `POST` | `/api/v1/predict/transaction` | Single transaction fraud classification with TreeSHAP explainability | Yes |
| `POST` | `/api/v1/predict/transaction/batch` | Batch CSV/JSON transaction scoring | Yes |
| `POST` | `/api/v1/predict/behavior` | Behavioral session anomaly scoring (Isolation Forest) | Yes |
| `POST` | `/api/v1/predict/realtime` | Low-latency real-time fraud scoring without DB write | Yes |
| `POST` | `/api/v1/streaming/transactions` | Asynchronous transaction ingestion into Kafka topic `detexa.transactions.raw` | Yes |
| `POST` | `/api/v1/streaming/transactions/process-sync` | Synchronous end-to-end execution through stream processor & PostgreSQL sink | Yes |
| `GET` | `/api/v1/streaming/metrics` | Kafka configuration & in-memory queue diagnostics | Yes |
| `GET` | `/api/v1/transactions` | Paginated transactions with eager-loaded predictions & SHAP values | Yes |
| `GET` | `/api/v1/transactions/{transaction_id}` | Detailed 360° transaction inspector with SHAP & linked entities | Yes |
| `GET` | `/api/v1/alerts` | List and filter fraud alerts | Yes |
| `PUT` | `/api/v1/alerts/{alert_id}/status` | Update alert triage status (`open`, `reviewed`, `resolved`, `false_positive`) | Yes |
| `GET` | `/api/v1/alerts/stats` | Retrieve aggregate fraud alert statistics | Yes |
| `GET` | `/api/v1/graph/features/{user_id}` | Entity link risk features (Redis Sets + PostgreSQL) | Yes |
| `GET` | `/api/v1/graph/fraud-rings` | Shared device/IP fraud ring clusters | Yes |
| `GET` | `/api/v1/graph/subgraph/{entity_type}/{entity_id}` | Persisted PostgreSQL multi-hop entity subgraph | Yes |
| `GET` | `/api/v1/features/schema/metadata` | Canonical runtime feature schema metadata | No |
| `GET` | `/api/v1/system/models` | Active registered models backed by `evaluation_results.json` | Yes |
| `GET` | `/api/v1/system/evaluation` | Full held-out test metrics, split ranges & blend comparison | Yes |
| `WS` | `/api/v1/ws/events` | WebSocket stream delivering real-time transactions, alerts, and decisions | Optional JWT |
| `GET` | `/api/v1/events/stream` | Server-Sent Events (SSE) stream for real-time events | No |
| `GET` | `/health` | Root liveness probe (`GET /health/ready` for readiness) | No |

---

## 📄 License

MIT License. Designed and engineered for high-throughput, low-latency financial fraud detection.

## Research files

The reports under docs/independent_data and docs/paysim are historical.
Raw data, trained research bundles, calibration files and model weights for
offline experiments stay local. Some reports refer to these local paths.
Archived PaySim scripts retain their original import paths. Run independent
data checks from the repository root with backend on PYTHONPATH, the
development dependencies and matplotlib. Full checks require the local
IEEE-CIS files and fitted artifacts. See [streaming](docs/stream-pipeline.md)
for the deployed worker and [measurements](docs/stream-performance.md) for
the limits of the synthetic load tests.
