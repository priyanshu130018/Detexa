# Detexa Development

Use Python 3.11 for the backend and Node.js 20 with npm for the website.
Run the commands below from the project root unless a step changes folders.
For a complete Docker setup, follow [Deployment](DEPLOYMENT.md).

## 1. Choose your environment

| File | Used by |
| --- | --- |
| `.env` | Docker Compose when you start the stack from the project root |
| `backend/.env` | The API when you start it from the backend folder |
| `frontend/.env` | The local website if you want to override the default API address |

For a first setup, copy each missing file from its own folder's `.env.example`.
Use a private `SECRET_KEY` for the backend. Check the database address before running migrations.
Set `DATABASE_URL` to the pooled Neon address and `DATABASE_URL_UNPOOLED` to
the direct address for the same branch, role and database. Keep `sslmode=require`
in both URLs. Use the same pair in the project and backend environment files.

## 2. Start Redis and Kafka

Run from the project root. Docker starts Redis and Kafka. Neon hosts PostgreSQL.

```sh
docker compose up -d --wait redis kafka
```

Set `REDIS_ENABLED=true` and `KAFKA_ENABLED=true` in `backend/.env`.
Use the host ports configured in the root `.env`. Redis defaults to 6379 and
Kafka defaults to 29092. For this machine, check `DETEXA_REDIS_PORT` and
`DETEXA_KAFKA_HOST_PORT` before starting Python directly.

## 3. Run the backend

```sh
cd backend
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on Linux or macOS. Then run:

```sh
python -m pip install -r requirements.txt
alembic upgrade head
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Check [readiness](http://127.0.0.1:8000/health/ready) and open the
[interactive API](http://127.0.0.1:8000/docs). Application logs go to
`logs/detexa.log` in the project root.

## 4. Run the website

In a second terminal, start from the project root.

```sh
cd frontend
npm ci
npm run dev
```

Open the URL printed by Vite, usually [localhost:5173](http://localhost:5173).
Use `npm run build` in the same folder to check TypeScript and build the website.

## 5. Run checks

With the backend environment active, run these commands from `backend/`.

```sh
python -m pytest tests/unit tests/api -q
python -m pytest tests/api -q --junitxml=../logs/api-results.xml
```

The second command saves an API report. See the [validation report](reports/VALIDATION_REPORT.md)
and [historical development checks](reports/development-validation.md) for earlier runs.

## 6. Database Migrations (Alembic)

All schema changes are version-controlled via Alembic in `backend/alembic/`.

### 6.1 Apply Latest Migrations
```bash
cd backend
alembic upgrade head
```

### 6.2 Create a New Migration
When modifying SQLAlchemy models in `backend/app/db/`:
```bash
cd backend
alembic revision --autogenerate -m "describe_schema_change"
```

### 6.3 Roll Back a Migration
```bash
cd backend
alembic downgrade -1
```

Compose runs migrations through the `db-migrate` service before the API starts.

## 7. Data and model training

The current classifier uses IEEE-CIS inputs from `backend/data/raw/`. The backend
loads saved models from `backend/app/ml/saved/`. See the [project guide](../README.md)
for dataset locations and the [retraining instructions](reference/feedback-retraining.md)
for model updates. Keep experimental runs in a separate workspace to preserve the saved models.

## 8. Troubleshooting

| Symptom | What to check |
| --- | --- |
| API startup fails | Check `DATABASE_URL`, the migration result and `logs/detexa.log`. |
| The website cannot reach the API | Check the API port, `VITE_API_BASE_URL` and the backend's allowed browser origins. |
| Kafka connection fails | Use `127.0.0.1:29092` from the host and `kafka:9092` inside Compose. |
| Redis connection fails | Run `docker compose ps redis` and check the published port. |
