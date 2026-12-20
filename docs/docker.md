# Local Docker deployment

Use Docker Compose v2.20 or later with Linux containers. Run from the repository root.
Check the shell and project `.env` before starting. An existing `DATABASE_URL` overrides the
local database and Alembic will migrate that target. For an isolated run, unset it and
use an empty Compose environment file. Set a unique `SECRET_KEY` and a URL-safe
`DETEXA_POSTGRES_PASSWORD` before initializing the database. Defaults are for local development.
PostgreSQL initializes the password on first use of a fresh volume only.

```sh
docker compose config --quiet
docker compose build --no-cache backend streaming-worker frontend
docker compose up -d --wait --wait-timeout 200
docker compose ps -a
```

PostgreSQL 16 starts by default. The database migration uses the backend image.
The migration and Kafka volume ownership jobs should exit with code zero.
Redis, PostgreSQL, Kafka, the API, the worker and Nginx should be healthy.
The API waits for migrations. The worker probe checks recent Kafka partition
assignment, Redis and the migrated database. One worker is expected per assigned partition.

Open http://127.0.0.1:5173 and check http://127.0.0.1:8000/health/ready.
Nginx forwards `/api/v1/` over the Compose network. Published ports bind to loopback.
Override defaults with `DETEXA_WEB_PORT` (5173), `DETEXA_API_PORT` (8000),
`DETEXA_POSTGRES_PORT` (5432), `DETEXA_REDIS_PORT` (6379) and
`DETEXA_KAFKA_HOST_PORT` (29092). Internal clients use `kafka:9092`.
The images include their model files. Rebuild both Python images after model updates.

On a disposable stack only, this test writes one synthetic user and three transactions.

```sh
docker compose exec -T backend python - < scripts/docker_smoke.py
```

In PowerShell use `Get-Content -Raw scripts/docker_smoke.py | docker compose exec -T backend python -`.
Inspect failures with `docker compose logs --tail 50 db-migrate backend streaming-worker`.
Use `docker compose down` to stop the stack while keeping data volumes.
