# Detexa Deployment

Run these commands from the project root with Docker Compose and Linux containers.

## Prepare the database

Copy `.env.example` to `.env` on first setup. Set a private `SECRET_KEY`.
In Neon, select the project, branch, database and role. Copy the pooled URL to
`DATABASE_URL` and the direct URL to `DATABASE_URL_UNPOOLED`. Keep the TLS
options in both URLs. The API and both workers use the pooled address.
Alembic uses the direct address and falls back to the application URL when
the direct address is empty. Check shell overrides for both URLs before starting.

Compose runs `alembic upgrade head` on the chosen Neon branch at startup.
Use a fresh Compose project name when switching databases so pending Kafka events
and cached Redis records belong to the correct database.

## Build and start Detexa

```sh
docker compose config --quiet
docker compose build backend streaming-worker frontend
docker compose up -d --wait --wait-timeout 200
docker compose ps -a
```

## Check service health

Neon hosts PostgreSQL outside Docker. The database migration uses the backend image.
The setup jobs for logs, Kafka storage and database migrations should exit with code zero.
Redis, Kafka, the API, the worker and Nginx should be healthy.
The API waits for migrations. The worker probe checks recent Kafka partition
assignment, Redis and the migrated database. One worker is expected per assigned partition.

Open http://127.0.0.1:5173 and check http://127.0.0.1:8000/health/ready.
Check the database revision on the direct connection with `docker compose run --rm --no-deps db-migrate alembic current`.
Nginx forwards `/api/v1/` over the Compose network. Published ports bind to loopback.
Override defaults with `DETEXA_WEB_PORT` (5173), `DETEXA_API_PORT` (8000),
`DETEXA_REDIS_PORT` (6379) and
`DETEXA_KAFKA_HOST_PORT` (29092). Internal clients use `kafka:9092`.
The images include their model files. Rebuild both Python images after model updates.

## Verify the database and workers

The current revision should match `docker compose exec -T backend alembic heads`.
Check `GET /api/v1/system/readiness` for database and Redis connectivity.
Use `docker compose exec -T redis redis-cli ping` to check Redis directly.
Use `docker compose down` to stop Detexa while retaining event and cache volumes.
Neon stores payments independently of those volumes.

## Logs and automated checks

The project folder `logs/` holds application logs. Use `docker compose logs -f backend`
to follow the API in your terminal. For startup failures, check
`docker compose logs logs-init db-migrate backend`.

The [automated workflow](../.github/workflows/ci.yml) builds the website, API and worker,
uses an isolated GitHub Actions PostgreSQL service named `ci-db` and checks payment processing and recovery.
See the [streaming guide](reference/stream-pipeline.md) for worker diagnostics.
