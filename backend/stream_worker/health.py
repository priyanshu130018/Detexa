"""Compose probe for consumer assignment and required storage services."""
import os
from pathlib import Path
import time

import psycopg2
import redis


def main():
    heartbeat = Path(os.environ["WORKER_HEARTBEAT_FILE"])
    if not heartbeat.exists() or time.time() - heartbeat.stat().st_mtime > 15:
        raise SystemExit("Consumer has no recent partition assignment")
    redis.Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=2, socket_timeout=2).ping()
    with psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=2) as conn:
        with conn.cursor() as cursor:
            cursor.execute("SELECT 1 FROM alembic_version")
            if not cursor.fetchone():
                raise SystemExit("Database migrations missing")


if __name__ == "__main__":
    main()
