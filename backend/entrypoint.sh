#!/bin/sh
set -eu
if [ "$#" -gt 0 ]; then
    exec "$@"
fi
case "${SKIP_MIGRATIONS:-false}" in
    true|1) ;;
    *) alembic upgrade head ;;
esac
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
