#!/bin/sh
set -e

# Apply database migrations before serving traffic.
alembic upgrade head

exec uvicorn app.main:app --host 0.0.0.0 --port 8000
