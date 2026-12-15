FROM python:3.12-slim

# Official uv install (pinned version); uv manages the virtualenv at /app/.venv.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install runtime dependencies first so this layer is cached when only app code changes.
# The project itself is not installed (it is copied as plain files below); eval is excluded.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY app/ ./app/
COPY alembic/ ./alembic/
COPY alembic.ini ./
COPY scripts/ ./scripts/
COPY docker-entrypoint.sh ./

RUN useradd --create-home --uid 10001 atlas \
    && mkdir -p /app/data \
    && chown -R atlas:atlas /app \
    && chmod +x /app/docker-entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH"

USER atlas

EXPOSE 8000

ENTRYPOINT ["sh", "/app/docker-entrypoint.sh"]
