# Atlas Backend

FastAPI REST API for Atlas — Multilingual RAG Platform with Retrieval Evaluation.
All routes are under `/api`; interactive docs at `/api/docs`.

## Layout

```
app/
  api/          REST routes (health for now)
  core/         settings (.env)
  db/           SQLAlchemy engine/session
  models/       users, documents, chunks, translations
  providers/    LLM / Embedding / Reranker interfaces + cloud (HTTP) and mock implementations
  vectorstore/  Qdrant collection layout (dense + sparse, payload indexes)
alembic/        migrations
scripts/        one-off utilities (init_qdrant)
tests/          pytest (mock providers, no network)
```

## Setup (Windows PowerShell, from `Dependencies\`)

```powershell
# 1. Infrastructure
docker compose up -d
docker compose ps            # postgres and qdrant should show "healthy"

# 2. Python environment (uv; caches kept on D:)
cd backend
$env:UV_CACHE_DIR = "D:\agentcache\uv"
$env:UV_PYTHON_INSTALL_DIR = "D:\agentcache\python"
uv sync --python 3.12 --extra dev          # add --extra eval for offline evaluation baselines
Copy-Item .env.example .env                # then fill in API keys, set PROVIDER_MODE=cloud when ready

# 3. Database schema + vector collection
uv run alembic upgrade head
uv run python -m scripts.init_qdrant

# 4. Quality checks
uv run ruff check .
uv run pytest

# 5. Run the API
uv run uvicorn app.main:app --reload --port 8000
# in another terminal:
curl.exe http://localhost:8000/api/health
```

## Provider modes

- `PROVIDER_MODE=mock` — deterministic fakes, no network (default; used by tests).
- `PROVIDER_MODE=cloud` — OpenAI-compatible `/chat/completions` and `/embeddings`, plus a
  `/rerank` endpoint (Jina / Cohere / SiliconFlow style). Configure base URL, key and model
  for each in `.env`.

Cloud BGE-M3 embedding endpoints usually return dense vectors only, so `EmbeddingResult.sparse`
is `None` in cloud mode; the Qdrant collection already has a `sparse` slot for later.

## Docker

From `Dependencies/`, build and start the full stack (PostgreSQL + Qdrant + API):

```bash
docker compose --profile full up -d --build
```

The `api` service lives under the `full` profile, so a plain `docker compose up -d` still starts
only PostgreSQL and Qdrant. Before starting the API, make sure you have:

- `backend/.env` (copy it from `.env.example` and fill in settings such as `JWT_SECRET` and API
  keys).
- `backend/assets/bge-m3/tokenizer.json` (the tokenizer is not baked into the image;
  `backend/assets/` is mounted read-only at `/app/assets`).

The service runs as a non-root user, runs `alembic upgrade head` before starting uvicorn on port
8000, and keeps uploaded data in the `api_data` volume mounted at `/app/data`. Health check:
`http://localhost:8000/api/health`.
