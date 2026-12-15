# Atlas — Multilingual RAG Platform with Retrieval Evaluation

[![CI](https://github.com/hgcjk/atlas-multilingual-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/hgcjk/atlas-multilingual-rag/actions/workflows/ci.yml)

> Ask questions in any language, get cited answers from documents in any language — with measured retrieval quality.

Atlas is a retrieval-augmented generation (RAG) backend for mixed-language document collections.
A question asked in Chinese can be answered from French and English sources, with every claim linked
to the exact file and page it came from. The project's focus is **cross-lingual retrieval** and
**measuring it** with a 3×3 query-language × document-language evaluation (see Results).

> **Status:** all 7 planned weeks done — ingestion, hybrid retrieval, grounded answers, evaluation,
> JWT auth with tenant isolation tests, CI, Vue 3 web UI and one-command Docker deployment.

## What works today

- **Ingestion** — PDF / TXT / Markdown parsing and cleaning (headers, footers, hyphenation),
  per-chunk language detection, token-based chunking that **splits on language switches**,
  de-duplication by file hash, retries, and deletes that also remove the vectors.
- **Hybrid cross-lingual retrieval**
  - *dense* channel: multilingual embeddings, works across languages directly;
  - *lexical* channel: BM25-style sparse vectors (IDF computed by Qdrant). Lexical matching cannot cross
    languages, so the query is translated into every language present in the knowledge base in
    **one** structured LLM call, and each language is searched separately;
  - Reciprocal Rank Fusion, then a cross-encoder reranker;
  - graceful degradation (translation or rerank failures fall back instead of erroring) and per-step timings.
- **Grounded answers** — inline `[n]` citations mapped to file + page, answers in the user's language
  with original-language terms kept in parentheses (`补考（rattrapage）`), and refusal when evidence is
  insufficient (rerank-score pre-check, then a model `[[NO_ANSWER]]` token).
- **Prompt-injection defence** — retrieved text is wrapped in escaped `<document>` blocks and treated
  as untrusted data; covered by a live end-to-end test.
- **Auth & isolation** — JWT (register / login), bcrypt passwords; every query is filtered by
  workspace and owner, with tests that a second user gets 404 on every route.
- **API** — FastAPI under `/api` (OpenAPI docs at `/api/docs`): workspaces, documents, search,
  chat (JSON and **SSE streaming**), on-demand citation translation with a cache table.

## Results

Evaluated on a 17-document AI-governance / climate-policy corpus in English, French and Chinese
(UNESCO recommendations, Paris Agreement, EU AI Act, French AI Commission report, IPCC summary,
French and Chinese policy texts; 1,605 chunks) with **123 questions** (41 items × en/fr/zh,
8 items deliberately unanswerable). Details, error analysis and caveats: [`docs/experiments.md`](docs/experiments.md).

| Retrieval configuration | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| Dense only | 0.51 | 0.81 | 0.64 |
| Dense + lexical, no query translation | 0.39 | 0.79 | 0.55 |
| Dense + lexical + one-call query translation | 0.65 | 0.91 | 0.75 |
| + reranker | 0.88 | 0.95 | 0.91 |
| + contextual chunk headers | **0.91** | **0.99** | **0.94** |

- **Naive hybrid search breaks cross-lingual retrieval** (cross-lingual MRR 0.69 → 0.28); translating the
  query once into every knowledge-base language restores it (0.73), the reranker lifts it to 0.94.
- **No hallucinated answers**: 24/24 unanswerable questions refused; 3/99 answerable ones wrongly refused.
  Citation precision 0.84.
- **Error analysis → fix**: questions naming a document retrieved its cover page instead of the answer;
  contextual chunk headers fixed it in 2 of 3 languages and raised dense-only MRR by 0.12 (regressions
  reported in the doc).
- Full pipeline latency ≈ 3.3 s retrieval + 1 s generation; ≈ ¥0.006 per query with 30 rerank candidates
  (reranking dominates; 15 candidates, now the default, halve it).

<p align="center">
  <img src="evaluation/results/20261214_224425_v2/chart_experiments.png" width="48%">
  <img src="evaluation/results/20261214_234506_v2-ctx/chart_matrix_E_full.png" width="40%">
</p>

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U[Upload PDF/TXT/MD] --> P[Parse & clean] --> C[Chunk by tokens<br/>split on language switch]
        C --> L[Detect language]
        L --> E[Dense embedding]
        L --> X[Lexical sparse vector]
    end
    E --> Q[(Qdrant<br/>dense + lexical)]
    X --> Q
    C --> PG[(PostgreSQL<br/>documents, chunks)]

    subgraph Query
        QQ[Question] --> D[Dense search]
        QQ --> T[Translate once<br/>to KB languages] --> LX[Lexical search<br/>per language]
        D --> F[RRF fusion]
        LX --> F --> R[Rerank] --> G[LLM answer<br/>with citations]
    end
    Q --> D
    Q --> LX
    PG --> R
```

| Layer | Choice |
|---|---|
| API | Python 3.12, FastAPI, Pydantic v2, SSE |
| Storage | PostgreSQL 17 (SQLAlchemy 2 + Alembic), Qdrant (dense + sparse vectors, payload filters) |
| Models | behind provider interfaces (mock / OpenAI-compatible HTTP), configured in `.env` |
| — embedding | Alibaba Model Studio `qwen3.7-text-embedding-flash` (1024 dims) |
| — reranker | Alibaba Model Studio `qwen3-rerank` |
| — LLM | DeepSeek (`deepseek-flash`) for translation and answers |
| Text | PyMuPDF, `lingua` language detection, BGE-M3 tokenizer via `tokenizers` (no torch) |
| Quality | pytest (~290 offline tests with mock providers), ruff, live E2E smoke test, evaluation harness |

## Quick start (Windows)

Requirements: Docker Desktop, [uv](https://docs.astral.sh/uv/).

```powershell
cd Dependencies
.\run_setup.bat                     # Postgres + Qdrant, Python env, migrations, tests, health check
copy backend\.env.example backend\.env   # then fill in API keys and set PROVIDER_MODE=cloud
.\run_integration.bat               # tokenizer download + live end-to-end test (ingest, search, chat)
```

Or run the whole app in Docker, one command (after `run_integration.bat` has downloaded the tokenizer):

```powershell
cd Dependencies
docker compose --profile full up -d --build    # Postgres + Qdrant + API + web UI
# -> http://localhost:8080   (or just double-click run_docker.bat, which also picks free ports)
```

```
browser ──► web (Nginx: built Vue app, /api proxy, SSE unbuffered) ──► api (FastAPI) ──► Postgres / Qdrant
```

Run the API manually:

```powershell
cd Dependencies\backend
uv run uvicorn app.main:app --reload --port 8000   # http://localhost:8000/api/docs
```

Web UI in development mode, with hot reload (Vue 3 + TypeScript + Vite, needs Node.js 20+):

```powershell
cd Dependencies
.\run_api.bat         # databases + API on :8000 (keep it open)
.\run_frontend.bat    # http://localhost:5173, proxies /api to :8000
```

Register an account in the UI, then run `.\run_give_workspaces.bat` once to move the knowledge
bases built by the ingestion scripts (owned by the internal `dev@local` user) to that account.

`PROVIDER_MODE=mock` runs everything offline with deterministic fake models (used by the test suite).

## Main endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` / `GET` | `/api/workspaces` | create / list knowledge bases |
| `POST` | `/api/workspaces/{id}/documents` | upload a document (processed in the background) |
| `GET` / `DELETE` | `/api/documents/{id}` | status / delete (vectors included) |
| `POST` | `/api/workspaces/{id}/search` | hybrid cross-lingual retrieval with debug info |
| `POST` | `/api/workspaces/{id}/chat` | grounded answer with citations |
| `POST` | `/api/workspaces/{id}/chat/stream` | the same, streamed as SSE |
| `GET` | `/api/chunks/{id}/translation?lang=zh` | translate a cited passage (cached) |

## Roadmap

- [x] Weeks 0–1 — infrastructure, ingestion pipeline
- [x] Week 2 — hybrid cross-lingual retrieval
- [x] Week 3 — grounded generation, refusal, streaming
- [x] Weeks 4–5 — evaluation: multilingual test set, 3×3 language matrix, ablations, refusal and
      citation accuracy, latency and cost; contextual chunk headers from error analysis
- [x] Week 6 — JWT auth, cross-user isolation tests, GitHub Actions CI, Docker image
- [x] Week 7 — Vue 3 web UI (streaming chat, clickable citations, source viewer with translation, document management), Nginx + one-command Docker Compose deployment
- [ ] Next — demo video, product features, public release

## Repository layout

```
Dependencies/
  docker-compose.yml        Postgres + Qdrant (+ API + web with --profile full)
  run_setup.* / run_integration.* / run_api.* / run_frontend.bat
  frontend/                 Vue 3 web UI (assistant panel + source viewer); Dockerfile + nginx.conf
  backend/
    app/  api/ ingestion/ retrieval/ generation/ providers/ vectorstore/ models/ core/
    alembic/  scripts/  tests/
corpus/                     source documents (not committed; sources in corpus/SOURCES.md)
evaluation/                 datasets, experiment configs, results (reports, charts, per-case records)
docs/experiments.md         evaluation write-up
开发流程预测.md              development plan (Chinese)
```
