# Atlas — Multilingual RAG Platform with Retrieval Evaluation

> Ask questions in any language, get cited answers from documents in any language — with measured retrieval quality.

Atlas is a retrieval-augmented generation (RAG) backend for mixed-language document collections.
A question asked in Chinese can be answered from French and English sources, with every claim linked
to the exact file and page it came from. The project's focus is **cross-lingual retrieval** and
**measuring it**: a 3×3 query-language × document-language evaluation is the next milestone.

> **Status:** work in progress — weeks 0–3 of 7 done (ingestion, hybrid retrieval, grounded answers).
> Evaluation results and the Vue frontend are not published yet.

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
- **API** — FastAPI under `/api` (OpenAPI docs at `/api/docs`): workspaces, documents, search,
  chat (JSON and **SSE streaming**), on-demand citation translation with a cache table.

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
| Quality | pytest (190 offline tests with mock providers), ruff, live E2E smoke test |

## Quick start (Windows)

Requirements: Docker Desktop, [uv](https://docs.astral.sh/uv/).

```powershell
cd Dependencies
.\run_setup.bat                     # Postgres + Qdrant, Python env, migrations, tests, health check
copy backend\.env.example backend\.env   # then fill in API keys and set PROVIDER_MODE=cloud
.\run_integration.bat               # tokenizer download + live end-to-end test (ingest, search, chat)
```

Run the API manually:

```powershell
cd Dependencies\backend
uv run uvicorn app.main:app --reload --port 8000   # http://localhost:8000/api/docs
```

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
- [ ] Weeks 4–5 — evaluation: labelled multilingual test set, 3×3 language matrix, ablations
      (dense only / + lexical / + rerank / + translation), refusal accuracy, latency and cost
- [ ] Week 6 — auth, workspace isolation tests, CI
- [ ] Week 7 — Vue frontend integration, demo

## Repository layout

```
Dependencies/
  docker-compose.yml        Postgres + Qdrant
  run_setup.* / run_integration.*
  backend/
    app/  api/ ingestion/ retrieval/ generation/ providers/ vectorstore/ models/ core/
    alembic/  scripts/  tests/
corpus/                     evaluation documents (not committed; sources in corpus/SOURCES.md)
开发流程预测.md              development plan (Chinese)
```
