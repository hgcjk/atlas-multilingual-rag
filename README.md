# Atlas — Multilingual RAG Platform with Retrieval Evaluation

[![CI](https://github.com/hgcjk/atlas-multilingual-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/hgcjk/atlas-multilingual-rag/actions/workflows/ci.yml)

> Ask questions in any language, get cited answers from documents in any language — with measured retrieval quality.

Atlas is a retrieval-augmented generation (RAG) backend for mixed-language document collections.
A question asked in Chinese can be answered from French and English sources, with every claim linked
to the exact file and page it came from. The project's focus is **cross-lingual retrieval** and
**measuring it** with a 3×3 query-language × document-language evaluation (see Results).

> **Status:** working end to end — ingestion, hybrid retrieval, grounded answers, evaluation,
> JWT auth with tenant isolation tests, CI, Vue 3 web UI and one-command Docker deployment.
> Built with substantial AI assistance, see [How it was built](#how-it-was-built).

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
French and Chinese policy texts; 1,605 chunks) with **41 question items, each asked in en / fr / zh
(123 cases)**; 33 items are answerable, 8 deliberately not. Details, intervals, error analysis and
caveats: [`docs/experiments.md`](docs/experiments.md).

All figures below come from one run, `20261227_202913_v3-default`, with the index and settings the app uses by
default (contextual chunk headers, 15 rerank candidates).

| Retrieval configuration (99 answerable cases) | Hit@1 | Hit@5 | Evidence Recall@5 | MRR@10 |
|---|---|---|---|---|
| Dense only | 0.67 | 0.90 | 0.75 | 0.77 |
| Dense + lexical, no query translation | 0.59 | 0.89 | 0.59 | 0.71 |
| Dense + lexical + one-call query translation | 0.78 | 0.96 | 0.85 | 0.85 |
| **+ reranker, 15 candidates (default)** | **0.93** | **0.99** | **0.90** | **0.96** |

**Hit@k**: at least one relevant chunk in the top k. **Evidence Recall@5**: share of the gold evidence
covered by the top 5.

| Answers (default settings) | Result | 95% interval |
|---|---|---|
| Unanswerable questions refused | 24 of 24 (8 items) | |
| Answerable questions answered | 99 of 99 (33 items) | |
| Answers judged correct | 96 of 99 (97%) | 93–100% |
| Answers fully supported by their citations | 97 of 99 (98%) | 95–100% |

*Judged by `qwen3.7-plus`, a different model family from the one that writes the answers. A second AI reviewer
(Claude) re-read 24 of these answers: it agreed on correctness for 23 and on support for 21, finding three
small unsupported details the judge had missed. The support figure is therefore optimistic. **No person has
checked the verdicts yet.** Intervals resample items.*

- **Naive hybrid search breaks cross-lingual retrieval** (cross-lingual MRR 0.80 → 0.47); translating the
  query once into every knowledge-base language restores it (0.83), and the reranker lifts it to 0.95.
- **The reranker adds +0.15 Hit@1** (95% interval +0.06 to +0.25), the full pipeline +0.26 over dense only.
- **Error analysis → fix**: questions naming a document retrieved its cover page instead of the answer.
  Contextual chunk headers fixed that case in 2 of 3 languages.
- **Known failures**: the Chinese version of that question still misses the right page, and the system answers
  it wrongly instead of refusing. One French answer turned 800 billion yuan (8000亿) into 8,000 billion in a
  side remark.
- Median latency 4.1 s per answer (retrieval 2.8 s, generation 1.2 s). Embedding + reranking cost ≈ ¥0.003 per
  query; LLM calls (translation, answer) are not included.

<p align="center">
  <img src="evaluation/results/20261227_202913_v3-default/chart_experiments.png" width="48%">
  <img src="evaluation/results/20261227_202913_v3-default/chart_matrix_F_full_candidates_15.png" width="40%">
</p>

## Versions

### v2 — December 27, 2026 (current)

An evaluation and documentation release. **The retrieval and answering pipeline is the same as in v1**: what
improved is how it is measured, and how honestly the results are reported.

| | v1 (December 15) | v2 (December 27) |
|---|---|---|
| Default settings (contextual headers + 15 candidates) | never evaluated together | evaluated end to end in a single run |
| Source of the published figures | several runs with different settings | one run, one index, one configuration |
| Answer quality | only refusals and citation targets | correctness and support graded by an independent model, sample re-read by a second one |
| Wrongly refused questions | 3 of 99 (index without headers) | 0 of 99 (default settings) |
| Confidence intervals | over 99 cases, too narrow | over 33 items, because the three language versions are correlated |
| Comparing two configurations | by looking at the averages | paired differences with intervals (`scripts/compare_runs.py`) |
| Offline tests | 332 | 348 |

**Changed**
- "Recall@k" is now called Hit@k, which is what it always measured; Evidence Recall@5 is reported next to it.
- Claims the data did not support were removed or reworded: "no hallucinated answers", "answered correctly",
  and the gain of contextual headers on the full pipeline, which is not statistically conclusive.
- The cost per query now says that LLM calls are not included.

**Added**
- Answer grading (`scripts/judge_answers.py`) and a one-click final evaluation (`run_final_eval.bat`) with an API
  key check and a trial run before the paid part.
- Limitations, known failures and an account of how AI was used.

**Fixed**
- The evaluation created and scored an empty knowledge base when the real one belonged to another account. It
  now finds the indexed one, or stops before any paid call.
- Failed calls (for example an account out of credit) silently skipped reranking during an evaluation. They are
  now reported, and such a run is rejected.

**What it revealed**: answers sometimes add small details that the cited passages do not contain, one question is
answered wrongly in Chinese instead of being refused, and Chinese number units can be mistranslated.

### v1 — December 15, 2026 (commit `dee10f2`)

First complete version: ingestion, hybrid cross-lingual retrieval, reranking, contextual chunk headers, cited
answers with refusal, JWT accounts, CI, Vue 3 web UI and Docker deployment, with a first evaluation on 123 cases.

## Limitations

- **Small, LLM-drafted test set**: 33 answerable items, drafted by DeepSeek and reviewed by Gemini with only
  spot checks by a human. Questions stay close to the source wording, so real questions are probably harder.
- **No held-out set**: settings were chosen on the same questions they are reported on.
- **Answers are graded by AI models only**, not yet by a person. Scores are close to the ceiling, which also
  says that this test set is easy.
- Tested on English, French and Chinese; other languages are best effort.
- Documents are processed by in-process background tasks: a restart interrupts the ones in progress.
- Scanned PDFs are not supported (no OCR).

## How it was built

This is a portfolio project built with AI assistance: Claude helped with the architecture, interface
contracts and task breakdown, DeepSeek wrote most of the implementation, and evaluation questions were
drafted by DeepSeek and reviewed by Gemini. I set the goal and constraints, ran the pipeline and the
experiments, and decided what to keep.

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
| Quality | pytest (330+ offline tests with mock providers), ruff, live E2E smoke test, evaluation harness |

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

## Next steps

- [ ] Human check of 24 graded answers, and agreement with the LLM judge
- [ ] Stop answers from adding details that the cited passages do not contain
- [ ] Harder, human-written questions as a held-out set
- [ ] Section-level headers and down-weighting of covers and tables of contents
- [ ] Screenshots, demo video, licence, public release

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
