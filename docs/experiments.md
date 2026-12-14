# Experiments

All numbers come from `evaluation/datasets/atlas_v1.jsonl` (123 cases: 33 answerable items + 8
unanswerable items, each asked in English, French and Chinese) on the 17-document corpus listed in
`corpus/SOURCES.md` (1,605 chunks; en 917 / fr 539 / zh 149). See `evaluation/datasets/README.md`
for how the set was built and its limitations. 95% intervals are bootstrap intervals over cases.

Models: embeddings `qwen3.7-text-embedding-flash` (1024 dims), reranker `qwen3-rerank`, LLM
`deepseek-flash` (query translation and answers). Raw outputs, per-case records and charts are in
`evaluation/results/<run>/`.

## 1. Retrieval ablation (run `20261214_224425_v2`)

Recall@k here means *success@k*: at least one chunk containing a gold quote is in the top k.

| Configuration | Recall@1 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| A — dense only | 0.51 | 0.81 | 0.64 | 0.65 |
| B — lexical only (per-language BM25-style sparse) | 0.32 | 0.74 | 0.51 | 0.54 |
| C — dense + lexical, **no** query translation | 0.39 | 0.79 | 0.55 | 0.50 |
| D — dense + lexical **with** one-call query translation | 0.65 | 0.91 | 0.75 | 0.72 |
| E — D + reranker (30 candidates) | 0.88 | 0.95 | 0.91 | 0.87 |
| F — D + reranker (15 candidates) | **0.93** | **0.97** | **0.94** | **0.89** |

Cross-lingual questions only (the question language is not a language of any gold evidence, n = 34):

| Configuration | Recall@5 | MRR@10 |
|---|---|---|
| A — dense only | 0.88 | 0.69 |
| C — hybrid, no translation | 0.62 | **0.28** |
| D — hybrid + translation | 0.85 | 0.73 |
| E — full | 0.97 | 0.94 |
| F — full, 15 candidates | 1.00 | 0.99 |

Findings:

1. **Naive hybrid search hurts cross-lingual retrieval.** Adding the lexical channel without
   translation drops cross-lingual MRR from 0.69 (dense only) to 0.28: a Chinese query cannot match
   French or English tokens, so the lexical channel only injects noise into the fusion.
2. **Translating the query once into every knowledge-base language fixes it** (MRR 0.28 → 0.73) and
   makes hybrid retrieval beat dense-only overall (Recall@1 0.51 → 0.65).
3. **The reranker is the largest single gain** (Recall@1 0.65 → 0.88).
4. **Fewer rerank candidates did not hurt** (15 vs 30: 0.93 vs 0.88 Recall@1, intervals overlap) and
   halves reranking cost — 15 is now the default (`SearchOptions.candidate_k`).

## 2. 3×3 language matrix (parallel documents, search restricted to one document language)

Full pipeline (E), Recall@5 / MRR@10, rows = question language, columns = document language:

| | en docs | fr docs | zh docs |
|---|---|---|---|
| en question | 1.00 / 0.90 | 0.89 / 0.82 | 0.86 / 0.87 |
| fr question | 1.00 / 0.94 | 0.94 / 0.91 | 1.00 / 0.88 |
| zh question | 1.00 / 0.80 | 0.89 / 0.80 | 1.00 / 0.95 |

Dense-only (A) is markedly weaker on French documents (Recall@5 0.61–0.72 down the fr column) —
the reranker closes most of that gap. Cells have 14–18 cases, so single-cell differences are noisy.

## 3. Answers: refusal and citations (run `20261214_232813_v2-answers`, full pipeline)

| | count |
|---|---|
| Answered correctly (answerable) | 96 |
| Refused correctly (unanswerable) | 24 / 24 |
| Wrongly refused (answerable) | 3 of 99 (3.0%) |
| **Hallucinated answers to unanswerable questions** | **0** |

Citation precision (share of `[n]` citations that point to a gold-evidence chunk): **0.84**
(en 0.89 / zh 0.84 / fr 0.80). The three wrong refusals are the three language versions of the
same item, analysed below.

## 4. Error analysis → fix: contextual chunk headers

**Failure.** *"According to UNESCO's Recommendation on the Ethics of Artificial Intelligence, what
two legal principles must be respected in the use of data?"* failed in all three languages
(Recall@10 = 0). The question names the document, and the only chunks containing that title are
the cover, preface and table of contents (pages 1–7), so they won the retrieval; the answer
("International law and national sovereignty…") is on page 23, in a chunk that never mentions the
title. With only front matter as evidence the model correctly declined to answer — the refusal
logic worked, retrieval did not. (Ironically the document name was added to the questions during
review to make them self-contained, which is also how real users ask.)

**Fix.** Contextual chunk headers: at indexing time every chunk is embedded, lexically indexed and
reranked as `[Document: <title>]\n<chunk text>`; the stored and cited text is unchanged. Indexed
into a separate knowledge base (`atlas-corpus-ctx`) and evaluated on the same dataset.

Results (run `20261214_234506_v2-ctx` vs the same configurations in `20261214_224425_v2`):

| Configuration | Recall@1 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| A — dense only | 0.51 → **0.66** | 0.81 → **0.90** | 0.64 → **0.76** | 0.65 → **0.74** |
| D — hybrid + translation | 0.65 → **0.76** | 0.91 → **0.96** | 0.75 → **0.85** | 0.72 → **0.83** |
| E — full (30 candidates) | 0.88 → **0.91** | 0.95 → **0.99** | 0.91 → **0.94** | 0.87 → **0.89** |

Per case (MRR@10, full pipeline): 9 better, 86 unchanged, 4 worse. Dense-only: 35 better, 54
unchanged, 10 worse. In the 3×3 matrix the full pipeline now reaches Recall@5 ≥ 0.93 in every cell
(French-document column 0.89 / 0.94 / 0.89 → 0.94 in all three cells).

- **The target failure is fixed in 2 of 3 languages**: the English and French versions of the UNESCO
  question now retrieve page 23 at rank 1; the Chinese version still fails (cover-page chunks of the
  Chinese edition still win), so the fix is not complete.
- **Regressions exist and are reported**: with the full pipeline, two items drop from rank 1–2 to rank
  2–4 (IPCC "enablers of climate action", French climate-law domestic flights). With dense only, the
  largest drops are the two Chinese climate white-paper items (q0024, q0025) and one EU AI Act item
  (q0019). A hypothesis to test: in long single-topic files every chunk now carries the same header,
  which makes neighbouring chunks look more alike.
- Headers cost nothing at query time; re-indexing the corpus cost ¥0.08 (all texts change, so the
  embedding cache cannot be reused).

**Decision:** contextual headers are now on by default (`CONTEXTUAL_HEADERS=true`, knowledge base
`atlas-corpus-ctx`). Next steps: section-level headers ("Article 5", "Chapter III") from the document
structure, and down-weighting pure front-matter chunks (cover, contents), measured one change at a time.


## 5. Evaluation bugs found along the way

- **nDCG above 1** in the first run (v1): the ideal DCG assumed one relevant chunk per gold quote,
  but a quote can appear in several chunks (overlap, page breaks, three language versions). Fixed
  by using max(gold evidence count, relevant chunks retrieved) for the ideal ranking.
- **Latency contaminated by caches** in v1: experiments shared the in-process query-embedding and
  translation caches, so later configurations looked 20× faster. Caches are now cleared before each
  configuration.
- **Cost under-estimated ~3×**: the estimate counted only the top-k hits returned by the reranker,
  but every candidate is sent and the query is billed once per candidate. The real bill for the
  whole project so far: reranking 7.9 M tokens = ¥3.96, embeddings 0.61 M tokens = ¥0.08.

## 6. Latency and cost (v2, caches cleared per configuration)

| | p50 | p95 |
|---|---|---|
| Query embedding (cloud) | 1.17 s | 1.23 s |
| Query translation (1 LLM call, parallel with embedding) | 1.15 s | 2.23 s |
| Rerank (30 candidates) | 1.84 s | 2.01 s |
| Full retrieval (E) | 3.24 s | 3.87 s |
| Answer generation | 1.02 s | 3.33 s |
| End-to-end answer | 4.33 s | 6.78 s |

Reranking dominates both latency and cost (≈ 12 k tokens per query at 30 candidates, ≈ ¥0.006 per
query); embeddings cost ≈ ¥0.00001 per query.
