# Experiments

All numbers come from `evaluation/datasets/atlas_v1.jsonl` (123 cases: 33 answerable items + 8
unanswerable items, each asked in English, French and Chinese) on the 17-document corpus listed in
`corpus/SOURCES.md` (1,605 chunks; en 917 / fr 539 / zh 149). See `evaluation/datasets/README.md`
for how the set was built and its limitations. The three language versions of an
item are not independent, so 95% intervals resample whole items (33 answerable items), not cases. The
stored `report.md` files of the December 14 runs still resample single cases, call Hit@k "Recall@k",
and have narrower intervals.

Models: embeddings `qwen3.7-text-embedding-flash` (1024 dims), reranker `qwen3-rerank`, LLM
`deepseek-flash` (query translation and answers). Raw outputs, per-case records and charts are in
`evaluation/results/<run>/`.

## 0. Current results (run `20261227_202913_v3-default`)

One run on the index the app uses (`atlas-corpus-ctx`, contextual headers) for retrieval, matrix and
answers. **F is the default configuration.** Sections 1–7 describe the December 14 runs that led to it;
sections 1–3 are without headers, so their numbers are lower and must not be mixed with these.

| Configuration | Hit@1 | Hit@5 | Evidence Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| A — dense only | 0.67 | 0.90 | 0.75 | 0.77 | 0.74 |
| B — lexical only | 0.40 | 0.84 | 0.76 | 0.59 | 0.64 |
| C — dense + lexical, no query translation | 0.59 | 0.89 | 0.59 | 0.71 | 0.59 |
| D — dense + lexical with query translation | 0.78 | 0.96 | 0.85 | 0.85 | 0.83 |
| E — D + reranker (30 candidates) | 0.91 | 0.99 | 0.90 | 0.94 | 0.89 |
| **F — D + reranker (15 candidates)** | **0.93** | **0.99** | **0.90** | **0.96** | **0.90** |

Paired differences (method in section 7):

| Comparison | Metric | Difference | 95% interval | Reading |
|---|---|---|---|---|
| C − A, cross-lingual cases | MRR@10 | −0.32 | −0.43 to −0.22 | supported |
| D − C, cross-lingual cases | MRR@10 | +0.36 | +0.22 to +0.49 | supported |
| D − A, cross-lingual cases | MRR@10 | +0.04 | −0.10 to +0.17 | not conclusive |
| D − A | Hit@1 | +0.11 | −0.01 to +0.23 | not conclusive |
| F − D (reranker) | Hit@1 | +0.15 | +0.06 to +0.25 | supported |
| F − A (full pipeline vs dense) | Hit@1 | +0.26 | +0.13 to +0.40 | supported |
| F − E (15 vs 30 candidates) | Hit@1 | +0.02 | 0.00 to +0.05 | not conclusive |

3×3 matrix, configuration F, Hit@5 / MRR@10, rows = question language, columns = document language
(14–18 cases per cell):

| | en docs | fr docs | zh docs |
|---|---|---|---|
| en question | 1.00 / 1.00 | 0.94 / 0.94 | 0.93 / 0.93 |
| fr question | 1.00 / 0.97 | 0.94 / 0.92 | 0.93 / 0.89 |
| zh question | 0.94 / 0.92 | 1.00 / 0.88 | 1.00 / 1.00 |

Answers, configuration F:

| | Result | 95% interval |
|---|---|---|
| Unanswerable cases refused | 24 of 24 | |
| Answerable cases answered | 99 of 99 | |
| Judged correct / partial / incorrect | 96 / 1 / 2 | correct: 93–100% |
| Judged fully / partially / not supported by the citations | 97 / 2 / 0 | full: 95–100% |
| Citations pointing to a gold-evidence chunk | 0.81 | |

The judge is `qwen3.7-plus` (`scripts/judge_answers.py`); the answers are written by `deepseek-flash`. It
sees the reference answer, the gold quotes and the full text of the cited chunks. **Its verdicts have not
been checked by a person yet.**

A second AI reviewer (Claude, which also helped design the project) re-read the 24 sampled answers against the
full cited passages (`second_ai_review.json`). It agreed with the judge on correctness for 23 of 24 and on
support for 21 of 24. The judge had missed three added details: a wrong section number (`q0002-zh`), an
article number that is right but not in the cited passage (`q0019-zh`), and the term REDD+, which comes from
the model's own knowledge (`q0037-fr`). The judge is too lenient on support, so 97 of 99 is an upper estimate.
The sample happens to contain none of the answers the judge rejected.

The three answers it did not accept:

- `q0007-zh` (incorrect): the cover-page problem of section 4, still open in Chinese. The right passage is not
  retrieved, and the model builds an answer from a related one instead of refusing. This is the failure that
  matters most: a refusal rate of 24/24 on unanswerable questions does not cover it.
- `q0025-fr` (incorrect): the two requested figures are right, but an extra remark turns 8000亿 (800 billion)
  yuan into "8 000 milliards". Chinese number units are a risk in cross-lingual answers.
- `q0004-fr` (partial): names the expected FAIR principles and adds others from the same document. The judge is
  arguably too strict here.

The three wrong refusals of section 3 are gone with headers: two are now answered correctly, the third is
`q0007-zh`.

Latency (p50 / p95): retrieval with F 3.1 / 4.5 s; complete answer 4.1 / 7.4 s. Reranking 15 candidates costs
≈ ¥0.003 per query.

## 1. Retrieval ablation (run `20261214_224425_v2`)

**Hit@k**: at least one chunk containing a gold quote is in the top k (stored as `recall@k` in the
records). **Evidence Recall@5**: share of the gold quotes covered by the top 5.

| Configuration | Hit@1 | Hit@5 | Evidence Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| A — dense only | 0.51 | 0.81 | 0.69 | 0.64 | 0.65 |
| B — lexical only (per-language BM25-style sparse) | 0.32 | 0.74 | 0.59 | 0.51 | 0.54 |
| C — dense + lexical, **no** query translation | 0.39 | 0.79 | 0.51 | 0.55 | 0.50 |
| D — dense + lexical **with** one-call query translation | 0.65 | 0.91 | 0.75 | 0.75 | 0.72 |
| E — D + reranker (30 candidates) | 0.88 | 0.95 | 0.87 | 0.91 | 0.87 |
| F — D + reranker (15 candidates) | **0.93** | **0.97** | **0.88** | **0.94** | **0.89** |

Cross-lingual questions only (the question language is not a language of any gold evidence, n = 34):

| Configuration | Hit@5 | MRR@10 |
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
   makes hybrid retrieval beat dense-only overall (Hit@1 0.51 → 0.65). On cross-lingual questions
   alone, it is not conclusively better than dense-only (0.73 vs 0.69).
3. **The reranker is the largest single gain** (Hit@1 0.65 → 0.88).
4. **Fewer rerank candidates did not hurt** (15 vs 30: 0.93 vs 0.88 Hit@1) and halves reranking cost.
   This is read as "not worse", not "better": the setting was chosen on the same
   questions. 15 is now the default (`SearchOptions.candidate_k`).

## 2. 3×3 language matrix (parallel documents, search restricted to one document language)

Full pipeline (E), Hit@5 / MRR@10, rows = question language, columns = document language:

| | en docs | fr docs | zh docs |
|---|---|---|---|
| en question | 1.00 / 0.90 | 0.89 / 0.82 | 0.86 / 0.87 |
| fr question | 1.00 / 0.94 | 0.94 / 0.91 | 1.00 / 0.88 |
| zh question | 1.00 / 0.80 | 0.89 / 0.80 | 1.00 / 0.95 |

Dense-only (A) is markedly weaker on French documents (Hit@5 0.61–0.72 down the fr column) —
the reranker closes most of that gap. Cells have 14–18 cases, so single-cell differences are noisy.

## 3. Answers: refusal and citations (run `20261214_232813_v2-answers`, full pipeline)

| | count |
|---|---|
| Answered, i.e. not refused (answerable) | 96 of 99 |
| Refused correctly (unanswerable) | 24 of 24 |
| Wrongly refused (answerable) | 3 of 99 (3.0%) |
| Answers given to unanswerable questions | 0 |

**What this run does not show** (section 0 does): whether the 96 answers are correct or fully supported by their sources.
The run only checks refusals and citation targets. The 24 unanswerable cases are 8 items in three languages. This run used 30 candidates
and the index without contextual headers, not the current defaults.

Evidence citation precision (share of `[n]` citations that point to a gold-evidence chunk): **0.84**
(en 0.89 / zh 0.84 / fr 0.80), interval 0.76–0.91. One of the 96 answers has no citation and is not
counted in it. The three wrong refusals are the three language versions of the
same item, analysed below.

## 4. Error analysis → fix: contextual chunk headers

**Failure.** *"According to UNESCO's Recommendation on the Ethics of Artificial Intelligence, what
two legal principles must be respected in the use of data?"* failed in all three languages
(Hit@10 = 0). The question names the document, and the only chunks containing that title are
the cover, preface and table of contents (pages 1–7), so they won the retrieval; the answer
("International law and national sovereignty…") is on page 23, in a chunk that never mentions the
title. With only front matter as evidence the model correctly declined to answer — the refusal
logic worked, retrieval did not. (Ironically the document name was added to the questions during
review to make them self-contained, which is also how real users ask.)

**Fix.** Contextual chunk headers: at indexing time every chunk is embedded, lexically indexed and
reranked as `[Document: <title>]\n<chunk text>`; the stored and cited text is unchanged. Indexed
into a separate knowledge base (`atlas-corpus-ctx`) and evaluated on the same dataset.

Results (run `20261214_234506_v2-ctx` vs the same configurations in `20261214_224425_v2`):

| Configuration | Hit@1 | Hit@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| A — dense only | 0.51 → **0.66** | 0.81 → **0.90** | 0.64 → **0.76** | 0.65 → **0.74** |
| D — hybrid + translation | 0.65 → **0.76** | 0.91 → **0.96** | 0.75 → **0.85** | 0.72 → **0.83** |
| E — full (30 candidates) | 0.88 → **0.91** | 0.95 → **0.99** | 0.91 → **0.94** | 0.87 → **0.89** |

Per case (MRR@10, full pipeline): 9 better, 86 unchanged, 4 worse. Dense-only: 35 better, 54
unchanged, 10 worse. In the 3×3 matrix the full pipeline now reaches Hit@5 ≥ 0.93 in every cell
(French-document column 0.89 / 0.94 / 0.89 → 0.94 in all three cells).

- **The target failure is fixed in 2 of 3 languages**: the English and French versions of the UNESCO
  question now retrieve page 23 at rank 1; the Chinese version still fails (cover-page chunks of the
  Chinese edition still win), so the fix is not complete.
- **Regressions exist and are reported**: with the full pipeline, two items drop from rank 1–2 to rank
  2–4 (IPCC "enablers of climate action", French climate-law domestic flights). With dense only, the
  largest drops are the two Chinese climate white-paper items (q0024, q0025) and one EU AI Act item
  (q0019). A hypothesis to test: in long single-topic files every chunk now carries the same header,
  which makes neighbouring chunks look more alike.
- **The gain depends on the pipeline**: conclusive for dense-only (MRR +0.12) and hybrid + translation
  (+0.10), but not for the full pipeline (+0.03, interval −0.02 to +0.09), see section 7.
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

Reranking dominates retrieval cost (≈ 12 k tokens per query at 30 candidates, ≈ ¥0.006 per query);
embeddings cost ≈ ¥0.00001 per query. LLM calls (query translation and answer) are **not included**:
their prices were not configured, so the cost of a full answer is higher.

## 7. How sure are we? Paired comparisons

Difference between two configurations on the same cases, with a 95% bootstrap interval that resamples
whole items (10,000 replicates). A difference is supported when the interval excludes 0. Reproduce with
`uv run python -m scripts.compare_runs <run>:<experiment> <run>:<experiment> --metric recall@1`
(no API calls).

| Comparison | Metric | Difference | 95% interval | Reading |
|---|---|---|---|---|
| C − A, cross-lingual cases | MRR@10 | −0.41 | −0.52 to −0.29 | supported |
| D − C, cross-lingual cases | MRR@10 | +0.45 | +0.32 to +0.58 | supported |
| D − A, cross-lingual cases | MRR@10 | +0.04 | −0.09 to +0.18 | not conclusive |
| D − A | Hit@1 | +0.14 | +0.01 to +0.27 | supported, narrowly |
| E − D (reranker) | Hit@1 | +0.23 | +0.10 to +0.37 | supported |
| E − A (full pipeline vs dense) | Hit@1 | +0.37 | +0.21 to +0.54 | supported |
| F − E (15 vs 30 candidates) | Hit@1 | +0.05 | +0.01 to +0.10 | exploratory: chosen on this set |
| Headers, dense only | MRR@10 | +0.12 | +0.01 to +0.23 | supported, narrowly |
| Headers, hybrid + translation | MRR@10 | +0.10 | +0.04 to +0.18 | supported |
| Headers, full pipeline | MRR@10 | +0.03 | −0.02 to +0.09 | not conclusive |

Cross-lingual cases: 34, from 19 items. There is no held-out set and no correction for multiple
comparisons, so only the large effects should be relied on.
