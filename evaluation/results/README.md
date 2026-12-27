# Evaluation runs

| Run | Knowledge base | What | Status |
|---|---|---|---|
| `20261214_221305_v1` | atlas-corpus | first full run | **superseded**: nDCG could exceed 1 and per-configuration latency was distorted by shared caches (fixed in T040) |
| `20261214_224425_v2` | atlas-corpus | 6 retrieval configurations + 3×3 matrix (answer part invalid: the reranker account ran out of credit mid-run) | baseline |
| `20261214_232813_v2-answers` | atlas-corpus | answers / refusal / citations, full pipeline | baseline |
| `20261214_234506_v2-ctx` | atlas-corpus-ctx | contextual chunk headers: configurations A, D, E + matrix | experiment |
| `20261227_202913_v3-default` | atlas-corpus-ctx | 6 retrieval configurations + matrix + answers + LLM judge, default settings | **current** |

Each run folder: `config.json`, `report.md`, `summary.json`, per-case `records_*.jsonl`, charts.
Write-up: [`../../docs/experiments.md`](../../docs/experiments.md).
