# Evaluation

- `datasets/` - labelled test sets (JSONL), committed
- `drafts/` - LLM-drafted questions awaiting human review
- `results/` - experiment outputs (metrics, per-case results, charts, reports)

## Final run and answer grading

`Dependencies/run_final_eval.bat` evaluates retrieval, the language matrix and answers in **one** run on
`atlas-corpus-ctx` with the current default settings, then grades the answers with a judge from another
model family (`scripts/judge_answers.py`: correctness against the reference answer, support by the cited
passages). It checks the API keys and does a 3-case trial first, and stops if any call failed or fell back.

The judge is itself checked by a person: fill in `my_correctness` (`correct` / `partial` / `incorrect`)
and `my_support` (`full` / `partial` / `none`) in the run's `human_review.csv` (kept out of git, it contains
long source excerpts), then run
`uv run python -m scripts.judge_answers --run latest --agreement` from `Dependencies/backend`.
