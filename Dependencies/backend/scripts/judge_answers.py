"""Grade the answers of an evaluation run with an independent LLM, then check it by hand.

From backend/:
    python -m scripts.judge_answers --check                 one tiny call: key and model work?
    python -m scripts.judge_answers --run latest            grade (one call per answer)
    python -m scripts.judge_answers --run latest --agreement
                                                            compare with human_review.csv, no calls

Writes into the run folder: records_judge.jsonl, judge.json, human_review.csv (to be filled in by
a person; the judge's verdicts are left out of it on purpose).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db.session import get_sessionmaker
from app.evaluation.dataset import load_dataset
from app.evaluation.judge import (
    Judge,
    agreement,
    build_messages,
    dump_jsonl,
    pick_review_sample,
    summarize_verdicts,
)
from app.models.tables import Chunk
from app.providers.cloud import ProviderError, _HTTPClient
from scripts.run_eval import degraded_cases

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "evaluation" / "results"
DATASET = ROOT / "evaluation" / "datasets" / "atlas_v1.jsonl"
REVIEW_COLUMNS = (
    "case_id", "my_correctness", "my_support", "my_notes",
    "question", "reference_answer", "answer", "cited_passages",
)
ALLOWED = {
    "correctness": {"correct", "partial", "incorrect"},
    "support": {"full", "partial", "none"},
}


def build_judge(settings: Settings) -> Judge:
    """Build the judge client; falls back to the embedding service's base URL and key."""
    base = settings.judge_api_base or settings.embedding_api_base
    key = settings.judge_api_key or settings.embedding_api_key
    if not key:
        raise ValueError("no judge API key: set JUDGE_API_KEY or EMBEDDING_API_KEY in .env")
    if settings.judge_model == settings.llm_model:
        raise ValueError("the judge must not be the model that wrote the answers")
    http = _HTTPClient(
        base, key, settings.provider_timeout, settings.provider_max_retries,
        settings.provider_backoff_base,
    )
    return Judge(http, settings.judge_model, send_thinking_flag="dashscope" in base)


def resolve_run(value: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Return a run folder; ``latest`` is the newest one that contains answers."""
    if value != "latest":
        folder = results_dir / value
        if not (folder / "records_answers.jsonl").is_file():
            raise ValueError(f"no answers in {folder}")
        return folder
    runs = sorted(
        path.parent
        for path in results_dir.glob("*/records_answers.jsonl")
        if path.stat().st_size > 0
    )
    if not runs:
        raise ValueError("no run with answers found")
    return runs[-1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def load_chunk_texts(chunk_ids: Sequence[str]) -> dict[str, str]:
    """Read the full text of the cited chunks (records only keep a short snippet)."""
    with get_sessionmaker()() as session:
        rows = session.execute(
            select(Chunk.id, Chunk.content).where(Chunk.id.in_([UUID(i) for i in chunk_ids]))
        ).all()
    return {str(chunk_id): content for chunk_id, content in rows}


def write_review(path: Path, sample: Sequence[dict[str, Any]]) -> None:
    """Write the sheet for the human reviewer (utf-8-sig so that Excel shows accents)."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample)


def read_review(path: Path) -> dict[str, dict[str, str]]:
    """Read the filled-in sheet; blank rows are skipped, unknown labels are an error."""
    labels: dict[str, dict[str, str]] = {}
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel on a Chinese Windows may save the sheet back in the local code page.
        text = raw.decode("gb18030")
    delimiter = ";" if text.split("\n", 1)[0].count(";") >= 5 else ","
    for row in csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter):
        found = {}
        for key, allowed in ALLOWED.items():
            value = (row.get(f"my_{key}") or "").strip().lower()
            if value and value not in allowed:
                raise ValueError(
                    f"{row['case_id']}: {value!r} is not one of {', '.join(sorted(allowed))}"
                )
            if value:
                found[key] = value
        if found:
            labels[row["case_id"]] = found
    return labels


async def check(settings: Settings) -> int:
    """Make one tiny call so that a missing key or balance shows up before the paid run."""
    judge = build_judge(settings)
    messages = [
        {"role": "system", "content": "Return JSON only."},
        {
            "role": "user",
            "content": 'Return {"correctness": "correct", "support": "full", "reason": "ok"}',
        },
    ]
    await judge.grade(messages)
    print(f"PASS judge: {judge.model} at {judge.http.api_base}")
    return 0


async def grade_run(args: argparse.Namespace, settings: Settings) -> int:
    folder = resolve_run(args.run)
    if (folder / "judge.json").is_file() and not args.force:
        print(f"{folder.name} is already graded; add --force to pay for it again.")
        return 1
    records = read_jsonl(folder / "records_answers.jsonl")
    failed = degraded_cases(records)
    if failed:
        print(f"ERROR: {len(failed)} answers of {folder.name} failed or skipped a step, e.g.")
        print(f"  {failed[0]}\nRerun the answers first.")
        return 1
    cases = {case.id: case for case in load_dataset(DATASET)}
    todo = [r for r in records if r["answerable"] and r["answered"]]
    if not todo:
        print(f"ERROR: {folder.name} contains no answer to grade; check its report.md.")
        return 1
    texts = load_chunk_texts(
        sorted({c["chunk_id"] for r in todo for c in r["citations"]})
    )
    missing = {c["chunk_id"] for r in todo for c in r["citations"]} - set(texts)
    if missing:
        print(f"ERROR: {len(missing)} cited chunks are no longer in the database (re-indexed?).")
        return 1

    judge = build_judge(settings)
    print(f"Grading {len(todo)} answers of {folder.name} with {judge.model}")
    semaphore = asyncio.Semaphore(args.concurrency)
    done = 0

    async def grade(record: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        case = cases[record["case_id"]]
        passages = [(c["index"], texts[c["chunk_id"]]) for c in record["citations"]]
        async with semaphore:
            verdict, usage = await judge.grade(
                build_messages(case, record["answer"], passages)
            )
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"[judge] {done}/{len(todo)}", flush=True)
        return {
            "case_id": record["case_id"],
            "item_id": record["item_id"],
            "question_language": record["question_language"],
            **verdict.model_dump(),
            "usage": usage,
            "question": record["question"],
            "reference_answer": case.reference_answer or "",
            "answer": record["answer"],
            "cited_passages": "\n\n".join(f"[{index}] {text}" for index, text in passages),
        }

    graded = await asyncio.gather(*(grade(record) for record in todo))
    summary = {
        "judge_model": judge.model,
        "answer_model": settings.llm_model,
        **summarize_verdicts(graded, sum(bool(r["answerable"]) for r in records)),
        "usage": {
            key: sum(r["usage"][key] for r in graded) for key in ("input_tokens", "output_tokens")
        },
    }
    keep = ("case_id", "item_id", "question_language", "correctness", "support", "reason", "usage")
    (folder / "records_judge.jsonl").write_text(
        dump_jsonl([{key: record[key] for key in keep} for record in graded]), encoding="utf-8"
    )
    (folder / "judge.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    review = folder / "human_review.csv"
    if review.is_file():
        print("human_review.csv already exists and was left untouched.")
    else:
        write_review(review, pick_review_sample(graded, args.sample))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def compare_with_human(args: argparse.Namespace) -> int:
    folder = resolve_run(args.run)
    human = read_review(folder / "human_review.csv")
    result = agreement(human, read_jsonl(folder / "records_judge.jsonl"))
    summary = json.loads((folder / "judge.json").read_text("utf-8"))
    summary["human_agreement"] = result
    (folder / "judge.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="latest", help="run folder name, or latest")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--agreement", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sample", type=int, default=24, help="answers for human review")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.check:
            return asyncio.run(check(get_settings()))
        if args.agreement:
            return compare_with_human(args)
        return asyncio.run(grade_run(args, get_settings()))
    except (ProviderError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
