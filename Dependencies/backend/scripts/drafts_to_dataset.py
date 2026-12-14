"""Convert a human-reviewed draft CSV into a validated EvalCase JSONL dataset.

Usage (from backend/):
    python -m scripts.drafts_to_dataset <reviewed.csv>
        [--out ../../evaluation/datasets/atlas_v1.jsonl] [--corpus ../../corpus]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from app.evaluation.dataset import (
    EvalCase,
    Evidence,
    evidence_languages,
    load_dataset,
    locate_quote_pages,
    validate_against_corpus,
)
from app.ingestion.parsing import parse_document

KEEP_VALUES = {"y", "yes", "1", "\u662f"}
TRUE_VALUES = {"true", "1", "y", "yes"}
FALSE_VALUES = {"false", "0", "n", "no"}
EVIDENCE_SLOTS = (1, 2, 3)


def is_kept(value: str | None) -> bool:
    """Return whether a review keep flag selects the row."""
    return (value or "").strip().lower() in KEEP_VALUES


def parse_answerable(value: str | None) -> bool:
    """Parse the answerable flag accepted by the review CSV."""
    normalized = (value or "").strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"invalid answerable value: {value!r}")


def parse_draft_rows(stream: TextIO) -> list[dict[str, str]]:
    """Read draft CSV rows from a text stream, tolerating a leading UTF-8 BOM."""
    content = stream.read()
    if content.startswith("\ufeff"):
        content = content[1:]
    reader = csv.DictReader(io.StringIO(content))
    rows: list[dict[str, str]] = []
    for raw in reader:
        cleaned: dict[str, str] = {}
        for key, value in raw.items():
            if key is None:
                continue
            cleaned[key.strip()] = "" if value is None else value
        rows.append(cleaned)
    return rows


def _parse_page(value: str | None) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"invalid evidence page: {value!r}") from exc


def parse_evidence_columns(row: Mapping[str, str]) -> list[Evidence]:
    """Read ev1..ev3 columns, ignoring completely empty slots."""
    evidence: list[Evidence] = []
    for slot in EVIDENCE_SLOTS:
        file_value = (row.get(f"ev{slot}_file") or "").strip()
        page_value = (row.get(f"ev{slot}_page") or "").strip()
        quote_value = (row.get(f"ev{slot}_quote") or "").strip()
        if not file_value and not page_value and not quote_value:
            continue
        evidence.append(
            Evidence(
                file=file_value,
                page=_parse_page(page_value),
                quote=quote_value,
            )
        )
    return evidence


def row_to_case(row: Mapping[str, str]) -> EvalCase | None:
    """Convert one reviewed CSV row into an EvalCase, or None when not kept."""
    if not is_kept(row.get("keep")):
        return None
    case_id = (row.get("id") or "").strip()
    if not case_id:
        raise ValueError("missing case id")
    item_id = (row.get("item_id") or "").strip()
    reference_answer = (row.get("reference_answer") or "").strip()
    parallel_group = (row.get("parallel_group") or "").strip()
    notes = (row.get("notes") or "").strip()
    return EvalCase(
        id=case_id,
        item_id=item_id or None,
        question=(row.get("question") or "").strip(),
        question_language=(row.get("question_language") or "").strip(),
        answerable=parse_answerable(row.get("answerable")),
        reference_answer=reference_answer or None,
        evidence=parse_evidence_columns(row),
        parallel_group=parallel_group or None,
        notes=notes or None,
    )


def rows_to_cases(rows: Sequence[Mapping[str, str]]) -> list[EvalCase]:
    """Convert reviewed CSV rows to EvalCases, keeping only selected rows."""
    cases: list[EvalCase] = []
    for row in rows:
        case = row_to_case(row)
        if case is not None:
            cases.append(case)
    return cases


def build_cases(
    rows: Sequence[Mapping[str, str]],
) -> tuple[list[EvalCase], list[str]]:
    """Convert rows to EvalCases, collecting per-row conversion problems."""
    cases: list[EvalCase] = []
    problems: list[str] = []
    for position, row in enumerate(rows, start=1):
        try:
            case = row_to_case(row)
        except Exception as exc:
            row_id = (row.get("id") or "").strip() or f"row {position}"
            problems.append(f"{row_id}: {exc}")
            continue
        if case is not None:
            cases.append(case)
    return cases, problems


def cases_to_jsonl(cases: Sequence[EvalCase]) -> str:
    """Serialize EvalCases as JSON Lines without escaping non-ASCII text."""
    lines = [json.dumps(case.model_dump(), ensure_ascii=False) for case in cases]
    return "\n".join(lines) + ("\n" if lines else "")


@dataclass
class DatasetStats:
    """Aggregate counts printed after converting a reviewed CSV."""

    total: int
    by_question_language: dict[str, int]
    by_answerable: dict[str, int]
    by_parallel_group: dict[str, int]
    by_evidence_languages: dict[str, int]
    evidence_by_language: dict[str, int]


def summarize_dataset(cases: Sequence[EvalCase]) -> DatasetStats:
    """Compute summary counts for the converted evaluation cases."""
    by_language = Counter(case.question_language for case in cases)
    by_answerable = Counter("true" if case.answerable else "false" for case in cases)
    by_group = Counter(case.parallel_group or "(none)" for case in cases)
    language_sets: Counter[str] = Counter()
    evidence_language_counts: Counter[str] = Counter()
    for case in cases:
        languages = sorted(evidence_languages(case))
        language_sets["+".join(languages) if languages else "(none)"] += 1
        for language in languages:
            evidence_language_counts[language] += 1
    return DatasetStats(
        total=len(cases),
        by_question_language=dict(sorted(by_language.items())),
        by_answerable={
            "true": by_answerable.get("true", 0),
            "false": by_answerable.get("false", 0),
        },
        by_parallel_group=dict(sorted(by_group.items())),
        by_evidence_languages=dict(sorted(language_sets.items())),
        evidence_by_language=dict(sorted(evidence_language_counts.items())),
    )


def format_counts(counts: Mapping[str, int]) -> str:
    """Format a count mapping for printing."""
    if not counts:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in counts.items())


def print_dataset_stats(stats: DatasetStats) -> None:
    """Print the dataset summary statistics."""
    print("=== Dataset summary ===")
    print(f"Cases: {stats.total}")
    print(f"By question language: {format_counts(stats.by_question_language)}")
    print(f"By answerable: {format_counts(stats.by_answerable)}")
    print(f"By parallel group: {format_counts(stats.by_parallel_group)}")
    print(
        "Cases by evidence languages: "
        f"{format_counts(stats.by_evidence_languages)}"
    )


def build_page_texts(corpus_dir: Path) -> Callable[[str], dict[int, str]]:
    """Return a cached page-text loader implemented with parse_document."""
    cache: dict[str, dict[int, str]] = {}

    def page_texts(relative_file: str) -> dict[int, str]:
        normalized = relative_file.replace("\\", "/")
        if normalized not in cache:
            target = corpus_dir / normalized
            parsed = parse_document(target.read_bytes(), normalized)
            cache[normalized] = {
                page.page_number: page.text for page in parsed.pages
            }
        return cache[normalized]

    return page_texts


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CSV-to-dataset CLI."""
    parser = argparse.ArgumentParser(
        description="Convert a reviewed draft CSV into an EvalCase JSONL dataset."
    )
    parser.add_argument("csv_path", help="Path to the reviewed draft CSV")
    parser.add_argument(
        "--out",
        default="../../evaluation/datasets/atlas_v1.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--corpus",
        default="../../corpus",
        help="Corpus directory used to validate gold quotes",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    return build_parser().parse_args(argv)


def correct_evidence_pages(
    cases: Sequence[EvalCase], page_texts: Callable[[str], dict[int, str]]
) -> tuple[list[EvalCase], int]:
    """Set each evidence page to the page where its quote really is.

    Drafted pages are the page a chunk *starts* on, so a quote in the second half of a
    chunk is often annotated one page too early. Unreadable files are left unchanged.
    """
    cache: dict[str, dict[int, str]] = {}
    corrected = 0
    out: list[EvalCase] = []
    for case in cases:
        evidence = []
        for item in case.evidence:
            try:
                pages = cache.setdefault(item.file, page_texts(item.file))
            except Exception:
                evidence.append(item)
                continue
            found = locate_quote_pages(item.quote, pages)
            if found and item.page not in found:
                item = item.model_copy(update={"page": found[0]})
                corrected += 1
            evidence.append(item)
        out.append(case.model_copy(update={"evidence": evidence}))
    return out, corrected


def run(args: argparse.Namespace) -> int:
    """Convert the reviewed CSV, validate against the corpus and return exit code."""
    csv_path = Path(args.csv_path)
    if not csv_path.is_file():
        print(f"ERROR: CSV file not found: {csv_path}")
        return 1
    text = csv_path.read_text(encoding="utf-8-sig")
    rows = parse_draft_rows(io.StringIO(text))
    cases, problems = build_cases(rows)
    corpus_dir = Path(args.corpus).resolve()
    cases, corrected = correct_evidence_pages(cases, build_page_texts(corpus_dir))
    if corrected:
        print(f"Corrected {corrected} evidence page number(s) to where the quote actually is")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cases_to_jsonl(cases), encoding="utf-8")
    print(f"Wrote {len(cases)} case(s) to {out_path}")

    loaded: list[EvalCase] = []
    try:
        loaded = load_dataset(out_path)
    except ValueError as exc:
        problems.append(str(exc))

    problems.extend(
        validate_against_corpus(loaded, corpus_dir, build_page_texts(corpus_dir))
    )
    if problems:
        print(f"Problems ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("Validation: all checks passed")
    print_dataset_stats(summarize_dataset(loaded))
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m scripts.drafts_to_dataset`."""
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
