"""Evaluation dataset models, JSONL loading and corpus validation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

MIN_QUOTE_CHARS = 15


class Evidence(BaseModel):
    """A gold evidence span identified by corpus file and verbatim quote."""

    file: str
    page: int | None = None
    quote: str

    @field_validator("file")
    @classmethod
    def _validate_file(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("evidence file must not be empty")
        return stripped

    @field_validator("quote")
    @classmethod
    def _validate_quote(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < MIN_QUOTE_CHARS:
            raise ValueError(
                f"evidence quote must be at least {MIN_QUOTE_CHARS} characters after stripping"
            )
        return stripped


class EvalCase(BaseModel):
    """A single evaluation question with optional gold evidence."""

    id: str
    item_id: str | None = None
    question: str
    question_language: str
    answerable: bool = True
    reference_answer: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    parallel_group: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("case id must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_evidence_consistency(self) -> EvalCase:
        if self.answerable and not self.evidence:
            raise ValueError("answerable cases must contain at least one evidence item")
        if not self.answerable and self.evidence:
            raise ValueError("unanswerable cases must not contain evidence")
        return self


def load_dataset(path: Path) -> list[EvalCase]:
    """Parse a JSONL evaluation dataset, reporting errors with line numbers."""
    text = path.read_text(encoding="utf-8")
    cases: list[EvalCase] = []
    seen_ids: dict[str, int] = {}

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {line_number}: invalid JSON: {exc.msg}") from exc
        try:
            case = EvalCase.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"{path}: line {line_number}: invalid case: {exc}") from exc
        if case.id in seen_ids:
            raise ValueError(
                f"{path}: line {line_number}: duplicate id {case.id!r} "
                f"(first seen on line {seen_ids[case.id]})"
            )
        seen_ids[case.id] = line_number
        cases.append(case)

    return cases


def evidence_languages(case: EvalCase) -> set[str]:
    """Return the document languages inferred from evidence file directories."""
    languages: set[str] = set()
    for item in case.evidence:
        normalized = item.file.replace("\\", "/")
        parts = normalized.split("/")
        if len(parts) >= 2 and parts[0]:
            languages.add(parts[0])
    return languages


def locate_quote_pages(quote: str, pages: dict[int, str]) -> list[int]:
    """Pages containing the quote. Quotes that straddle a page break (a chunk can span
    pages) are located on the first of the two consecutive pages."""
    from app.evaluation.matching import normalize_text

    target = normalize_text(quote)
    if not target:
        return []
    normalized = {number: normalize_text(text) for number, text in sorted(pages.items())}
    found = [number for number, text in normalized.items() if target in text]
    if found:
        return found
    numbers = sorted(normalized)
    return [
        first
        for first, second in zip(numbers, numbers[1:], strict=False)
        if target in normalized[first] + normalized[second]
    ]


def validate_against_corpus(
    cases: list[EvalCase],
    corpus_dir: Path,
    page_texts: Callable[[str], dict[int, str]],
) -> list[str]:
    """Check gold quotes against corpus files and page texts without raising.

    Returns a list of human-readable problem strings describing missing files,
    quotes that cannot be found on any page, and quotes found on a different
    page than the annotated one.
    """
    problems: list[str] = []
    cached_pages: dict[str, dict[int, str]] = {}

    for case in cases:
        for item in case.evidence:
            relative_file = item.file.replace("\\", "/")
            target = corpus_dir / relative_file
            try:
                exists = target.exists()
            except OSError:
                exists = False
            if not exists:
                problems.append(f"{case.id}: file not found: {relative_file}")
                continue

            if relative_file not in cached_pages:
                try:
                    cached_pages[relative_file] = page_texts(relative_file)
                except Exception as exc:
                    problems.append(f"{case.id}: failed to read {relative_file}: {exc}")
                    continue
            pages = cached_pages[relative_file]

            found_pages = locate_quote_pages(item.quote, pages)
            if not found_pages:
                problems.append(
                    f"{case.id}: quote not found in any page of {relative_file}: {item.quote!r}"
                )
                continue
            if item.page is not None and item.page not in found_pages:
                actual = ", ".join(str(page) for page in found_pages)
                problems.append(
                    f"{case.id}: quote found on page(s) {actual} of {relative_file}, "
                    f"not on annotated page {item.page}"
                )

    return problems
