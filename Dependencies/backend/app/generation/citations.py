"""Citation parsing, validation and cleanup helpers."""

from __future__ import annotations

import re

from app.generation.models import Citation
from app.retrieval.models import SearchHit

_MAX_SNIPPET_CHARS = 240

_CITATION_GROUP = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_NUMBER = re.compile(r"\d+")


def _parse_group(match_text: str) -> list[int]:
    return [int(value) for value in _NUMBER.findall(match_text)]


def extract_citation_indices(text: str) -> list[int]:
    """Extract unique citation indices from forms like [1], [2][3], [1, 3] and [1,3]."""
    indices: set[int] = set()
    for match in _CITATION_GROUP.finditer(text):
        indices.update(_parse_group(match.group(1)))
    return sorted(indices)


def build_citations(text: str, hits: list[SearchHit]) -> list[Citation]:
    """Build citations for the valid indices referenced in the text; drop out-of-range ones."""
    citations: list[Citation] = []
    for index in extract_citation_indices(text):
        if 1 <= index <= len(hits):
            hit = hits[index - 1]
            citations.append(
                Citation(
                    index=index,
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    filename=hit.filename,
                    page_number=hit.page_number,
                    language=hit.language,
                    snippet=hit.content[:_MAX_SNIPPET_CHARS],
                )
            )
    return citations


def strip_invalid_citations(text: str, n_hits: int) -> str:
    """Remove out-of-range citation indices from text while keeping valid ones."""

    def _replace(match: re.Match[str]) -> str:
        numbers = _parse_group(match.group(1))
        if all(1 <= number <= n_hits for number in numbers):
            return match.group(0)
        valid = [str(number) for number in numbers if 1 <= number <= n_hits]
        if not valid:
            return ""
        return "[" + ", ".join(valid) + "]"

    return _CITATION_GROUP.sub(_replace, text)
