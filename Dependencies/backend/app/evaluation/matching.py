"""Text normalization and gold evidence matching for retrieval hits."""

from __future__ import annotations

import re
import unicodedata

from app.evaluation.dataset import Evidence

_TRANSLATION = str.maketrans(
    {
        "\u2018": "",
        "\u2019": "",
        "\u201c": "",
        "\u201d": "",
        "\u00ab": "",
        "\u00bb": "",
        "\u2013": "-",
        "\u2014": "-",
        "\u2010": "-",
    }
)
_WHITESPACE = re.compile(r"\s+")
_PARTIAL_MIN_LENGTH = 40
_PARTIAL_EDGE_LENGTH = 30


def normalize_text(text: str) -> str:
    """Normalize text for quote matching across languages and formatting.

    Applies NFKC, lowercases, drops quote characters, unifies dashes to ``-``
    and removes all whitespace characters.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = normalized.translate(_TRANSLATION)
    return _WHITESPACE.sub("", normalized)


def _normalize_filename(filename: str) -> str:
    return filename.replace("\\", "/")


def chunk_matches_evidence(chunk_filename: str, chunk_content: str, evidence: Evidence) -> bool:
    """Return whether a retrieved chunk matches a gold evidence item.

    The filename must match (after normalizing path separators). Page numbers
    are ignored. The normalized quote must be a substring of the normalized
    chunk, or, when the quote is at least 40 normalized characters long, its
    first 30 or last 30 characters must appear in the chunk (allowing a quote
    split across two adjacent chunks).
    """
    if _normalize_filename(chunk_filename) != _normalize_filename(evidence.file):
        return False

    normalized_quote = normalize_text(evidence.quote)
    if not normalized_quote:
        return False
    normalized_chunk = normalize_text(chunk_content)
    if normalized_quote in normalized_chunk:
        return True
    if len(normalized_quote) >= _PARTIAL_MIN_LENGTH:
        edge = _PARTIAL_EDGE_LENGTH
        if normalized_quote[:edge] in normalized_chunk or normalized_quote[-edge:] in (
            normalized_chunk
        ):
            return True
    return False


def relevance_labels(
    hits: list[tuple[str, str]],
    evidence: list[Evidence],
) -> list[bool]:
    """Label each ``(filename, content)`` hit as relevant or not."""
    return [
        any(chunk_matches_evidence(filename, content, item) for item in evidence)
        for filename, content in hits
    ]
