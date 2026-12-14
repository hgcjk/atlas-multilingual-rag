"""Contextual chunk headers prepended to chunk text for indexing and reranking."""

from __future__ import annotations

from pathlib import PurePosixPath

MAX_HEADER_LENGTH = 200


def _fallback_source(filename: str) -> str:
    """Derive a human-readable source name from a file path when no title is given."""
    name = PurePosixPath(filename.replace("\\", "/")).stem
    return name.replace("_", " ").strip()


def build_context_header(title: str | None, filename: str, language: str) -> str:
    """Build a compact document context header such as ``[Document: <title>]``."""
    del language  # Reserved for future section-level context.
    source = title.strip() if title else ""
    if not source:
        source = _fallback_source(filename)
    header = f"[Document: {source}]".strip()
    if len(header) > MAX_HEADER_LENGTH:
        header = header[: MAX_HEADER_LENGTH - 1].rstrip() + "…"
    return header


def with_header(header: str | None, content: str) -> str:
    """Prepend the context header to chunk content when a header is present."""
    if not header:
        return content
    return f"{header}\n{content}"
