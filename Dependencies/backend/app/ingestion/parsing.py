"""Document parsing and text cleaning for PDF, TXT and Markdown files."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.ingestion.chunking import PageText

MAX_FILE_BYTES = 50 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class ParsingError(Exception):
    """Raised when a document cannot be parsed."""


class UnsupportedFileTypeError(ParsingError):
    """Raised when the file extension is not supported."""


class FileTooLargeError(ParsingError):
    """Raised when the input exceeds the maximum allowed size."""


class EmptyDocumentError(ParsingError):
    """Raised when a document contains no extractable text."""


@dataclass(frozen=True)
class ParsedDocument:
    """Parsed pages together with the original page count."""

    pages: list[PageText]
    page_count: int


_HYPHEN_BREAK = re.compile(r"([^\W\d_])-\n([^\W\d_])")
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_PAGE_NUMBER_LINE = re.compile(
    r"(?:\d+|[-–—]\s*\d+\s*[-–—]|page\s+\d+(?:\s+of\s+\d+)?|第\s*\d+\s*页)",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3000 <= code <= 0x303F  # CJK symbols and punctuation
        or 0x3040 <= code <= 0x30FF  # Hiragana and Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul syllables
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility ideographs
        or 0xFF00 <= code <= 0xFFEF  # Halfwidth and fullwidth forms
    )


def _merge_hyphenated(match: re.Match[str]) -> str:
    first, second = match.group(1), match.group(2)
    if first.isalpha() and second.islower():
        return first + second
    return match.group(0)


def _join_paragraph_lines(lines: list[str]) -> str:
    merged = lines[0]
    for line in lines[1:]:
        if _is_cjk(merged[-1]) and _is_cjk(line[0]):
            merged += line
        else:
            merged += " " + line
    return merged


def clean_page_text(text: str) -> str:
    """Normalize and clean a single page's extracted text.

    Applies Unicode NFC normalization, removes control characters, joins
    hyphenated line breaks, joins intra-paragraph lines (CJK without a space,
    other scripts with a space), preserves paragraph breaks as ``\\n\\n``,
    collapses whitespace and drops standalone page-number lines.
    """
    normalized = unicodedata.normalize("NFC", text)
    filtered = "".join(
        char
        for char in normalized
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )
    filtered = filtered.replace("\t", " ")
    filtered = _HYPHEN_BREAK.sub(_merge_hyphenated, filtered)

    paragraphs: list[list[str]] = []
    current: list[str] = []
    for raw_line in filtered.split("\n"):
        line = _HORIZONTAL_SPACE.sub(" ", raw_line).strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = []
            continue
        if _PAGE_NUMBER_LINE.fullmatch(line):
            continue
        current.append(line)
    if current:
        paragraphs.append(current)

    return "\n\n".join(_join_paragraph_lines(lines) for lines in paragraphs).strip()


def _line_fingerprint(line: str) -> str:
    return _DIGITS.sub("", line).strip()


def remove_repeated_lines(pages: list[str], min_pages: int = 3, ratio: float = 0.5) -> list[str]:
    """Remove repeated header/footer lines from raw page texts.

    Only the first two and last two non-empty lines of each page are inspected.
    A line's fingerprint is its text with digits removed. When the document has
    at least ``min_pages`` pages and a fingerprint appears in the boundary
    region of at least ``ratio`` of the pages, matching boundary lines are
    removed from every page. Lines with the same text in the middle of a page
    are kept.

    This must run on raw page text before :func:`clean_page_text`, because
    cleaning merges line breaks and would hide the boundary lines.
    """
    if len(pages) < min_pages:
        return list(pages)

    boundary_indices: list[set[int]] = []
    fingerprint_counts: Counter[str] = Counter()
    for page in pages:
        lines = page.split("\n")
        nonempty = [index for index, line in enumerate(lines) if line.strip()]
        boundary = set(nonempty[:2] + nonempty[-2:])
        boundary_indices.append(boundary)
        fingerprints = {_line_fingerprint(lines[index]) for index in boundary}
        fingerprint_counts.update(fingerprints)

    threshold = ratio * len(pages)
    repeated = {fp for fp, count in fingerprint_counts.items() if count >= threshold}
    if not repeated:
        return list(pages)

    cleaned_pages: list[str] = []
    for page, boundary in zip(pages, boundary_indices, strict=True):
        lines = page.split("\n")
        kept = [
            line
            for index, line in enumerate(lines)
            if index not in boundary or _line_fingerprint(line) not in repeated
        ]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def file_sha256(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _import_pymupdf():
    try:
        import pymupdf
    except ImportError:  # pragma: no cover - fallback for older PyMuPDF layouts
        import fitz as pymupdf
    return pymupdf


def _extract_pdf_pages(data: bytes) -> list[str]:
    pymupdf = _import_pymupdf()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ParsingError(f"Failed to open PDF: {exc}") from exc
    try:
        if getattr(doc, "needs_pass", False):
            raise ParsingError("Failed to open PDF: encrypted document")
        return [page.get_text("text") for page in doc]
    except ParsingError:
        raise
    except Exception as exc:
        raise ParsingError(f"Failed to read PDF: {exc}") from exc
    finally:
        doc.close()


def _extract_text_pages(data: bytes) -> list[str]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
    return text.split("\f")


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    """Parse a PDF, TXT or Markdown document from raw bytes.

    Repeated headers/footers are removed from raw extracted pages before
    :func:`clean_page_text` runs, because cleaning merges line breaks. Empty
    pages after cleaning are skipped but still counted in ``page_count``.
    """
    if len(data) > MAX_FILE_BYTES:
        raise FileTooLargeError(f"File exceeds maximum size of {MAX_FILE_BYTES} bytes")
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file type: {filename}")

    if extension == ".pdf":
        raw_pages = _extract_pdf_pages(data)
    else:
        raw_pages = _extract_text_pages(data)

    deduplicated = remove_repeated_lines(raw_pages)
    pages: list[PageText] = []
    for page_number, raw_page in enumerate(deduplicated, start=1):
        cleaned = clean_page_text(raw_page)
        if cleaned:
            pages.append(PageText(page_number=page_number, text=cleaned))
    if not pages:
        raise EmptyDocumentError("Document contains no extractable text")
    return ParsedDocument(pages=pages, page_count=len(raw_pages))
