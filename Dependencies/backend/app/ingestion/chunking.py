"""Token-based chunking of page texts with sentence-level overlap."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from tokenizers import Tokenizer

from app.ingestion.language import detect_language_with_confidence
from app.ingestion.tokenizer import count_tokens

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_BOUNDARY = re.compile(
    r"""
    (?:
        [.!?]+["'”’)\]]*(?=\s|\Z)
        |
        [。！？]+["'”’」』）\]]*
    )
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class PageText:
    """Text of a single page, numbered from 1."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ChunkDraft:
    """A chunk produced by chunking, before persistence."""

    chunk_index: int
    page_number: int
    content: str
    token_count: int
    language: str | None = None


@dataclass(frozen=True)
class _Sentence:
    page_number: int
    text: str
    token_count: int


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


def _non_whitespace_length(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def _join_sentences(sentences: list[str]) -> str:
    if not sentences:
        return ""
    result = sentences[0]
    for previous, current in zip(sentences, sentences[1:], strict=False):
        if _is_cjk(previous[-1]) and _is_cjk(current[0]):
            result += current
        else:
            result += " " + current
    return result


def _split_paragraph_sentences(paragraph: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(paragraph):
        end = match.end()
        sentence = paragraph[start:end].strip()
        if sentence:
            sentences.append(sentence)
        start = end
    remainder = paragraph[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences on terminal punctuation and blank lines."""
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        sentences.extend(_split_paragraph_sentences(paragraph))
    return sentences


def _hard_split_sentence(text: str, tokenizer: Tokenizer, max_tokens: int) -> list[str]:
    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    pieces: list[str] = []
    for start_index in range(0, len(offsets), max_tokens):
        window = offsets[start_index : start_index + max_tokens]
        if not window:
            continue
        piece = text[window[0][0] : window[-1][1]].strip()
        if piece:
            pieces.append(piece)
    return pieces


def _fits(
    sentences: list[_Sentence], candidate: _Sentence, tokenizer: Tokenizer, limit: int
) -> bool:
    texts = [sentence.text for sentence in sentences] + [candidate.text]
    return count_tokens(tokenizer, _join_sentences(texts)) <= limit


def _pick_overlap(
    sentences: list[_Sentence], tokenizer: Tokenizer, overlap_tokens: int
) -> list[_Sentence]:
    if overlap_tokens <= 0:
        return []
    selected: list[_Sentence] = []
    for sentence in reversed(sentences):
        candidate = [sentence, *selected]
        texts = [item.text for item in candidate]
        if count_tokens(tokenizer, _join_sentences(texts)) <= overlap_tokens:
            selected = candidate
        else:
            break
    return selected


def chunk_pages(
    pages: list[PageText],
    tokenizer: Tokenizer,
    max_tokens: int = 400,
    overlap_tokens: int = 60,
    split_on_language_change: bool = True,
    min_switch_chars: int = 40,
    min_switch_confidence: float = 0.7,
    detector: Callable[[str], tuple[str, float]] | None = None,
) -> list[ChunkDraft]:
    """Pack page sentences into chunks of at most max_tokens with sentence overlap.

    When split_on_language_change is enabled, chunks are also closed at language
    switches detected on paragraph boundaries.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be non-negative")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    if split_on_language_change and detector is None:
        detector = detect_language_with_confidence

    chunks: list[ChunkDraft] = []
    current: list[_Sentence] = []
    current_language: str | None = None

    def flush() -> None:
        if not current:
            return
        content = _join_sentences([sentence.text for sentence in current])
        chunks.append(
            ChunkDraft(
                chunk_index=len(chunks),
                page_number=current[0].page_number,
                content=content,
                token_count=count_tokens(tokenizer, content),
                language=current_language if split_on_language_change else None,
            )
        )
        current.clear()

    def append_sentence(sentence: _Sentence, sentence_language: str | None) -> None:
        if sentence.token_count > max_tokens:
            flush()
            for piece in _hard_split_sentence(sentence.text, tokenizer, max_tokens):
                chunks.append(
                    ChunkDraft(
                        chunk_index=len(chunks),
                        page_number=sentence.page_number,
                        content=piece,
                        token_count=count_tokens(tokenizer, piece),
                        language=sentence_language if split_on_language_change else None,
                    )
                )
            return
        if current and not _fits(current, sentence, tokenizer, max_tokens):
            previous = list(current)
            flush()
            overlap = _pick_overlap(previous, tokenizer, overlap_tokens)
            while overlap and not _fits(overlap, sentence, tokenizer, max_tokens):
                overlap = overlap[1:]
            current.extend(overlap)
        current.append(sentence)

    for page in pages:
        if not split_on_language_change:
            for text in split_sentences(page.text):
                tokens = count_tokens(tokenizer, text)
                sentence = _Sentence(
                    page_number=page.page_number, text=text, token_count=tokens
                )
                append_sentence(sentence, None)
            continue

        assert detector is not None
        for paragraph in _PARAGRAPH_SPLIT.split(page.text):
            paragraph_language = current_language
            if _non_whitespace_length(paragraph) >= min_switch_chars:
                detected_language, confidence = detector(paragraph)
                if detected_language != "und" and confidence >= min_switch_confidence:
                    if current_language is not None and detected_language != current_language:
                        flush()
                    current_language = detected_language
                    paragraph_language = detected_language
            for text in _split_paragraph_sentences(paragraph):
                tokens = count_tokens(tokenizer, text)
                sentence = _Sentence(
                    page_number=page.page_number, text=text, token_count=tokens
                )
                append_sentence(sentence, paragraph_language)
    flush()
    return chunks
