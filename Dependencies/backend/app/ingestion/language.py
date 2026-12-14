"""Language detection helpers built on lingua."""

from collections.abc import Iterable
from functools import lru_cache

from lingua import IsoCode639_1, Language, LanguageDetector, LanguageDetectorBuilder

_DETECTOR: LanguageDetector | None = None


def _get_detector() -> LanguageDetector:
    """Lazily build the global language detector once."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = LanguageDetectorBuilder.from_all_languages().build()
    return _DETECTOR


def _non_whitespace_length(text: str) -> int:
    return sum(1 for char in text if not char.isspace())


def detect_language_with_confidence(text: str) -> tuple[str, float]:
    """Detect a language with its highest confidence, or ("und", 0.0) if unknown."""
    if not text.strip():
        return "und", 0.0
    detector = _get_detector()
    language: Language | None = detector.detect_language_of(text)
    if language is None:
        return "und", 0.0
    confidence = float(detector.compute_language_confidence(text, language))
    return language.iso_code_639_1.name.lower(), confidence


def detect_language(
    text: str,
    fallback: str = "und",
    min_chars: int = 20,
    min_confidence: float = 0.5,
) -> str:
    """Detect a lowercase ISO 639-1 language code, with length/confidence fallback."""
    if _non_whitespace_length(text) < min_chars:
        return fallback
    language, confidence = detect_language_with_confidence(text)
    if language == "und" or confidence < min_confidence:
        return fallback
    return language


def detect_document_languages(texts: list[str], min_share: float = 0.1) -> list[str]:
    """Return document languages by character-weighted share in descending order."""
    weights: dict[str, int] = {}
    for text in texts:
        language = detect_language(text)
        if language == "und":
            continue
        weight = _non_whitespace_length(text)
        if weight == 0:
            continue
        weights[language] = weights.get(language, 0) + weight
    total = sum(weights.values())
    if total == 0:
        return []
    ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    return [language for language, weight in ranked if weight / total >= min_share]


def _resolve_language(code: str) -> Language | None:
    """Resolve an ISO 639-1 code to a lingua Language, or None if unsupported."""
    try:
        iso_code = IsoCode639_1.from_str(code.upper())
        return Language.from_iso_code_639_1(iso_code)
    except ValueError:
        return None


@lru_cache(maxsize=64)
def _detector_for_codes(codes: frozenset[str]) -> LanguageDetector:
    """Build and cache a detector restricted to the given recognized ISO 639-1 codes."""
    languages = [
        language
        for code in sorted(codes)
        if (language := _resolve_language(code)) is not None
    ]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def detect_language_among(
    text: str,
    candidates: Iterable[str],
    min_confidence: float = 0.5,
) -> tuple[str, float]:
    """Detect a language restricted to ISO 639-1 candidates, ignoring unknown codes."""
    recognized: set[str] = set()
    for candidate in candidates:
        code = str(candidate).strip().lower()
        if code and _resolve_language(code) is not None:
            recognized.add(code)
    if not recognized:
        return "und", 0.0
    if len(recognized) == 1:
        return next(iter(recognized)), 1.0
    if not text.strip():
        return "und", 0.0
    detector = _detector_for_codes(frozenset(recognized))
    language: Language | None = detector.detect_language_of(text)
    if language is None:
        return "und", 0.0
    confidence = float(detector.compute_language_confidence(text, language))
    if confidence < min_confidence:
        return "und", confidence
    return language.iso_code_639_1.name.lower(), confidence
