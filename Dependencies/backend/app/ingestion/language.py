"""Language detection helpers built on lingua."""

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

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
