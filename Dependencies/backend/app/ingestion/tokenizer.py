"""Loading and token counting for the BGE-M3 tokenizer."""

from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from app.core.config import get_settings

BACKEND_DIR = Path(__file__).resolve().parents[2]


@lru_cache
def _load_tokenizer_file(path: str) -> Tokenizer:
    """Load a tokenizer from an absolute path, cached per resolved path."""
    tokenizer_file = Path(path)
    if not tokenizer_file.is_file():
        raise FileNotFoundError(
            f"Tokenizer file not found: {tokenizer_file}. "
            "Please download BGE-M3's tokenizer.json to this location."
        )
    return Tokenizer.from_file(str(tokenizer_file))


def load_tokenizer(path: str | None = None) -> Tokenizer:
    """Return the cached BGE-M3 tokenizer, resolving relative paths from backend/."""
    raw_path = path if path is not None else get_settings().tokenizer_path
    tokenizer_file = Path(raw_path)
    if not tokenizer_file.is_absolute():
        tokenizer_file = BACKEND_DIR / tokenizer_file
    resolved = tokenizer_file.resolve()
    return _load_tokenizer_file(str(resolved))


def count_tokens(tokenizer: Tokenizer, text: str) -> int:
    """Count tokens in text, excluding special tokens."""
    return len(tokenizer.encode(text, add_special_tokens=False).ids)
