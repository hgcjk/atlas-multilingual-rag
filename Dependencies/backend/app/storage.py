"""Raw upload storage abstractions: local disk and in-memory implementations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

BACKEND_DIR = Path(__file__).resolve().parents[1]

_VALID_KEY = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_key(key: str) -> None:
    """Reject keys that could escape the storage root or contain path separators."""
    if not _VALID_KEY.fullmatch(key) or key in {".", ".."}:
        raise ValueError(f"Invalid file key: {key!r}")


class FileStore(Protocol):
    """Storage of original uploaded files, addressed by a flat key."""

    def save(self, key: str, data: bytes) -> None:
        """Persist ``data`` under ``key``."""
        ...

    def load(self, key: str) -> bytes:
        """Return the bytes stored under ``key``."""
        ...

    def delete(self, key: str) -> None:
        """Delete ``key`` if present; missing keys are ignored."""
        ...


class LocalFileStore:
    """FileStore that keeps files under a local root directory."""

    def __init__(self, root: str | Path) -> None:
        path = Path(root)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        self.root = path.resolve()

    def _path(self, key: str) -> Path:
        _validate_key(key)
        return self.root / key

    def save(self, key: str, data: bytes) -> None:
        """Write ``data`` to disk, creating the root directory on first save."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def load(self, key: str) -> bytes:
        """Read stored bytes from disk."""
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        """Remove a stored file; missing files are ignored."""
        self._path(key).unlink(missing_ok=True)


class InMemoryFileStore:
    """Dictionary-backed FileStore for offline tests."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}

    def save(self, key: str, data: bytes) -> None:
        """Store a copy of ``data`` under ``key`` in memory."""
        self._data[key] = bytes(data)

    def load(self, key: str) -> bytes:
        """Return the bytes stored under ``key``."""
        return self._data[key]

    def delete(self, key: str) -> None:
        """Remove ``key`` if present."""
        self._data.pop(key, None)
