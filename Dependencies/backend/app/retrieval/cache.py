"""In-process TTL cache with least-recently-used eviction."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

V = TypeVar("V")


class TTLCache(Generic[V]):
    """Thread-safe cache whose entries expire after a fixed TTL."""

    def __init__(
        self,
        maxsize: int = 512,
        ttl_seconds: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._maxsize = maxsize
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[Hashable, tuple[V, float]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [
            key for key, (_, expires_at) in self._entries.items() if expires_at <= now
        ]
        for key in expired:
            del self._entries[key]

    def get(self, key: Hashable) -> V | None:
        """Return the cached value for key, or None when missing or expired."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at <= self._clock():
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: Hashable, value: V) -> None:
        """Store value under key, refreshing TTL and evicting LRU entries."""
        with self._lock:
            if self._maxsize <= 0:
                return
            now = self._clock()
            self._purge_expired_locked(now)
            if key in self._entries:
                del self._entries[key]
            self._entries[key] = (value, now + self._ttl_seconds)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._entries)

    def clear(self) -> None:
        """Remove every entry from the cache."""
        with self._lock:
            self._entries.clear()
