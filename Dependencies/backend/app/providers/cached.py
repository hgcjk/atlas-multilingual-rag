"""Persistent embedding cache decorator backed by the ``embedding_cache`` table."""

import hashlib
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.tables import EmbeddingCacheEntry
from app.providers.base import EmbeddingProvider, EmbeddingResult

_LOOKUP_BATCH_SIZE = 1000


def _text_hash(text: str) -> str:
    """Return the sha256 hex digest used as the cache text key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedEmbeddingProvider(EmbeddingProvider):
    """Wrap an embedding provider with a persistent dense-vector cache."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        session_factory: Callable[[], Session],
        model_key: str,
    ) -> None:
        self.inner = inner
        self.session_factory = session_factory
        self.model_key = model_key
        self.hits = 0
        self.misses = 0

    @property
    def dimension(self) -> int:
        """Dense vector dimension reported by the wrapped provider."""
        return self.inner.dimension

    @property
    def supports_sparse(self) -> bool:
        """Whether the wrapped provider returns sparse vectors."""
        return self.inner.supports_sparse

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed document texts, reusing cached vectors for unchanged inputs."""
        if not texts:
            return []
        dimension = self.dimension
        hashes = [_text_hash(text) for text in texts]
        unique_hashes = list(dict.fromkeys(hashes))
        cached = self._load_cached(unique_hashes, dimension)

        results: list[EmbeddingResult | None] = [None] * len(texts)
        missing: dict[str, str] = {}
        for index, (text, text_hash) in enumerate(zip(texts, hashes, strict=True)):
            vector = cached.get(text_hash)
            if vector is not None:
                results[index] = EmbeddingResult(dense=list(vector), sparse=None)
                self.hits += 1
            else:
                self.misses += 1
                if text_hash not in missing:
                    missing[text_hash] = text

        if missing:
            missing_hashes = list(missing)
            fresh = await self.inner.embed([missing[text_hash] for text_hash in missing_hashes])
            if len(fresh) != len(missing_hashes):
                raise ValueError(
                    f"Embedding provider returned {len(fresh)} vectors for "
                    f"{len(missing_hashes)} inputs"
                )
            new_results = dict(zip(missing_hashes, fresh, strict=True))
            to_store: list[tuple[str, list[float]]] = []
            for text_hash, result in new_results.items():
                # The cache table only has a dense vector column, so results that carry
                # sparse vectors are returned as-is but not persisted.
                if result.sparse is None:
                    to_store.append((text_hash, result.dense))
            if to_store:
                self._store(to_store)
            for index, text_hash in enumerate(hashes):
                if results[index] is None:
                    results[index] = new_results[text_hash]

        return [result for result in results if result is not None]

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed queries directly; query caching is intentionally bypassed."""
        return await self.inner.embed_query(texts)

    def _load_cached(
        self, unique_hashes: list[str], dimensions: int
    ) -> dict[str, list[float]]:
        """Fetch cached vectors for the given hashes in batched IN queries."""
        found: dict[str, list[float]] = {}
        with self.session_factory() as session:
            for start in range(0, len(unique_hashes), _LOOKUP_BATCH_SIZE):
                batch = unique_hashes[start : start + _LOOKUP_BATCH_SIZE]
                stmt = select(
                    EmbeddingCacheEntry.text_hash,
                    EmbeddingCacheEntry.vector,
                ).where(
                    EmbeddingCacheEntry.model == self.model_key,
                    EmbeddingCacheEntry.dimensions == dimensions,
                    EmbeddingCacheEntry.text_hash.in_(batch),
                )
                for text_hash, vector in session.execute(stmt):
                    found[text_hash] = list(vector)
        return found

    def _store(self, rows: list[tuple[str, list[float]]]) -> None:
        """Insert new vectors, ignoring rows another writer inserted concurrently."""
        model = self.model_key
        dimensions = self.dimension
        try:
            with self.session_factory() as session:
                session.add_all(
                    [
                        EmbeddingCacheEntry(
                            model=model,
                            dimensions=dimensions,
                            text_hash=text_hash,
                            vector=vector,
                        )
                        for text_hash, vector in rows
                    ]
                )
                session.commit()
        except IntegrityError:
            # Another process inserted one of the primary keys first. Retry row by row and
            # skip any row that already exists so the concurrent write is never an error.
            for text_hash, vector in rows:
                try:
                    with self.session_factory() as session:
                        key = (model, dimensions, text_hash)
                        if session.get(EmbeddingCacheEntry, key) is None:
                            session.add(
                                EmbeddingCacheEntry(
                                    model=model,
                                    dimensions=dimensions,
                                    text_hash=text_hash,
                                    vector=vector,
                                )
                            )
                            session.commit()
                except IntegrityError:
                    continue
