"""Deterministic fake providers for unit tests and offline development."""

import hashlib
import math
import re

from app.providers.base import (
    ChatMessage,
    EmbeddingProvider,
    EmbeddingResult,
    LLMProvider,
    RerankerProvider,
    RerankResult,
    T,
)

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % size


class MockLLMProvider(LLMProvider):
    produces_real_translations = False

    async def generate(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        last = messages[-1].content if messages else ""
        return f"[mock answer] {last}"

    async def stream(self, messages: list[ChatMessage], temperature: float = 0.2):
        text = await self.generate(messages, temperature)
        for i in range(0, len(text), 8):
            yield text[i : i + 8]

    async def generate_structured(self, messages: list[ChatMessage], schema: type[T]) -> T:
        last = messages[-1].content if messages else ""
        data = {}
        for name, field in schema.model_fields.items():
            ann = field.annotation
            if ann is str:
                data[name] = f"[{name}] {last}"
            elif ann is int:
                data[name] = 0
            elif ann is float:
                data[name] = 0.0
            elif ann is bool:
                data[name] = False
            else:
                data[name] = None
        return schema.model_validate(data)


class MockEmbeddingProvider(EmbeddingProvider):
    """Hashed bag-of-words: same text -> same vector; shared words -> higher cosine."""

    def __init__(self, dimension: int = 1024, with_sparse: bool = True) -> None:
        self._dim = dimension
        self._with_sparse = with_sparse

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def supports_sparse(self) -> bool:
        return self._with_sparse

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        results = []
        for text in texts:
            vec = [0.0] * self._dim
            sparse: dict[int, float] = {}
            for tok in _tokens(text):
                vec[_bucket(tok, self._dim)] += 1.0
                sid = _bucket(tok, 250_002)
                sparse[sid] = sparse.get(sid, 0.0) + 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            results.append(
                EmbeddingResult(
                    dense=[v / norm for v in vec],
                    sparse=sparse if self._with_sparse else None,
                )
            )
        return results


class MockRerankerProvider(RerankerProvider):
    """Score = fraction of query tokens present in the document."""

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        q = set(_tokens(query))
        scored = []
        for i, doc in enumerate(documents):
            d = set(_tokens(doc))
            score = len(q & d) / len(q) if q else 0.0
            scored.append(RerankResult(index=i, score=score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n] if top_n else scored
