"""Model provider interfaces. Online code depends only on these abstractions."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, Field, create_model

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class EmbeddingResult:
    dense: list[float]
    # token_id -> weight. None when the backend only returns dense vectors (most cloud APIs).
    sparse: dict[int, float] | None = None


@dataclass(frozen=True)
class RerankResult:
    index: int  # position in the input candidate list
    score: float


class LLMProvider(ABC):
    # False for fakes whose "translations" are not real text in the target language;
    # the retriever then skips its translation-language validation.
    produces_real_translations: bool = True

    @abstractmethod
    async def generate(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        """Plain text completion."""

    @abstractmethod
    async def generate_structured(self, messages: list[ChatMessage], schema: type[T]) -> T:
        """One call returning JSON validated against `schema`."""

    async def stream(
        self, messages: list[ChatMessage], temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Yield the completion as text deltas. Default: one chunk from `generate`."""
        yield await self.generate(messages, temperature)

    async def translate_query(self, query: str, target_languages: list[str]) -> dict[str, str]:
        """Translate a query into every target language with a SINGLE structured call."""
        langs = sorted({lang.lower() for lang in target_languages})
        if not langs:
            return {}
        fields = {
            lang: (str, Field(description=f"Translation in ISO 639-1 '{lang}'")) for lang in langs
        }
        schema = create_model("QueryTranslations", **fields)  # type: ignore[call-overload]
        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You translate search queries for a retrieval system. Return a JSON object "
                    f"with exactly these keys: {', '.join(langs)}. Each value is a faithful, "
                    "natural translation of the query into that language. Keep proper nouns, "
                    "acronyms and code identifiers unchanged. Output JSON only."
                ),
            ),
            ChatMessage(role="user", content=query),
        ]
        result = await self.generate_structured(messages, schema)
        return result.model_dump()


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    def supports_sparse(self) -> bool:
        return False

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed documents / passages (no instruction prefix)."""

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed search queries. Providers may add a query instruction (asymmetric models)."""
        return await self.embed(texts)


class RerankerProvider(ABC):
    @abstractmethod
    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        """Return results sorted by descending score."""
