"""HTTP providers: OpenAI-compatible LLM / embedding APIs and a /rerank API.

Defaults target DeepSeek (LLM) and SiliconFlow (Qwen3-Embedding / Qwen3-Reranker on the
international endpoint; BAAI/bge-m3 / bge-reranker-v2-m3 on the China endpoint).
Every call retries 429 / 5xx / network errors with exponential backoff, honouring
Retry-After, so free-tier rate limits don't fail a whole ingestion job.
"""

import asyncio
import json
import logging
import random
import re
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.providers.base import (
    ChatMessage,
    EmbeddingProvider,
    EmbeddingResult,
    LLMProvider,
    RerankerProvider,
    RerankResult,
    T,
)

logger = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 60.0
Sleep = Callable[[float], Awaitable[None]]


class ProviderError(RuntimeError):
    pass


class _HTTPClient:
    """POST JSON with retry/backoff. `transport` and `sleep` are injectable for tests."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        timeout: float,
        max_retries: int,
        backoff_base: float,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.transport = transport
        self.sleep = sleep

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), MAX_RETRY_AFTER)
                except ValueError:
                    pass
        return self.backoff_base * (2**attempt) * (1 + random.random() * 0.25)

    async def stream_sse(self, path: str, payload: dict[str, Any], what: str):
        """POST and yield parsed JSON objects from an SSE ("data: ...") response.

        Retries (429 / 5xx / network) only happen before the first event is received.
        """
        url = f"{self.api_base}{path}"
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            for attempt in range(self.max_retries + 1):
                status: int | None = None
                try:
                    async with client.stream(
                        "POST", url, headers=self._headers(), json=payload
                    ) as resp:
                        status = resp.status_code
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", "replace")
                            if resp.status_code not in RETRY_STATUS or (
                                attempt >= self.max_retries
                            ):
                                raise ProviderError(
                                    f"{what} HTTP {resp.status_code}: {body[:500]}"
                                )
                            delay = self._delay(attempt, resp)
                        else:
                            async for line in resp.aiter_lines():
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data = line[5:].strip()
                                if data == "[DONE]":
                                    return
                                yield json.loads(data)
                            return
                except httpx.TransportError as exc:
                    if attempt >= self.max_retries:
                        raise ProviderError(f"{what} network error: {exc}") from exc
                    delay = self._delay(attempt, None)
                logger.warning(
                    "%s stream: %s, retry %d/%d in %.1fs", what,
                    status if status is not None else "network error",
                    attempt + 1, self.max_retries, delay,
                )
                await self.sleep(delay)

    async def post(self, path: str, payload: dict[str, Any], what: str) -> Any:
        url = f"{self.api_base}{path}"
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            for attempt in range(self.max_retries + 1):
                resp: httpx.Response | None = None
                try:
                    resp = await client.post(url, headers=self._headers(), json=payload)
                except httpx.TransportError as exc:
                    if attempt >= self.max_retries:
                        raise ProviderError(f"{what} network error: {exc}") from exc
                else:
                    if resp.status_code < 400:
                        return resp.json()
                    if resp.status_code not in RETRY_STATUS or attempt >= self.max_retries:
                        raise ProviderError(
                            f"{what} HTTP {resp.status_code}: {resp.text[:500]}"
                        )
                delay = self._delay(attempt, resp)
                logger.warning(
                    "%s: %s, retry %d/%d in %.1fs", what,
                    resp.status_code if resp is not None else "network error",
                    attempt + 1, self.max_retries, delay,
                )
                await self.sleep(delay)
        raise ProviderError(f"{what}: retries exhausted")  # pragma: no cover


def _extract_json(text: str) -> str:
    """Strip ```json fences some models add despite JSON mode."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    return m.group(1) if m else text


class OpenAICompatibleLLM(LLMProvider):
    def __init__(
        self, api_base: str, api_key: str, model: str, timeout: float = 60.0,
        max_retries: int = 4, backoff_base: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None, sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.model = model
        self.http = _HTTPClient(
            api_base, api_key, timeout, max_retries, backoff_base, transport, sleep
        )

    async def _chat(self, messages: list[ChatMessage], **extra) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **extra,
        }
        data = await self.http.post("/chat/completions", payload, "LLM")
        return data["choices"][0]["message"]["content"] or ""

    async def generate(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        return await self._chat(messages, temperature=temperature)

    async def stream(self, messages: list[ChatMessage], temperature: float = 0.2):
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        async for event in self.http.stream_sse("/chat/completions", payload, "LLM"):
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield delta

    async def generate_structured(self, messages: list[ChatMessage], schema: type[T]) -> T:
        # json_object mode is the most widely supported (DeepSeek, OpenAI, many proxies).
        # The schema is described in the system prompt and validated with pydantic.
        schema_hint = ChatMessage(
            role="system",
            content="Respond with a single JSON object matching this JSON Schema:\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False),
        )
        text = await self._chat(
            [*messages, schema_hint], temperature=0, response_format={"type": "json_object"}
        )
        return schema.model_validate_json(_extract_json(text))


class OpenAICompatibleEmbedding(EmbeddingProvider):
    """POST {base}/embeddings (OpenAI-compatible). Returns dense vectors only."""

    def __init__(
        self, api_base: str, api_key: str, model: str, dimension: int, timeout: float = 60.0,
        batch_size: int = 32, max_retries: int = 4, backoff_base: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None, sleep: Sleep = asyncio.sleep,
        send_dimensions: bool = False, query_instruction: str = "",
    ) -> None:
        self.model = model
        self._dim = dimension
        # Qwen3-Embedding style asymmetric retrieval: queries get "Instruct: ...\nQuery: ...",
        # documents are embedded as-is. Empty string disables the prefix.
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        # Matryoshka models (e.g. Qwen3-Embedding) accept "dimensions" to truncate vectors.
        self.send_dimensions = send_dimensions
        self.http = _HTTPClient(
            api_base, api_key, timeout, max_retries, backoff_base, transport, sleep
        )

    @property
    def dimension(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        out: list[EmbeddingResult] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            payload: dict[str, Any] = {
                "model": self.model, "input": batch, "encoding_format": "float",
            }
            if self.send_dimensions:
                payload["dimensions"] = self._dim
            data = await self.http.post("/embeddings", payload, "Embedding")
            items = sorted(data["data"], key=lambda d: d["index"])
            if len(items) != len(batch):
                raise ProviderError(
                    f"Embedding returned {len(items)} vectors for {len(batch)} inputs"
                )
            for item in items:
                vec = item["embedding"]
                if len(vec) != self._dim:
                    raise ProviderError(
                        f"Embedding dimension {len(vec)} != EMBEDDING_DIM {self._dim}"
                    )
                out.append(EmbeddingResult(dense=vec))
        return out


    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        if not self.query_instruction:
            return await self.embed(texts)
        return await self.embed(
            [f"Instruct: {self.query_instruction}\nQuery: {t}" for t in texts]
        )


class HTTPReranker(RerankerProvider):
    """POST {base}{path} with {model, query, documents, top_n}.

    Works with SiliconFlow / Jina / Cohere ("/rerank") and Alibaba Model Studio's
    OpenAI-compatible qwen3-rerank ("/reranks" under .../compatible-api/v1).
    """

    def __init__(
        self, api_base: str, api_key: str, model: str, timeout: float = 60.0,
        max_retries: int = 4, backoff_base: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None, sleep: Sleep = asyncio.sleep,
        path: str = "/rerank",
    ) -> None:
        self.model = model
        self.path = path if path.startswith("/") else f"/{path}"
        self.http = _HTTPClient(
            api_base, api_key, timeout, max_retries, backoff_base, transport, sleep
        )

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[RerankResult]:
        if not documents:
            return []
        payload: dict[str, Any] = {
            "model": self.model, "query": query, "documents": documents,
            "return_documents": False,
        }
        if top_n:
            payload["top_n"] = top_n
        data = await self.http.post(self.path, payload, "Rerank")
        results = [
            RerankResult(index=r["index"], score=float(r["relevance_score"]))
            for r in data["results"]
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results
