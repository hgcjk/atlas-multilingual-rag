"""Cloud providers against httpx.MockTransport: payloads, parsing, 429 backoff."""

import json

import httpx
import pytest

from app.core.config import Settings
from app.providers.base import ChatMessage
from app.providers.cloud import (
    HTTPReranker,
    OpenAICompatibleEmbedding,
    OpenAICompatibleLLM,
    ProviderError,
)
from app.providers.mock import MockLLMProvider


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def emb_body(n: int, dim: int = 4) -> dict:
    # deliberately out of order to check sorting by index
    return {"data": [{"index": i, "embedding": [float(i)] * dim} for i in reversed(range(n))]}


async def test_embedding_payload_batches_and_order():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        assert req.url.path == "/v1/embeddings"
        assert req.headers["authorization"] == "Bearer k"
        assert body["model"] == "BAAI/bge-m3" and body["encoding_format"] == "float"
        return httpx.Response(200, json=emb_body(len(body["input"])))

    emb = OpenAICompatibleEmbedding(
        "https://api.siliconflow.com/v1", "k", "BAAI/bge-m3", 4, batch_size=2,
        transport=httpx.MockTransport(handler),
    )
    out = await emb.embed(["a", "b", "c"])
    assert "dimensions" not in seen[0]
    assert [len(b["input"]) for b in seen] == [2, 1]
    assert [r.dense[0] for r in out] == [0.0, 1.0, 0.0]
    assert all(r.sparse is None for r in out)


async def test_429_then_success_uses_backoff_and_retry_after():
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, text="rate limited")
        if calls["n"] == 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json=emb_body(1))

    sleeps = Sleeps()
    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "m", 4, max_retries=4, backoff_base=1.0,
        transport=httpx.MockTransport(handler), sleep=sleeps,
    )
    out = await emb.embed(["hello"])
    assert len(out) == 1 and calls["n"] == 3
    assert sleeps.calls[0] == 3.0  # Retry-After honoured
    assert 2.0 <= sleeps.calls[1] <= 2.5  # backoff_base * 2**1 (+ jitter)


async def test_persistent_429_raises_after_max_retries():
    sleeps = Sleeps()
    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "m", 4, max_retries=2,
        transport=httpx.MockTransport(lambda r: httpx.Response(429)), sleep=sleeps,
    )
    with pytest.raises(ProviderError, match="429"):
        await emb.embed(["a"])
    assert len(sleeps.calls) == 2


async def test_client_error_is_not_retried():
    sleeps = Sleeps()
    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "bad", "m", 4,
        transport=httpx.MockTransport(lambda r: httpx.Response(401, text="invalid key")),
        sleep=sleeps,
    )
    with pytest.raises(ProviderError, match="401"):
        await emb.embed(["a"])
    assert sleeps.calls == []


async def test_network_error_retried():
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("boom", request=req)
        return httpx.Response(200, json=emb_body(1))

    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "m", 4, transport=httpx.MockTransport(handler), sleep=Sleeps()
    )
    assert len(await emb.embed(["a"])) == 1


async def test_wrong_dimension_rejected():
    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "m", 8,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=emb_body(1, dim=4))),
    )
    with pytest.raises(ProviderError, match="dimension"):
        await emb.embed(["a"])


async def test_reranker_payload_and_sorting():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert req.url.path == "/v1/rerank"
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert body["top_n"] == 2 and body["return_documents"] is False
        return httpx.Response(200, json={"results": [
            {"index": 0, "relevance_score": 0.1}, {"index": 2, "relevance_score": 0.9}]})

    rr = HTTPReranker(
        "https://api.siliconflow.com/v1", "k", "BAAI/bge-reranker-v2-m3",
        transport=httpx.MockTransport(handler),
    )
    out = await rr.rerank("q", ["a", "b", "c"], top_n=2)
    assert [(r.index, r.score) for r in out] == [(2, 0.9), (0, 0.1)]


def test_settings_key_fallbacks(monkeypatch):
    for k in ("EMBEDDING_API_KEY", "RERANKER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds")
    s = Settings(_env_file=None)
    assert s.embedding_api_key == "sf" and s.reranker_api_key == "sf"
    assert s.llm_api_key == "ds"
    assert s.embedding_api_base == "https://api.siliconflow.com/v1"
    monkeypatch.setenv("RERANKER_API_KEY", "override")
    assert Settings(_env_file=None).reranker_api_key == "override"


async def test_dimensions_param_sent_when_enabled():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=emb_body(1))

    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "Qwen/Qwen3-Embedding-8B", 4, send_dimensions=True,
        transport=httpx.MockTransport(handler),
    )
    await emb.embed(["a"])
    assert seen[0]["dimensions"] == 4


async def test_reranker_custom_path_for_alibaba():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/compatible-api/v1/reranks"
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    rr = HTTPReranker(
        "https://dashscope-intl.aliyuncs.com/compatible-api/v1", "k", "qwen3-rerank",
        path="/reranks", transport=httpx.MockTransport(handler),
    )
    assert (await rr.rerank("q", ["a"]))[0].score == 0.5


async def test_embed_query_adds_instruction_but_embed_does_not():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body["input"])
        return httpx.Response(200, json=emb_body(len(body["input"])))

    emb = OpenAICompatibleEmbedding(
        "http://x/v1", "k", "m", 4, query_instruction="Find answers",
        transport=httpx.MockTransport(handler),
    )
    await emb.embed(["doc"])
    await emb.embed_query(["q"])
    assert seen == [["doc"], ["Instruct: Find answers\nQuery: q"]]


def sse(*deltas: str) -> bytes:
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": d}}]}, ensure_ascii=False)
        for d in deltas
    ]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


async def test_llm_stream_parses_sse_and_retries_before_first_token():
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert json.loads(req.content)["stream"] is True
        if calls["n"] == 1:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, content=sse("Bon", "jour ", "补考"),
                              headers={"content-type": "text/event-stream"})

    sleeps = Sleeps()
    llm = OpenAICompatibleLLM("http://x/v1", "k", "m",
                              transport=httpx.MockTransport(handler), sleep=sleeps)
    out = [d async for d in llm.stream([ChatMessage("user", "hi")])]
    assert "".join(out) == "Bonjour 补考" and len(sleeps.calls) == 1


async def test_llm_stream_client_error_raises():
    llm = OpenAICompatibleLLM("http://x/v1", "k", "m",
                              transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(ProviderError, match="401"):
        [d async for d in llm.stream([ChatMessage("user", "hi")])]


async def test_mock_stream_reassembles_generate():
    llm = MockLLMProvider()
    msgs = [ChatMessage("user", "question")]
    assert "".join([d async for d in llm.stream(msgs)]) == await llm.generate(msgs)
