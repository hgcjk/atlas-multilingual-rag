import math

from pydantic import BaseModel

from app.providers.base import ChatMessage
from app.providers.cloud import OpenAICompatibleLLM
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider


async def test_mock_embedding_shape_and_determinism():
    emb = MockEmbeddingProvider(dimension=64)
    a, b, c = await emb.embed(["Le Mans université", "Le Mans université", "redis cache"])
    assert len(a.dense) == 64
    assert a.dense == b.dense
    assert math.isclose(sum(v * v for v in a.dense), 1.0, rel_tol=1e-6)
    assert a.sparse and all(isinstance(k, int) for k in a.sparse)
    assert a.dense != c.dense


async def test_mock_embedding_dense_only():
    emb = MockEmbeddingProvider(dimension=8, with_sparse=False)
    (r,) = await emb.embed(["hello"])
    assert r.sparse is None
    assert emb.supports_sparse is False


async def test_mock_reranker_orders_by_overlap():
    rr = MockRerankerProvider()
    results = await rr.rerank("redis cache", ["postgres only", "redis cache layer", "redis"])
    assert [r.index for r in results] == [1, 2, 0]
    assert len(await rr.rerank("redis", ["a", "redis", "b"], top_n=1)) == 1


async def test_translate_query_single_structured_call():
    llm = MockLLMProvider()
    calls = []
    original = llm.generate_structured

    async def spy(messages, schema):
        calls.append(schema)
        return await original(messages, schema)

    llm.generate_structured = spy  # type: ignore[method-assign]
    out = await llm.translate_query("补考规则", ["fr", "EN", "fr"])
    assert set(out) == {"en", "fr"}
    assert len(calls) == 1  # one LLM call for all target languages


async def test_cloud_llm_structured_parses_fenced_json(monkeypatch):
    class Out(BaseModel):
        en: str
        fr: str

    llm = OpenAICompatibleLLM("http://example.invalid", "k", "m")

    async def fake_chat(messages, **extra):
        assert extra["response_format"] == {"type": "json_object"}
        return '```json\n{"en": "resit rules", "fr": "règles de rattrapage"}\n```'

    monkeypatch.setattr(llm, "_chat", fake_chat)
    out = await llm.generate_structured([ChatMessage("user", "补考规则")], Out)
    assert out.fr == "règles de rattrapage"
