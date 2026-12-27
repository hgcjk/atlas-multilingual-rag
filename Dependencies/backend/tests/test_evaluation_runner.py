"""Offline tests for the evaluation runner, report renderer and charts."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db.base import Base
from app.evaluation.dataset import EvalCase, Evidence
from app.evaluation.report import (
    chart_experiments,
    chart_latency,
    chart_matrix,
    render_markdown,
)
from app.evaluation.runner import (
    aggregate,
    estimate_cost,
    load_experiments,
    parse_experiments,
    run_answers,
    run_matrix,
    run_retrieval,
)
from app.generation.models import AnswerResult
from app.generation.service import AnswerService
from app.ingestion.pipeline import IngestionService
from app.models import User, Workspace
from app.providers.base import EmbeddingResult, LLMProvider
from app.providers.mock import (
    MockEmbeddingProvider,
    MockLLMProvider,
    MockRerankerProvider,
)
from app.retrieval.models import SearchDebug, SearchHit, SearchOptions, SearchResult
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from scripts.ingest_corpus import ingest_files
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
METRIC_KEYS = (
    "recall@1",
    "recall@3",
    "recall@5",
    "recall@10",
    "mrr@10",
    "ndcg@10",
    "evidence_recall@5",
)

EN_QUOTE = "The quick brown fox jumps over the lazy dog"
EN_TEXT = (
    "The quick brown fox jumps over the lazy dog near the quiet river bank "
    "on a sunny morning."
)
EN_TEXT_2 = (
    "Database systems preserve consistency across concurrent transactions and "
    "durable write logs in production."
)
FR_TEXT = (
    "La bibliotheque municipale conserve des archives anciennes sur la "
    "gastronomie francaise dans la ville."
)
ZH_TEXT = "本平台支持多种语言检索与评估功能并且提供离线测试能力与稳定的评估报告。"
ZH_QUOTE = "本平台支持多种语言检索与评估功能"
MISS_QUOTE = "This statement does not exist anywhere in the indexed corpus files."
EN_QUESTION = "Where does the quick brown fox jump over the lazy dog?"


class _FakePath:
    """In-memory path exposing read_text for load_experiments tests."""

    def __init__(self, text: str, name: str = "experiments.json") -> None:
        self._text = text
        self._name = name

    def read_text(self, encoding: str = "utf-8") -> str:
        return self._text

    def __str__(self) -> str:
        return self._name


@dataclass
class EvalEnv:
    session_factory: sessionmaker
    qdrant: QdrantClient
    settings: Settings
    tokenizer: object
    workspace_id: UUID
    retriever: Retriever


@pytest.fixture
async def env() -> EvalEnv:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = Settings(
        embedding_dim=16,
        qdrant_collection="test_eval_runner",
        min_evidence_score=0.35,
    )
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    embedder = MockEmbeddingProvider(dimension=16)
    tokenizer_texts = [
        EN_TEXT,
        EN_TEXT_2,
        FR_TEXT,
        ZH_TEXT,
        EN_QUESTION,
        ZH_QUOTE,
        MISS_QUOTE,
    ]
    tokenizer = build_tokenizer([text.lower() for text in tokenizer_texts])

    with session_factory() as session:
        user = User(email="eval@local")
        workspace = Workspace(owner=user, name="atlas-corpus")
        session.add_all([user, workspace])
        session.commit()
        owner_id = user.id
        workspace_id = workspace.id

    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        tokenizer=tokenizer,
        file_store=InMemoryFileStore(),
        settings=settings,
        max_tokens=30,
        overlap_tokens=5,
    )
    items = [
        ("en/alice.pdf", build_pdf([[(EN_TEXT, "helv")], [(EN_TEXT_2, "helv")]])),
        ("fr/notes.txt", FR_TEXT.encode("utf-8")),
        ("zh/notes.txt", ZH_TEXT.encode("utf-8")),
    ]
    summary = await ingest_files(
        service,
        session_factory,
        workspace_id,
        owner_id,
        items,
        concurrency=2,
        sources={},
    )
    assert summary.total_files == 3
    assert summary.failed == 0
    assert summary.ingested == 3
    retriever = Retriever(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        llm=MockLLMProvider(),
        reranker=MockRerankerProvider(),
        tokenizer=tokenizer,
        settings=settings,
    )
    return EvalEnv(
        session_factory=session_factory,
        qdrant=qdrant,
        settings=settings,
        tokenizer=tokenizer,
        workspace_id=workspace_id,
        retriever=retriever,
    )


def _case(
    case_id: str,
    question: str,
    *,
    question_language: str = "en",
    evidence: list[Evidence] | None = None,
    answerable: bool = True,
    parallel_group: str | None = None,
    item_id: str | None = None,
) -> EvalCase:
    return EvalCase(
        id=case_id,
        item_id=item_id,
        question=question,
        question_language=question_language,
        answerable=answerable,
        evidence=list(evidence or []),
        parallel_group=parallel_group,
    )


def _hit(
    filename: str,
    content: str,
    *,
    page: int = 1,
    language: str = "en",
    rerank_score: float | None = 0.9,
) -> SearchHit:
    return SearchHit(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        page_number=page,
        chunk_index=0,
        language=language,
        content=content,
        score=rerank_score if rerank_score is not None else 0.5,
        rrf_score=0.5,
        rerank_score=rerank_score,
        dense_rank=1,
        lexical_rank=1,
    )


def _search_result(
    hits: list[SearchHit],
    *,
    query_language: str = "en",
    target_languages: list[str] | None = None,
    timings_ms: dict[str, float] | None = None,
    translations: dict[str, str] | None = None,
) -> SearchResult:
    return SearchResult(
        hits=hits,
        debug=SearchDebug(
            query_language=query_language,
            target_languages=list(target_languages or []),
            translations=dict(translations or {}),
            timings_ms=dict(timings_ms or {"total": 5.0}),
            warnings=[],
        ),
    )


class _ScriptedLLM(LLMProvider):
    """LLM fake returning scripted responses in order."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[object]] = []

    async def generate(self, messages, temperature: float = 0.2) -> str:
        self.calls.append(list(messages))
        return self._responses.pop(0)

    async def generate_structured(self, messages, schema):
        raise NotImplementedError


class _ResponseRetriever:
    """Retriever fake returning a deep copy of a preset SearchResult per query."""

    def __init__(self, results: dict[str, SearchResult]) -> None:
        self._results = results
        self.calls: list[tuple[UUID, str, SearchOptions | None]] = []

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult:
        self.calls.append((workspace_id, query, options))
        return self._results[query].model_copy(deep=True)


class _SpyMatrixRetriever:
    """Retriever fake recording options and returning fixed bilingual hits."""

    def __init__(self, result: SearchResult) -> None:
        self._result = result
        self.options_seen: list[SearchOptions | None] = []
        self.queries_seen: list[str] = []

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult:
        self.options_seen.append(options)
        self.queries_seen.append(query)
        return self._result.model_copy(deep=True)


class _CacheSpyRetriever:
    """Retriever fake counting clear_caches invocations."""

    def __init__(self, result: SearchResult) -> None:
        self._result = result
        self.clear_calls: int = 0

    def clear_caches(self) -> None:
        self.clear_calls += 1

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult:
        return self._result.model_copy(deep=True)


class _CountingEmbedder(MockEmbeddingProvider):
    """Mock embedder counting query embedding calls."""

    def __init__(self, dimension: int = 16) -> None:
        super().__init__(dimension=dimension)
        self.query_calls: int = 0

    async def embed_query(self, texts: list[str]) -> list[EmbeddingResult]:
        self.query_calls += 1
        return await super().embed_query(texts)


class _CountingLLM(MockLLMProvider):
    """Mock LLM counting translation calls."""

    def __init__(self) -> None:
        self.translate_calls: int = 0

    async def translate_query(
        self, query: str, target_languages: list[str]
    ) -> dict[str, str]:
        self.translate_calls += 1
        return await super().translate_query(query, target_languages)


class _FailOneRetriever:
    """Retriever fake raising for one query and returning a fixed hit otherwise."""

    def __init__(self, fail_query: str, result: SearchResult) -> None:
        self._fail_query = fail_query
        self._result = result
        self.calls: int = 0

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult:
        self.calls += 1
        if self._fail_query in query:
            raise RuntimeError("boom")
        return self._result.model_copy(deep=True)


class _FailOneAnswerService:
    """Answer service fake raising for one question and answering otherwise."""

    def __init__(self, fail_question: str) -> None:
        self._fail_question = fail_question
        self.calls: int = 0

    async def answer(
        self,
        workspace_id: UUID,
        question: str,
        answer_language: str | None = None,
        options: SearchOptions | None = None,
    ) -> AnswerResult:
        self.calls += 1
        if question == self._fail_question:
            raise RuntimeError("answer boom")
        return AnswerResult(
            answer="ok",
            answered=True,
            answer_language=answer_language or "en",
            citations=[],
            refusal_reason=None,
            search=_search_result([]),
            timings_ms={"retrieval": 1.0, "generation": 2.0, "total": 3.0},
        )


# Experiments config


def test_load_experiments_merges_base_and_overrides() -> None:
    config = {
        "_comment": "ignored",
        "base": {"top_k": 10, "candidate_k": 30, "dense_k": 30, "lexical_k": 20},
        "experiments": {
            "A_dense_only": {"use_lexical": False, "rerank": False},
            "E_full": {},
            "F_full_candidates_15": {"candidate_k": 15},
        },
        "matrix_experiments": ["A_dense_only", "E_full"],
        "answer_experiment": "E_full",
    }
    base, experiments, matrix, answer = load_experiments(
        _FakePath(json.dumps(config))
    )
    assert base["top_k"] == 10
    assert set(experiments) == {
        "A_dense_only",
        "E_full",
        "F_full_candidates_15",
    }
    dense_only = experiments["A_dense_only"]
    assert dense_only.use_lexical is False
    assert dense_only.rerank is False
    assert dense_only.top_k == 10
    assert dense_only.use_dense is True
    full = experiments["E_full"]
    assert full.use_dense is True
    assert full.use_lexical is True
    assert full.rerank is True
    assert full.top_k == 10
    assert experiments["F_full_candidates_15"].candidate_k == 15
    assert matrix == ["A_dense_only", "E_full"]
    assert answer == "E_full"

    parsed_base, parsed_experiments, parsed_matrix, parsed_answer = parse_experiments(
        config
    )
    assert parsed_base == base
    assert parsed_experiments["A_dense_only"] == dense_only
    assert parsed_matrix == matrix
    assert parsed_answer == answer


def test_load_experiments_rejects_invalid_fields_and_references() -> None:
    base_config = {
        "base": {"top_k": 10},
        "experiments": {"E_full": {}},
        "matrix_experiments": ["E_full"],
        "answer_experiment": "E_full",
    }
    bad_field = json.loads(json.dumps(base_config))
    bad_field["experiments"]["E_full"] = {"bogus_field": 1}
    with pytest.raises(ValueError) as excinfo:
        parse_experiments(bad_field)
    message = str(excinfo.value)
    assert "bogus_field" in message
    assert "E_full" in message

    bad_value = json.loads(json.dumps(base_config))
    bad_value["experiments"]["E_full"] = {"top_k": 0}
    with pytest.raises(ValueError) as excinfo:
        parse_experiments(bad_value)
    assert "top_k" in str(excinfo.value)
    assert "E_full" in str(excinfo.value)

    bad_base = json.loads(json.dumps(base_config))
    bad_base["base"] = {"unknown_base": True}
    with pytest.raises(ValueError, match="unknown_base"):
        parse_experiments(bad_base)

    bad_matrix = json.loads(json.dumps(base_config))
    bad_matrix["matrix_experiments"] = ["missing_experiment"]
    with pytest.raises(ValueError, match="missing_experiment"):
        parse_experiments(bad_matrix)

    bad_answer = json.loads(json.dumps(base_config))
    bad_answer["answer_experiment"] = "missing_experiment"
    with pytest.raises(ValueError, match="missing_experiment"):
        parse_experiments(bad_answer)


# Retrieval runner


async def test_run_retrieval_records_and_metrics(env: EvalEnv) -> None:
    hit_case = _case(
        "hit-en",
        EN_QUESTION,
        question_language="en",
        evidence=[
            Evidence(file="en/alice.pdf", page=1, quote=EN_QUOTE)
        ],
    )
    miss_case = _case(
        "miss-fr",
        "Quelle est la phrase absente des archives?",
        question_language="fr",
        evidence=[
            Evidence(file="fr/missing.pdf", page=1, quote=MISS_QUOTE)
        ],
    )
    cross_case = _case(
        "cross-zh",
        "狐狸在哪里跳过懒狗？",
        question_language="zh",
        evidence=[
            Evidence(file="en/alice.pdf", page=1, quote=EN_QUOTE)
        ],
    )
    unanswerable = _case(
        "unanswerable",
        "What is unknown?",
        answerable=False,
        evidence=[],
    )
    experiments = {
        "A_dense_only": SearchOptions(
            top_k=10,
            candidate_k=30,
            dense_k=30,
            lexical_k=20,
            use_lexical=False,
            rerank=False,
        ),
        "E_full": SearchOptions(
            top_k=10, candidate_k=30, dense_k=30, lexical_k=20
        ),
    }

    records = await run_retrieval(
        env.retriever,
        env.workspace_id,
        [hit_case, miss_case, cross_case, unanswerable],
        experiments,
        tokenizer=env.tokenizer,
    )

    assert len(records) == 3 * 2
    assert {record["case_id"] for record in records} == {
        "hit-en",
        "miss-fr",
        "cross-zh",
    }
    for record in records:
        assert {
            "case_id",
            "item_id",
            "experiment",
            "question_language",
            "evidence_languages",
            "cross_lingual",
            "hits",
            "timings_ms",
            "warnings",
            "translations",
            "usage",
        } <= set(record)
        assert set(METRIC_KEYS) <= set(record)
        assert isinstance(record["timings_ms"], dict)
        assert "total" in record["timings_ms"]
        assert isinstance(record["warnings"], list)
        assert isinstance(record["translations"], dict)
        assert record["usage"]["query_tokens"] > 0

    hit_records = [r for r in records if r["case_id"] == "hit-en"]
    assert {r["experiment"] for r in hit_records} == set(experiments)
    for record in hit_records:
        assert record["evidence_languages"] == ["en"]
        assert record["cross_lingual"] is False
        assert record["recall@5"] == 1.0
        assert record["recall@1"] == 1.0
        assert record["mrr@10"] == 1.0
        assert record["ndcg@10"] == 1.0
        assert record["evidence_recall@5"] == 1.0
        assert any(hit["relevant"] for hit in record["hits"])

    miss_records = [r for r in records if r["case_id"] == "miss-fr"]
    for record in miss_records:
        assert record["evidence_languages"] == ["fr"]
        assert record["cross_lingual"] is False
        assert record["recall@10"] == 0.0
        assert record["mrr@10"] == 0.0
        assert record["ndcg@10"] == 0.0
        assert record["evidence_recall@5"] == 0.0
        assert all(not hit["relevant"] for hit in record["hits"])

    cross_records = [r for r in records if r["case_id"] == "cross-zh"]
    for record in cross_records:
        assert record["question_language"] == "zh"
        assert record["evidence_languages"] == ["en"]
        assert record["cross_lingual"] is True


async def test_run_retrieval_records_error_and_continues() -> None:
    evidence = [
        Evidence(
            file="en/a.pdf",
            page=1,
            quote="A sufficiently long evidence quote for testing.",
        )
    ]
    good_case = _case("good", "good question", evidence=evidence)
    bad_case = _case("bad", "boom question", evidence=evidence)
    result = _search_result(
        [
            _hit(
                "en/a.pdf",
                "Prefix A sufficiently long evidence quote for testing. Suffix",
            )
        ]
    )
    retriever = _FailOneRetriever("boom", result)
    records = await run_retrieval(
        retriever,
        uuid4(),
        [good_case, bad_case],
        {"E_full": SearchOptions()},
    )
    assert retriever.calls == 2
    assert len(records) == 2
    by_case = {record["case_id"]: record for record in records}
    assert "error" in by_case["bad"]
    assert "RuntimeError" in by_case["bad"]["error"]
    assert by_case["bad"]["hits"] == []
    assert all(by_case["bad"][key] is None for key in METRIC_KEYS)
    assert "error" not in by_case["good"]
    assert by_case["good"]["recall@1"] == 1.0
    assert by_case["good"]["mrr@10"] == 1.0
    assert by_case["good"]["evidence_recall@5"] == 1.0


# Matrix runner


async def test_run_matrix_filters_languages_with_spy_retriever() -> None:
    en_evidence = Evidence(file="en/alice.pdf", page=1, quote=EN_QUOTE)
    zh_evidence = Evidence(file="zh/notes.txt", page=1, quote=ZH_QUOTE)
    parallel_case = _case(
        "pair-1",
        "Where is the fox and the platform?",
        question_language="en",
        evidence=[en_evidence, zh_evidence],
        parallel_group="group-1",
    )
    no_group_case = _case(
        "single",
        EN_QUESTION,
        question_language="en",
        evidence=[en_evidence],
    )
    unanswerable_parallel = _case(
        "unanswerable-pair",
        "Unknown?",
        question_language="en",
        answerable=False,
        evidence=[],
        parallel_group="group-1",
    )
    result = _search_result(
        [
            _hit("en/alice.pdf", f"{EN_QUOTE} extra words", language="en"),
            _hit("zh/notes.txt", f"{ZH_QUOTE} 测试文本", language="zh"),
        ],
        target_languages=["en", "zh"],
    )
    spy = _SpyMatrixRetriever(result)
    experiments = {
        "E_full": SearchOptions(top_k=10, candidate_k=30),
        "D_hybrid_translate": SearchOptions(
            top_k=10, candidate_k=30, rerank=False
        ),
    }

    records = await run_matrix(
        spy,
        uuid4(),
        [parallel_case, no_group_case, unanswerable_parallel],
        experiments,
    )

    assert len(spy.options_seen) == 4
    assert len(records) == 4
    assert {query for query in spy.queries_seen} == {
        "Where is the fox and the platform?"
    }
    assert experiments["E_full"].languages is None
    assert experiments["D_hybrid_translate"].languages is None
    for options in spy.options_seen:
        assert options is not None
        assert options.languages in (["en"], ["zh"])
    seen_pairs = {
        (record["experiment"], record["doc_language"]) for record in records
    }
    assert seen_pairs == {
        ("E_full", "en"),
        ("E_full", "zh"),
        ("D_hybrid_translate", "en"),
        ("D_hybrid_translate", "zh"),
    }
    for record in records:
        assert record["case_id"] == "pair-1"
        assert record["question_language"] == "en"
        if record["doc_language"] == "en":
            assert record["hits"][0]["relevant"] is True
            assert record["hits"][1]["relevant"] is False
            assert record["recall@5"] == 1.0
            assert record["mrr@10"] == 1.0
        else:
            assert record["hits"][0]["relevant"] is False
            assert record["hits"][1]["relevant"] is True
            assert record["recall@5"] == 1.0
            assert record["mrr@10"] == pytest.approx(0.5)


async def test_run_retrieval_cold_cache_clears_before_each_experiment() -> None:
    evidence = [Evidence(file="en/a.pdf", page=1, quote=EN_QUOTE)]
    cases = [
        _case("c1", "Where is the fox?", evidence=evidence),
        _case("c2", "Where is the dog?", evidence=evidence),
    ]
    result = _search_result([_hit("en/a.pdf", f"{EN_QUOTE} extra")])
    experiments = {
        "A_dense_only": SearchOptions(use_lexical=False, rerank=False),
        "E_full": SearchOptions(),
    }

    cold = _CacheSpyRetriever(result)
    cold_records = await run_retrieval(
        cold, uuid4(), cases, experiments, cold_cache=True
    )
    assert cold.clear_calls == len(experiments)
    assert len(cold_records) == len(cases) * len(experiments)

    warm = _CacheSpyRetriever(result)
    await run_retrieval(warm, uuid4(), cases, experiments, cold_cache=False)
    assert warm.clear_calls == 0


async def test_run_matrix_cold_cache_clears_before_each_experiment() -> None:
    parallel_case = _case(
        "pair-1",
        "Where is the fox and the platform?",
        question_language="en",
        evidence=[
            Evidence(file="en/alice.pdf", page=1, quote=EN_QUOTE),
            Evidence(file="zh/notes.txt", page=1, quote=ZH_QUOTE),
        ],
        parallel_group="group-1",
    )
    result = _search_result([_hit("en/alice.pdf", EN_QUOTE)])
    experiments = {
        "E_full": SearchOptions(),
        "D_hybrid": SearchOptions(rerank=False),
    }

    cold = _CacheSpyRetriever(result)
    cold_records = await run_matrix(
        cold, uuid4(), [parallel_case], experiments, cold_cache=True
    )
    assert cold.clear_calls == len(experiments)
    assert len(cold_records) == 4

    warm = _CacheSpyRetriever(result)
    await run_matrix(warm, uuid4(), [parallel_case], experiments, cold_cache=False)
    assert warm.clear_calls == 0


async def test_retriever_clear_caches_reembeds_and_retranslates(
    env: EvalEnv,
) -> None:
    embedder = _CountingEmbedder(dimension=16)
    llm = _CountingLLM()
    retriever = Retriever(
        session_factory=env.session_factory,
        qdrant=env.qdrant,
        embedder=embedder,
        llm=llm,
        reranker=MockRerankerProvider(),
        tokenizer=env.tokenizer,
        settings=env.settings,
    )
    options = SearchOptions(top_k=5, candidate_k=10, rerank=False)

    await retriever.search(env.workspace_id, EN_QUESTION, options)
    assert embedder.query_calls == 1
    assert llm.translate_calls == 1

    await retriever.search(env.workspace_id, EN_QUESTION, options)
    assert embedder.query_calls == 1
    assert llm.translate_calls == 1

    retriever.clear_caches()
    await retriever.search(env.workspace_id, EN_QUESTION, options)
    assert embedder.query_calls == 2
    assert llm.translate_calls == 2


# Answer runner


async def test_run_answers_refusal_and_citation_accuracy() -> None:
    evidence = [
        Evidence(file="en/a.pdf", page=1, quote=EN_QUOTE)
    ]
    relevant_hits = [
        _hit("en/a.pdf", f"Text: {EN_QUOTE} and more.", language="en"),
        _hit("fr/b.pdf", "Texte sans rapport avec la question.", language="fr"),
    ]
    results = {
        "q-relevant": _search_result(relevant_hits, query_language="en"),
        "q-wrong": _search_result(relevant_hits, query_language="en"),
        "q-no-hits": _search_result([], query_language="en"),
        "q-low-score": _search_result(
            [
                _hit(
                    "en/a.pdf",
                    EN_TEXT,
                    language="en",
                    rerank_score=0.1,
                )
            ],
            query_language="en",
        ),
    }
    retriever = _ResponseRetriever(results)
    llm = _ScriptedLLM(["Answer cites [1].", "Answer cites [2]."])
    settings = Settings(min_evidence_score=0.35)
    service = AnswerService(
        retriever=retriever, llm=llm, settings=settings  # type: ignore[arg-type]
    )
    tokenizer = build_tokenizer(
        [
            text.lower()
            for text in [
                "q-relevant",
                "q-wrong",
                "Answer cites [1].",
                "Answer cites [2].",
                EN_TEXT,
                EN_QUOTE,
                "Text: " + EN_QUOTE + " and more.",
            ]
        ]
    )
    cases = [
        _case("relevant-cite", "q-relevant", evidence=evidence),
        _case("wrong-cite", "q-wrong", evidence=evidence),
        _case(
            "no-hits",
            "q-no-hits",
            answerable=False,
            evidence=[],
        ),
        _case(
            "low-score",
            "q-low-score",
            answerable=False,
            evidence=[],
        ),
    ]

    records = await run_answers(
        service,
        uuid4(),
        cases,
        SearchOptions(rerank=True),
        tokenizer=tokenizer,
        experiment="E_full",
    )

    assert len(records) == 4
    assert len(llm.calls) == 2
    by_case = {record["case_id"]: record for record in records}

    relevant = by_case["relevant-cite"]
    assert relevant["answered"] is True
    assert relevant["refusal_reason"] is None
    assert "[1]" in relevant["answer"]
    assert len(relevant["citations"]) == 1
    assert relevant["citations"][0]["filename"] == "en/a.pdf"
    assert relevant["citation_accuracy"] == 1.0
    assert relevant["usage"]["answer_calls"] == 1
    assert relevant["usage"]["llm_input_tokens"] > 0
    assert relevant["usage"]["llm_output_tokens"] > 0
    assert set(relevant["timings_ms"]) >= {"retrieval", "generation", "total"}

    wrong = by_case["wrong-cite"]
    assert wrong["answered"] is True
    assert len(wrong["citations"]) == 1
    assert wrong["citation_accuracy"] == 0.0

    no_hits = by_case["no-hits"]
    assert no_hits["answered"] is False
    assert no_hits["refusal_reason"] == "no_hits"
    assert no_hits["citation_accuracy"] is None
    assert no_hits["usage"]["answer_calls"] == 0

    low_score = by_case["low-score"]
    assert low_score["answered"] is False
    assert low_score["refusal_reason"] == "low_score"
    assert low_score["citation_accuracy"] is None

    summary = aggregate({"answers": records})
    confusion = summary["answers"]["refusal_confusion"]
    assert confusion["correct_answer"] == 2
    assert confusion["correct_refusal"] == 2
    assert confusion["false_refusal"] == 0
    assert confusion["false_answer"] == 0
    assert confusion["refusal_accuracy"] == pytest.approx(1.0)
    assert summary["answers"]["citation_accuracy"]["mean"] == pytest.approx(0.5)
    assert summary["answers"]["citation_accuracy"]["n"] == 2


async def test_run_answers_records_error_and_continues() -> None:
    service = _FailOneAnswerService("bad question")
    cases = [
        _case("good", "good question", answerable=False, evidence=[]),
        _case("bad", "bad question", answerable=False, evidence=[]),
    ]
    records = await run_answers(service, uuid4(), cases, SearchOptions(), experiment="E_full")
    by_case = {record["case_id"]: record for record in records}
    assert "error" in by_case["bad"]
    assert "RuntimeError" in by_case["bad"]["error"]
    assert by_case["bad"]["answered"] is None
    assert "error" not in by_case["good"]
    assert by_case["good"]["answered"] is True
    assert by_case["good"]["answer"] == "ok"


# Aggregation, cost estimation, report and charts


def _retrieval_record(
    case_id: str,
    experiment: str,
    *,
    question: str | None = None,
    question_language: str = "en",
    cross_lingual: bool = False,
    metrics: dict[str, float] | None = None,
    timings_ms: dict[str, float] | None = None,
    usage: dict[str, int] | None = None,
    hits: list[dict[str, object]] | None = None,
    error: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "case_id": case_id,
        "item_id": case_id,
        "experiment": experiment,
        "question": question or f"Question for {case_id}?",
        "question_language": question_language,
        "evidence_languages": ["fr"] if cross_lingual else [question_language],
        "cross_lingual": cross_lingual,
        "expected_files": ["en/a.pdf"],
        "hits": hits
        if hits is not None
        else [
            {
                "filename": "en/a.pdf",
                "page": 1,
                "language": "en",
                "relevant": True,
            }
        ],
        "timings_ms": timings_ms or {},
        "warnings": [],
        "translations": {},
        "usage": usage or {},
    }
    if error is not None:
        record["hits"] = []
        record["error"] = error
        for key in METRIC_KEYS:
            record[key] = None
    else:
        defaults = {key: 0.0 for key in METRIC_KEYS}
        defaults.update(metrics or {})
        record.update(defaults)
    return record


def _matrix_record(
    experiment: str,
    question_language: str,
    doc_language: str,
    *,
    recall5: float,
    mrr10: float,
    usage: dict[str, int] | None = None,
) -> dict[str, object]:
    return {
        "case_id": f"{question_language}-{doc_language}",
        "item_id": f"{question_language}-{doc_language}",
        "experiment": experiment,
        "question": "parallel question",
        "question_language": question_language,
        "doc_language": doc_language,
        "parallel_group": "group-1",
        "hits": [
            {
                "filename": f"{doc_language}/doc.txt",
                "page": 1,
                "language": doc_language,
                "relevant": recall5 > 0,
            }
        ],
        "recall@1": 1.0 if recall5 == 1.0 else 0.0,
        "recall@3": recall5,
        "recall@5": recall5,
        "recall@10": recall5,
        "mrr@10": mrr10,
        "ndcg@10": mrr10,
        "evidence_recall@5": recall5,
        "timings_ms": {"total": 20.0},
        "warnings": [],
        "translations": {},
        "usage": usage or {},
    }


def _answer_record(
    case_id: str,
    *,
    question_language: str = "en",
    answerable: bool,
    answered: bool,
    citation_accuracy: float | None,
    timings_ms: dict[str, float],
    usage: dict[str, int] | None = None,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "item_id": case_id,
        "experiment": "E_full",
        "question": f"Question {case_id}",
        "question_language": question_language,
        "answerable": answerable,
        "answered": answered,
        "refusal_reason": None if answered else "no_hits",
        "answer": "answer" if answered else "refusal",
        "answer_language": question_language,
        "citations": [],
        "citation_accuracy": citation_accuracy,
        "timings_ms": timings_ms,
        "warnings": [],
        "usage": usage or {},
    }


def _sample_records() -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    r1_usage = {
        "embedding_calls": 1,
        "translation_calls": 1,
        "rerank_calls": 1,
        "answer_calls": 0,
        "query_tokens": 10,
        "document_tokens": 20,
        "embedding_tokens": 10,
        "rerank_tokens": 30,
        "llm_input_tokens": 10,
        "llm_output_tokens": 5,
    }
    simple_usage = {
        "embedding_calls": 1,
        "query_tokens": 10,
        "embedding_tokens": 10,
    }
    retrieval = [
        _retrieval_record(
            "a-hit",
            "A",
            metrics={
                "recall@1": 1.0,
                "recall@3": 1.0,
                "recall@5": 1.0,
                "recall@10": 1.0,
                "mrr@10": 1.0,
                "ndcg@10": 1.0,
                "evidence_recall@5": 1.0,
            },
            timings_ms={"total": 100.0, "embed": 10.0},
            usage=r1_usage,
        ),
        _retrieval_record(
            "a-miss",
            "A",
            metrics={
                "recall@1": 0.0,
                "recall@3": 0.0,
                "recall@5": 0.0,
                "recall@10": 0.0,
                "mrr@10": 0.0,
                "ndcg@10": 0.0,
                "evidence_recall@5": 0.0,
            },
            timings_ms={"total": 300.0, "embed": 30.0},
            usage=simple_usage,
        ),
        _retrieval_record(
            "a-cross",
            "A",
            question_language="zh",
            cross_lingual=True,
            metrics={
                "recall@1": 1.0,
                "recall@3": 1.0,
                "recall@5": 1.0,
                "recall@10": 1.0,
                "mrr@10": 0.5,
                "ndcg@10": 0.6,
                "evidence_recall@5": 1.0,
            },
            timings_ms={"total": 200.0, "embed": 20.0},
        ),
        _retrieval_record(
            "a-error",
            "A",
            error="RuntimeError: broken",
        ),
        _retrieval_record(
            "e-hit",
            "E_full",
            metrics={
                "recall@1": 0.5,
                "recall@3": 0.5,
                "recall@5": 0.5,
                "recall@10": 1.0,
                "mrr@10": 0.25,
                "ndcg@10": 0.5,
                "evidence_recall@5": 0.5,
            },
            timings_ms={"total": 50.0, "embed": 5.0},
            usage=simple_usage,
        ),
        _retrieval_record(
            "e-zero",
            "E_full",
            question="Which missing fact?",
            metrics={
                "recall@1": 0.0,
                "recall@3": 0.0,
                "recall@5": 0.0,
                "recall@10": 0.0,
                "mrr@10": 0.0,
                "ndcg@10": 0.0,
                "evidence_recall@5": 0.0,
            },
            timings_ms={"total": 25.0, "embed": 2.5},
            hits=[
                {
                    "filename": "fr/wrong.pdf",
                    "page": 7,
                    "language": "fr",
                    "relevant": False,
                }
            ],
        ),
    ]
    matrix_usage = {
        "embedding_calls": 1,
        "query_tokens": 5,
        "document_tokens": 5,
        "embedding_tokens": 5,
        "rerank_tokens": 5,
        "llm_input_tokens": 5,
        "llm_output_tokens": 5,
    }
    matrix: list[dict[str, object]] = []
    for question_language in ("en", "fr", "zh"):
        for doc_language in ("en", "fr", "zh"):
            same = question_language == doc_language
            matrix.append(
                _matrix_record(
                    "E_full",
                    question_language,
                    doc_language,
                    recall5=1.0 if same else 0.5,
                    mrr10=1.0 if same else 0.25,
                    usage=matrix_usage
                    if question_language == "en" and doc_language == "en"
                    else None,
                )
            )
    answer_usage = {
        "answer_calls": 1,
        "query_tokens": 10,
        "document_tokens": 10,
        "llm_input_tokens": 20,
        "llm_output_tokens": 10,
    }
    answers = [
        _answer_record(
            "ans-1",
            answerable=True,
            answered=True,
            citation_accuracy=1.0,
            timings_ms={"retrieval": 10.0, "generation": 20.0, "total": 30.0},
            usage=answer_usage,
        ),
        _answer_record(
            "ans-2",
            answerable=True,
            answered=True,
            citation_accuracy=0.0,
            timings_ms={"retrieval": 12.0, "generation": 22.0, "total": 34.0},
        ),
        _answer_record(
            "ans-3",
            answerable=True,
            answered=False,
            citation_accuracy=None,
            timings_ms={"retrieval": 8.0, "generation": 0.0, "total": 8.0},
        ),
        _answer_record(
            "ans-4",
            answerable=False,
            answered=False,
            citation_accuracy=None,
            timings_ms={"retrieval": 9.0, "generation": 0.0, "total": 9.0},
        ),
        _answer_record(
            "ans-5",
            answerable=False,
            answered=True,
            citation_accuracy=None,
            timings_ms={"retrieval": 11.0, "generation": 21.0, "total": 32.0},
        ),
    ]
    return retrieval, matrix, answers


def test_estimate_cost_counts_tokens_calls_and_unknown_prices() -> None:
    retrieval, matrix, answers = _sample_records()
    pricing = {
        "currency": "CNY",
        "embedding": 1.0,
        "rerank": None,
        "llm_input": 2.0,
        "llm_output": None,
    }
    cost = estimate_cost(
        retrieval,
        answer_records=answers,
        pricing=pricing,
        matrix_records=matrix,
    )
    assert cost["currency"] == "CNY"
    assert cost["calls"] == {
        "embedding": 4,
        "translation_llm": 1,
        "rerank": 1,
        "answer_llm": 1,
    }
    assert cost["tokens"]["embedding"] == 35
    assert cost["tokens"]["rerank"] == 35
    assert cost["tokens"]["llm_input"] == 35
    assert cost["tokens"]["llm_output"] == 20
    assert cost["tokens"]["query"] == 45
    assert cost["tokens"]["document"] == 35
    assert cost["costs"]["embedding"] == pytest.approx(35 / 1_000_000)
    assert cost["costs"]["llm_input"] == pytest.approx(70 / 1_000_000)
    assert cost["costs"]["rerank"] is None
    assert cost["costs"]["llm_output"] is None
    assert cost["costs"]["total"] == pytest.approx(105 / 1_000_000)
    assert cost["complete"] is False
    assert cost["missing_prices"] == ["rerank", "llm_output"]

    with pytest.raises(ValueError, match="embedding"):
        estimate_cost(retrieval, pricing={"embedding": "not-a-number"})


def test_aggregate_means_groups_matrix_answers_latency_and_worst() -> None:
    retrieval, matrix, answers = _sample_records()
    pricing = {
        "currency": "CNY",
        "embedding": 1.0,
        "rerank": None,
        "llm_input": 2.0,
        "llm_output": None,
    }
    summary = aggregate(
        {"retrieval": retrieval, "matrix": matrix, "answers": answers},
        pricing=pricing,
        worst_experiment="E_full",
    )

    assert set(summary["experiments"]) == {"A", "E_full"}
    experiment_a = summary["experiments"]["A"]
    assert experiment_a["n"] == 4
    assert experiment_a["n_valid"] == 3
    assert experiment_a["n_errors"] == 1
    recall5_a = experiment_a["metrics"]["recall@5"]
    assert recall5_a["mean"] == pytest.approx(2 / 3)
    assert recall5_a["ci_low"] <= recall5_a["mean"] <= recall5_a["ci_high"]
    assert recall5_a["n"] == 3
    mrr_a = experiment_a["metrics"]["mrr@10"]
    assert mrr_a["mean"] == pytest.approx(0.5)

    same_a = summary["groups"]["same_language"]["A"]
    assert same_a["n_valid"] == 2
    assert same_a["metrics"]["recall@5"]["mean"] == pytest.approx(0.5)
    assert same_a["metrics"]["mrr@10"]["mean"] == pytest.approx(0.5)
    cross_a = summary["groups"]["cross_lingual"]["A"]
    assert cross_a["n_valid"] == 1
    assert cross_a["metrics"]["recall@5"]["mean"] == pytest.approx(1.0)
    assert cross_a["metrics"]["mrr@10"]["mean"] == pytest.approx(0.5)
    assert summary["groups"]["cross_lingual"]["E_full"]["n_valid"] == 0

    assert set(summary["by_question_language"]) == {"en", "zh"}
    assert summary["by_question_language"]["en"]["A"]["n_valid"] == 2
    assert summary["by_question_language"]["zh"]["A"]["metrics"]["recall@5"][
        "mean"
    ] == pytest.approx(1.0)

    assert set(summary["matrix"]) == {"E_full"}
    matrix_summary = summary["matrix"]["E_full"]
    assert matrix_summary["languages"] == ["en", "fr", "zh"]
    assert matrix_summary["doc_languages"] == ["en", "fr", "zh"]
    assert len(matrix_summary["cells"]) == 9
    assert matrix_summary["table"]["en"]["en"]["recall@5"] == pytest.approx(1.0)
    assert matrix_summary["table"]["en"]["en"]["n"] == 1
    assert matrix_summary["table"]["en"]["fr"]["recall@5"] == pytest.approx(0.5)
    assert matrix_summary["table"]["en"]["fr"]["mrr@10"] == pytest.approx(0.25)
    assert matrix_summary["table"]["zh"]["zh"]["n"] == 1

    answers_summary = summary["answers"]
    confusion = answers_summary["refusal_confusion"]
    assert confusion["correct_answer"] == 2
    assert confusion["false_refusal"] == 1
    assert confusion["correct_refusal"] == 1
    assert confusion["false_answer"] == 1
    assert confusion["refusal_accuracy"] == pytest.approx(3 / 5)
    assert confusion["false_refusal_rate"] == pytest.approx(1 / 3)
    assert confusion["false_answer_rate"] == pytest.approx(0.5)
    assert answers_summary["citation_accuracy"]["mean"] == pytest.approx(0.5)
    assert answers_summary["citation_accuracy"]["n"] == 2
    assert answers_summary["citation_coverage"]["answered"] == 2

    latency = summary["latency"]
    assert latency["retrieval"]["p50"]["total"] == pytest.approx(100.0)
    assert latency["retrieval"]["p95"]["total"] == pytest.approx(280.0)
    assert latency["by_experiment"]["A"]["p50_total_ms"] == pytest.approx(200.0)
    assert latency["by_experiment"]["A"]["p95_total_ms"] == pytest.approx(290.0)
    assert latency["by_experiment"]["E_full"]["p50_total_ms"] == pytest.approx(37.5)
    assert latency["answers"]["p50"]["total"] == pytest.approx(30.0)
    assert latency["answers"]["p95"]["total"] > latency["answers"]["p50"]["total"]

    cost = summary["cost"]
    assert cost["calls"]["embedding"] == 4
    assert cost["calls"]["translation_llm"] == 1
    assert cost["calls"]["rerank"] == 1
    assert cost["calls"]["answer_llm"] == 1
    assert cost["tokens"]["embedding"] == 35
    assert cost["tokens"]["rerank"] == 35
    assert cost["tokens"]["llm_input"] == 35
    assert cost["tokens"]["llm_output"] == 20
    assert cost["costs"]["embedding"] == pytest.approx(35 / 1_000_000)
    assert cost["costs"]["rerank"] is None
    assert cost["costs"]["llm_input"] == pytest.approx(70 / 1_000_000)
    assert cost["complete"] is False

    worst = summary["worst_cases"]
    assert [item["case_id"] for item in worst] == ["e-zero", "e-hit"]
    assert worst[0]["expected_files"] == ["en/a.pdf"]
    assert worst[0]["top_hits"][0]["filename"] == "fr/wrong.pdf"
    assert worst[0]["top_hits"][0]["page"] == 7
    assert worst[1]["top_hits"][0]["filename"] == "en/a.pdf"


def test_report_markdown_sections_and_charts() -> None:
    retrieval, matrix, answers = _sample_records()
    summary = aggregate(
        {"retrieval": retrieval, "matrix": matrix, "answers": answers},
        pricing={
            "currency": "CNY",
            "embedding": 1.0,
            "rerank": None,
            "llm_input": 2.0,
            "llm_output": None,
        },
        worst_experiment="E_full",
    )
    meta = {
        "timestamp": "2026-01-02T03:04:05",
        "git_commit": "abc1234",
        "models": {
            "llm": "test-llm",
            "embedding": "test-embedding",
            "reranker": "test-reranker",
            "provider_mode": "mock",
        },
        "chunk_count": 42,
        "case_count": 12,
        "label": "v1",
        "dataset": "atlas_v1.jsonl",
        "modes": ["retrieval", "matrix", "answers"],
        "experiments": ["A", "E_full"],
        "matrix_experiments": ["E_full"],
        "answer_experiment": "E_full",
        "workspace_name": "atlas-corpus",
    }
    markdown = render_markdown(summary, meta)
    for heading in (
        "# Atlas 评估报告",
        "## 运行信息",
        "## 实验对比",
        "## 同语言 vs 跨语言",
        "## 矩阵实验 3×3",
        "## 拒答评估",
        "## 引用准确率",
        "## 延迟",
        "## 成本估算",
        "## 最差的 10 个 case",
    ):
        assert heading in markdown
    assert "abc1234" in markdown
    assert "test-llm" in markdown
    assert "42" in markdown
    assert "12" in markdown
    assert "E_full" in markdown
    assert "fr/wrong.pdf:7" in markdown
    assert "未知（仅 token 数）" in markdown
    assert "Hit@1" in markdown and "nDCG@10" in markdown
    assert "Evidence Recall@5" in markdown

    charts = [
        chart_experiments(summary),
        chart_matrix(summary, "E_full"),
        chart_latency(summary),
    ]
    for chart in charts:
        assert isinstance(chart, bytes)
        assert chart.startswith(PNG_MAGIC)
        assert len(chart) > 100
