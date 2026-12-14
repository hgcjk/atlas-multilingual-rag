"""Hybrid retriever: dense + lexical (translated per language) -> RRF -> rerank."""

from __future__ import annotations

import time
from dataclasses import dataclass
from uuid import UUID

from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker
from tokenizers import Tokenizer

from app.core.config import Settings
from app.ingestion.language import detect_language_with_confidence
from app.ingestion.lexical import lexical_query_vector
from app.models.tables import Chunk, Document
from app.providers.base import EmbeddingProvider, LLMProvider, RerankerProvider
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import SearchDebug, SearchHit, SearchOptions, SearchResult
from app.vectorstore.qdrant_store import DENSE, LEXICAL


@dataclass
class _Candidate:
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    language: str
    content: str
    rrf_score: float
    dense_rank: int | None
    lexical_rank: int | None
    rerank_score: float | None = None


def _rank_map(ids: list[str]) -> dict[str, int]:
    """Map ids to their 1-based rank, using each id's first occurrence."""
    ranks: dict[str, int] = {}
    for rank, item in enumerate(ids, start=1):
        ranks.setdefault(item, rank)
    return ranks


class Retriever:
    """Run hybrid retrieval over a workspace's chunks and Qdrant vectors."""

    def __init__(
        self,
        session_factory: sessionmaker,
        qdrant: QdrantClient,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        reranker: RerankerProvider,
        tokenizer: Tokenizer,
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._qdrant = qdrant
        self._embedder = embedder
        self._llm = llm
        self._reranker = reranker
        self._tokenizer = tokenizer
        self._settings = settings

    @staticmethod
    def _detect_query_language(query: str) -> str:
        language, confidence = detect_language_with_confidence(query)
        if language == "und" or confidence < 0.5:
            return "und"
        return language

    def _target_languages(self, workspace_id: UUID, options: SearchOptions) -> list[str]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(Chunk.language).where(Chunk.workspace_id == workspace_id).distinct()
            ).all()
        languages = {
            str(language).lower()
            for language in rows
            if language is not None and str(language).lower() != "und"
        }
        if options.languages is not None:
            allowed = {language.lower() for language in options.languages}
            languages &= allowed
        return sorted(languages)

    @staticmethod
    def _build_filter(
        workspace_id: UUID,
        options: SearchOptions,
        *,
        language: str | None = None,
        languages: list[str] | None = None,
    ) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(
                key="workspace_id",
                match=models.MatchValue(value=str(workspace_id)),
            )
        ]
        if options.document_ids is not None:
            must.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=[str(doc_id) for doc_id in options.document_ids]),
                )
            )
        if language is not None:
            must.append(
                models.FieldCondition(
                    key="language",
                    match=models.MatchValue(value=language),
                )
            )
        elif languages is not None:
            must.append(
                models.FieldCondition(
                    key="language",
                    match=models.MatchAny(any=list(languages)),
                )
            )
        return models.Filter(must=must)

    @staticmethod
    def _has_empty_document_filter(options: SearchOptions) -> bool:
        return options.document_ids is not None and not options.document_ids

    async def _dense_ids(
        self,
        workspace_id: UUID,
        query: str,
        target_languages: list[str],
        options: SearchOptions,
        timings: dict[str, float],
    ) -> list[str]:
        started = time.perf_counter()
        embedded = await self._embedder.embed_query([query])
        timings["embed"] = (time.perf_counter() - started) * 1000

        query_started = time.perf_counter()
        if self._has_empty_document_filter(options):
            ids: list[str] = []
        elif options.languages is not None and not target_languages:
            ids = []
        else:
            language_filter = target_languages if options.languages is not None else None
            query_filter = self._build_filter(
                workspace_id, options, languages=language_filter
            )
            response = self._qdrant.query_points(
                collection_name=self._settings.qdrant_collection,
                query=embedded[0].dense,
                using=DENSE,
                limit=options.dense_k,
                query_filter=query_filter,
                with_payload=False,
            )
            ids = [str(point.id) for point in response.points]
        timings["dense"] = (time.perf_counter() - query_started) * 1000
        return ids

    async def _lexical_rankings(
        self,
        workspace_id: UUID,
        query: str,
        query_language: str,
        target_languages: list[str],
        options: SearchOptions,
        timings: dict[str, float],
        warnings: list[str],
    ) -> tuple[dict[str, list[str]], dict[str, str]]:
        started = time.perf_counter()
        translations: dict[str, str] = {}
        language_queries: dict[str, str] = {}

        if not options.translate_query:
            if query_language == "und":
                for language in target_languages:
                    language_queries[language] = query
            elif query_language in target_languages:
                language_queries[query_language] = query
        else:
            if query_language in target_languages:
                language_queries[query_language] = query
            needed = [language for language in target_languages if language != query_language]
            if needed:
                translate_started = time.perf_counter()
                try:
                    raw_translations = await self._llm.translate_query(query, needed)
                except Exception as exc:
                    timings["translate"] = (time.perf_counter() - translate_started) * 1000
                    warnings.append(f"translation failed: {exc}")
                    language_queries = {}
                    if query_language != "und" and query_language in target_languages:
                        language_queries[query_language] = query
                else:
                    timings["translate"] = (time.perf_counter() - translate_started) * 1000
                    translations = {
                        language: str(raw_translations[language])
                        for language in needed
                        if language in raw_translations
                    }
                    for language, translated in translations.items():
                        language_queries[language] = translated

        rankings: dict[str, list[str]] = {}
        if not self._has_empty_document_filter(options):
            for language in target_languages:
                text = language_queries.get(language)
                if text is None:
                    continue
                indices, values = lexical_query_vector(self._tokenizer, text)
                if not indices:
                    continue
                response = self._qdrant.query_points(
                    collection_name=self._settings.qdrant_collection,
                    query=models.SparseVector(indices=indices, values=values),
                    using=LEXICAL,
                    limit=options.lexical_k,
                    query_filter=self._build_filter(
                        workspace_id, options, language=language
                    ),
                    with_payload=False,
                )
                rankings[f"lexical:{language}"] = [str(point.id) for point in response.points]
        timings["lexical"] = (time.perf_counter() - started) * 1000
        return rankings, translations

    def _fetch_chunks(
        self, chunk_ids: list[UUID]
    ) -> dict[UUID, tuple[Chunk, str]]:
        with self._session_factory() as session:
            rows = session.execute(
                select(Chunk, Document.filename)
                .join(Document, Chunk.document_id == Document.id)
                .where(Chunk.id.in_(chunk_ids))
            ).all()
        return {chunk.id: (chunk, filename) for chunk, filename in rows}

    async def search(
        self,
        workspace_id: UUID,
        query: str,
        options: SearchOptions | None = None,
    ) -> SearchResult:
        """Search a workspace with hybrid retrieval, returning ranked chunk hits."""
        options = options or SearchOptions()
        stripped = query.strip()
        if not stripped:
            raise ValueError("query must not be empty")
        query = stripped

        search_started = time.perf_counter()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        query_language = self._detect_query_language(query)
        target_languages = self._target_languages(workspace_id, options)

        channel_rankings: dict[str, list[str]] = {}
        if options.use_dense:
            channel_rankings["dense"] = await self._dense_ids(
                workspace_id, query, target_languages, options, timings
            )

        translations: dict[str, str] = {}
        if options.use_lexical:
            lexical_rankings, translations = await self._lexical_rankings(
                workspace_id,
                query,
                query_language,
                target_languages,
                options,
                timings,
                warnings,
            )
            channel_rankings.update(lexical_rankings)

        fused = reciprocal_rank_fusion(channel_rankings, k=options.rrf_k)
        candidates_raw = fused[: options.candidate_k]

        dense_ranks = _rank_map(channel_rankings.get("dense", []))
        lexical_ranks: list[dict[str, int]] = [
            _rank_map(ids)
            for name, ids in channel_rankings.items()
            if name.startswith("lexical:")
        ]

        parsed_ids: list[tuple[str, UUID, float]] = []
        for id_str, rrf_score in candidates_raw:
            try:
                parsed_ids.append((id_str, UUID(id_str), rrf_score))
            except ValueError:
                continue

        fetched = (
            self._fetch_chunks([chunk_id for _, chunk_id, _ in parsed_ids])
            if parsed_ids
            else {}
        )
        candidates: list[_Candidate] = []
        discarded = len(candidates_raw) - len(parsed_ids)
        for id_str, chunk_id, rrf_score in parsed_ids:
            entry = fetched.get(chunk_id)
            if entry is None:
                discarded += 1
                continue
            chunk, filename = entry
            if chunk.workspace_id != workspace_id:
                discarded += 1
                continue
            lexical_rank_values = [
                ranks[id_str] for ranks in lexical_ranks if id_str in ranks
            ]
            candidates.append(
                _Candidate(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    language=chunk.language,
                    content=chunk.content,
                    rrf_score=rrf_score,
                    dense_rank=dense_ranks.get(id_str),
                    lexical_rank=min(lexical_rank_values) if lexical_rank_values else None,
                )
            )
        if discarded:
            warnings.append(
                f"discarded {discarded} candidate(s) missing from database or workspace"
            )

        ordered = candidates
        if options.rerank and candidates:
            rerank_started = time.perf_counter()
            try:
                rerank_results = await self._reranker.rerank(
                    query,
                    [candidate.content for candidate in candidates],
                    top_n=options.top_k,
                )
                timings["rerank"] = (time.perf_counter() - rerank_started) * 1000
                scores_by_index: dict[int, float] = {}
                for result in rerank_results:
                    if 0 <= result.index < len(candidates):
                        scores_by_index[result.index] = float(result.score)
                scored: list[tuple[_Candidate, float, int]] = []
                for index, candidate in enumerate(candidates):
                    if index not in scores_by_index:
                        continue
                    candidate.rerank_score = scores_by_index[index]
                    scored.append((candidate, candidate.rerank_score, index))
                scored.sort(key=lambda item: (-item[1], item[2]))
                ordered = [item[0] for item in scored]
            except Exception as exc:
                timings["rerank"] = (time.perf_counter() - rerank_started) * 1000
                warnings.append(f"rerank failed: {exc}")
                for candidate in candidates:
                    candidate.rerank_score = None
                ordered = candidates

        hits: list[SearchHit] = []
        for candidate in ordered[: options.top_k]:
            score = (
                candidate.rerank_score
                if candidate.rerank_score is not None
                else candidate.rrf_score
            )
            hits.append(
                SearchHit(
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    filename=candidate.filename,
                    page_number=candidate.page_number,
                    chunk_index=candidate.chunk_index,
                    language=candidate.language,
                    content=candidate.content,
                    score=score,
                    rrf_score=candidate.rrf_score,
                    rerank_score=candidate.rerank_score,
                    dense_rank=candidate.dense_rank,
                    lexical_rank=candidate.lexical_rank,
                )
            )

        timings["total"] = (time.perf_counter() - search_started) * 1000
        return SearchResult(
            hits=hits,
            debug=SearchDebug(
                query_language=query_language,
                target_languages=target_languages,
                translations=translations,
                timings_ms=timings,
                warnings=warnings,
            ),
        )
