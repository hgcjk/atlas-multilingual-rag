"""Hybrid retriever: dense + lexical (translated per language) -> RRF -> rerank."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from uuid import UUID

from qdrant_client import QdrantClient, models
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker
from tokenizers import Tokenizer

from app.core.config import Settings
from app.ingestion.headers import with_header
from app.ingestion.language import detect_language_among, detect_language_with_confidence
from app.ingestion.lexical import lexical_query_vector
from app.models.tables import Chunk, Document
from app.providers.base import EmbeddingProvider, EmbeddingResult, LLMProvider, RerankerProvider
from app.retrieval.cache import TTLCache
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
    context_header: str | None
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
        embedding_cache: TTLCache[EmbeddingResult] | None = None,
        translation_cache: TTLCache[dict[str, str]] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._qdrant = qdrant
        self._embedder = embedder
        self._llm = llm
        self._reranker = reranker
        self._tokenizer = tokenizer
        self._settings = settings
        self._embedding_cache = embedding_cache if embedding_cache is not None else TTLCache()
        self._translation_cache = (
            translation_cache if translation_cache is not None else TTLCache()
        )

    def clear_caches(self) -> None:
        """Clear the in-process query embedding and translation caches."""
        self._embedding_cache.clear()
        self._translation_cache.clear()

    @staticmethod
    def _detect_query_language(query: str, target_languages: list[str] | None = None) -> str:
        language, confidence = detect_language_with_confidence(query)
        if language != "und" and confidence >= 0.5:
            return language
        candidates = set(target_languages or []) | {"en", "fr", "zh"}
        detected, _ = detect_language_among(query, candidates)
        return detected if detected != "und" else "und"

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

    @staticmethod
    def _needed_translation_languages(
        query_language: str,
        target_languages: list[str],
        options: SearchOptions,
    ) -> list[str]:
        if not options.use_lexical or not options.translate_query:
            return []
        return [language for language in target_languages if language != query_language]

    async def _embedding_for_query(
        self, query: str, timings: dict[str, float]
    ) -> EmbeddingResult:
        started = time.perf_counter()
        cached = self._embedding_cache.get(query)
        if cached is not None:
            timings["embed"] = (time.perf_counter() - started) * 1000
            return cached
        embedded = await self._embedder.embed_query([query])
        timings["embed"] = (time.perf_counter() - started) * 1000
        result = embedded[0]
        self._embedding_cache.set(query, result)
        return result

    def _translation_looks_valid(
        self,
        query: str,
        query_language: str,
        target_language: str,
        translation: str | None,
    ) -> bool:
        if translation is None or not translation.strip():
            return False
        if translation.strip() == query.strip():
            return False
        # Fake providers (mock mode) cannot translate, so language checks would always fail.
        if not getattr(self._llm, "produces_real_translations", True):
            return True
        detected, confidence = detect_language_among(
            translation, {target_language, query_language}
        )
        if detected != "und" and detected != target_language and confidence >= 0.5:
            return False
        return True

    async def _translations_for_query(
        self,
        query: str,
        needed_languages: list[str],
        query_language: str,
        timings: dict[str, float],
        warnings: list[str],
    ) -> tuple[dict[str, str], bool]:
        cache_key = (query, tuple(sorted(needed_languages)))
        started = time.perf_counter()
        cached = self._translation_cache.get(cache_key)
        if cached is not None and all(language in cached for language in needed_languages):
            timings["translate"] = (time.perf_counter() - started) * 1000
            return dict(cached), False
        try:
            raw_translations = await self._llm.translate_query(query, needed_languages)
        except Exception as exc:
            timings["translate"] = (time.perf_counter() - started) * 1000
            warnings.append(f"translation failed: {exc}")
            return {}, True

        translations: dict[str, str] = {}
        failed_languages: list[str] = []
        for language in needed_languages:
            candidate = raw_translations.get(language)
            text = None if candidate is None else str(candidate)
            if text is not None and self._translation_looks_valid(
                query, query_language, language, text
            ):
                translations[language] = text
            else:
                failed_languages.append(language)

        if failed_languages:
            try:
                retry_translations = await self._llm.translate_query(
                    query, list(failed_languages)
                )
            except Exception as exc:
                warnings.append(f"translation failed: {exc}")
                retry_translations = {}
            for language in failed_languages:
                candidate = retry_translations.get(language)
                text = None if candidate is None else str(candidate)
                if text is not None and self._translation_looks_valid(
                    query, query_language, language, text
                ):
                    translations[language] = text
                else:
                    warnings.append(
                        f"translation to {language} looks wrong; "
                        f"lexical channel skipped for {language}"
                    )

        timings["translate"] = (time.perf_counter() - started) * 1000
        if translations:
            self._translation_cache.set(cache_key, dict(translations))
        return translations, False

    def _dense_ids_from_embedding(
        self,
        workspace_id: UUID,
        embedded: EmbeddingResult,
        target_languages: list[str],
        options: SearchOptions,
        timings: dict[str, float],
    ) -> list[str]:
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
                query=embedded.dense,
                using=DENSE,
                limit=options.dense_k,
                query_filter=query_filter,
                with_payload=False,
            )
            ids = [str(point.id) for point in response.points]
        timings["dense"] = (time.perf_counter() - query_started) * 1000
        return ids

    @staticmethod
    def _build_language_queries(
        query: str,
        query_language: str,
        target_languages: list[str],
        options: SearchOptions,
        translations: dict[str, str],
        translation_failed: bool,
    ) -> dict[str, str]:
        language_queries: dict[str, str] = {}
        if not options.translate_query:
            if query_language == "und":
                for language in target_languages:
                    language_queries[language] = query
            elif query_language in target_languages:
                language_queries[query_language] = query
            return language_queries
        if query_language in target_languages:
            language_queries[query_language] = query
        if translation_failed:
            language_queries = {}
            if query_language != "und" and query_language in target_languages:
                language_queries[query_language] = query
            return language_queries
        for language, translated in translations.items():
            language_queries[language] = translated
        return language_queries

    def _lexical_rankings_for_queries(
        self,
        workspace_id: UUID,
        target_languages: list[str],
        options: SearchOptions,
        language_queries: dict[str, str],
    ) -> dict[str, list[str]]:
        rankings: dict[str, list[str]] = {}
        if self._has_empty_document_filter(options):
            return rankings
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
                query_filter=self._build_filter(workspace_id, options, language=language),
                with_payload=False,
            )
            rankings[f"lexical:{language}"] = [str(point.id) for point in response.points]
        return rankings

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

        target_languages = self._target_languages(workspace_id, options)
        query_language = self._detect_query_language(query, target_languages)
        needed_languages = self._needed_translation_languages(
            query_language, target_languages, options
        )
        translate_requested = (
            options.use_lexical and options.translate_query and bool(needed_languages)
        )

        channel_rankings: dict[str, list[str]] = {}
        translations: dict[str, str] = {}
        translation_failed = False

        if options.use_dense and translate_requested:
            lexical_started = time.perf_counter()
            embed_result, translate_result = await asyncio.gather(
                self._embedding_for_query(query, timings),
                self._translations_for_query(
                    query, needed_languages, query_language, timings, warnings
                ),
                return_exceptions=True,
            )
            if isinstance(embed_result, BaseException):
                raise embed_result
            if isinstance(translate_result, BaseException):
                raise translate_result
            translations, translation_failed = translate_result
            language_queries = self._build_language_queries(
                query,
                query_language,
                target_languages,
                options,
                translations,
                translation_failed,
            )
            lexical_rankings = self._lexical_rankings_for_queries(
                workspace_id, target_languages, options, language_queries
            )
            timings["lexical"] = (time.perf_counter() - lexical_started) * 1000
            channel_rankings["dense"] = self._dense_ids_from_embedding(
                workspace_id, embed_result, target_languages, options, timings
            )
            channel_rankings.update(lexical_rankings)
        else:
            if options.use_dense:
                embedded = await self._embedding_for_query(query, timings)
                channel_rankings["dense"] = self._dense_ids_from_embedding(
                    workspace_id, embedded, target_languages, options, timings
                )
            if options.use_lexical:
                lexical_started = time.perf_counter()
                if translate_requested:
                    translations, translation_failed = await self._translations_for_query(
                        query, needed_languages, query_language, timings, warnings
                    )
                language_queries = self._build_language_queries(
                    query,
                    query_language,
                    target_languages,
                    options,
                    translations,
                    translation_failed,
                )
                lexical_rankings = self._lexical_rankings_for_queries(
                    workspace_id, target_languages, options, language_queries
                )
                timings["lexical"] = (time.perf_counter() - lexical_started) * 1000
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
                    context_header=chunk.context_header,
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
                    [
                        with_header(candidate.context_header, candidate.content)
                        for candidate in candidates
                    ],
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
