"""Answer generation service: retrieval prechecks, LLM calls, citations and streaming."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import UUID

from app.core.config import Settings
from app.generation.citations import build_citations, strip_invalid_citations
from app.generation.models import AnswerResult
from app.generation.prompts import NO_ANSWER_TOKEN, build_messages, refusal_message
from app.providers.base import LLMProvider
from app.retrieval.models import SearchHit, SearchOptions, SearchResult
from app.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

_TEMPERATURE = 0.1
_NO_CITATIONS_WARNING = "answer has no citations"

RefusalReason = Literal["no_hits", "low_score", "model_declined"]


class AnswerService:
    """Answer questions from workspace evidence with citations and refusal handling."""

    def __init__(self, retriever: Retriever, llm: LLMProvider, settings: Settings) -> None:
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    @staticmethod
    def _resolve_answer_language(requested: str | None, search: SearchResult) -> str:
        if requested is not None and requested.strip():
            return requested.strip().lower()
        query_language = (search.debug.query_language or "").strip().lower()
        if not query_language or query_language == "und":
            return "en"
        return query_language

    def _precheck_refusal(
        self, search: SearchResult, options: SearchOptions
    ) -> RefusalReason | None:
        if not search.hits:
            return "no_hits"
        if options.rerank:
            scores = [hit.rerank_score for hit in search.hits if hit.rerank_score is not None]
            if scores and max(scores) < self._settings.min_evidence_score:
                return "low_score"
        return None

    def _context_hits(self, search: SearchResult) -> list[SearchHit]:
        return search.hits[: self._settings.max_context_chunks]

    @staticmethod
    def _refusal_result(
        search: SearchResult,
        answer_language: str,
        reason: RefusalReason,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
    ) -> AnswerResult:
        return AnswerResult(
            answer=refusal_message(answer_language),
            answered=False,
            answer_language=answer_language,
            citations=[],
            refusal_reason=reason,
            search=search,
            timings_ms={
                "retrieval": retrieval_ms,
                "generation": generation_ms,
                "total": total_ms,
            },
        )

    @staticmethod
    def _finalize_answer(
        raw_answer: str,
        search: SearchResult,
        answer_language: str,
        hits: list[SearchHit],
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
    ) -> AnswerResult:
        answer = strip_invalid_citations(raw_answer, len(hits))
        citations = build_citations(answer, hits)
        if not citations:
            search.debug.warnings.append(_NO_CITATIONS_WARNING)
        return AnswerResult(
            answer=answer,
            answered=True,
            answer_language=answer_language,
            citations=citations,
            refusal_reason=None,
            search=search,
            timings_ms={
                "retrieval": retrieval_ms,
                "generation": generation_ms,
                "total": total_ms,
            },
        )

    async def answer(
        self,
        workspace_id: UUID,
        question: str,
        answer_language: str | None = None,
        options: SearchOptions | None = None,
    ) -> AnswerResult:
        """Retrieve evidence and generate one grounded answer with citations."""
        started = time.perf_counter()
        effective_options = options if options is not None else SearchOptions()
        retrieval_started = time.perf_counter()
        search = await self._retriever.search(workspace_id, question, options)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        language = self._resolve_answer_language(answer_language, search)
        reason = self._precheck_refusal(search, effective_options)
        if reason is not None:
            total_ms = (time.perf_counter() - started) * 1000
            return self._refusal_result(search, language, reason, retrieval_ms, 0.0, total_ms)

        hits = self._context_hits(search)
        messages = build_messages(question, hits, language)
        generation_started = time.perf_counter()
        raw_answer = await self._llm.generate(messages, temperature=_TEMPERATURE)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        total_ms = (time.perf_counter() - started) * 1000

        if raw_answer.strip() == NO_ANSWER_TOKEN:
            return self._refusal_result(
                search, language, "model_declined", retrieval_ms, generation_ms, total_ms
            )
        return self._finalize_answer(
            raw_answer,
            search,
            language,
            hits,
            retrieval_ms,
            generation_ms,
            total_ms,
        )

    async def answer_stream(
        self,
        workspace_id: UUID,
        question: str,
        answer_language: str | None = None,
        options: SearchOptions | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream retrieval diagnostics, answer tokens and the final result event."""
        started = time.perf_counter()
        effective_options = options if options is not None else SearchOptions()
        retrieval_started = time.perf_counter()
        search = await self._retriever.search(workspace_id, question, options)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        language = self._resolve_answer_language(answer_language, search)
        yield {
            "type": "retrieval",
            "search": search.model_dump(mode="json"),
            "answer_language": language,
        }

        reason = self._precheck_refusal(search, effective_options)
        if reason is not None:
            total_ms = (time.perf_counter() - started) * 1000
            result = self._refusal_result(search, language, reason, retrieval_ms, 0.0, total_ms)
            yield {"type": "done", "result": result.model_dump(mode="json")}
            return

        hits = self._context_hits(search)
        messages = build_messages(question, hits, language)
        generation_started = time.perf_counter()
        chunks: list[str] = []
        buffer = ""
        released = False
        try:
            async for delta in self._llm.stream(messages, temperature=_TEMPERATURE):
                if not delta:
                    continue
                chunks.append(delta)
                if released:
                    yield {"type": "token", "text": delta}
                    continue
                buffer += delta
                candidate = buffer.strip()
                if not candidate:
                    continue
                if candidate == NO_ANSWER_TOKEN or NO_ANSWER_TOKEN.startswith(candidate):
                    continue
                released = True
                text = buffer
                buffer = ""
                yield {"type": "token", "text": text}
        except Exception as exc:
            logger.exception("Answer generation failed")
            detail = str(exc).splitlines()[0][:200] if str(exc) else ""
            message = f"Generation failed: {type(exc).__name__}"
            yield {"type": "error", "message": f"{message}: {detail}" if detail else message}
            return

        generation_ms = (time.perf_counter() - generation_started) * 1000
        full_text = "".join(chunks)
        if not released and full_text.strip() == NO_ANSWER_TOKEN:
            total_ms = (time.perf_counter() - started) * 1000
            result = self._refusal_result(
                search, language, "model_declined", retrieval_ms, generation_ms, total_ms
            )
            yield {"type": "done", "result": result.model_dump(mode="json")}
            return
        if not released and buffer:
            yield {"type": "token", "text": buffer}
        total_ms = (time.perf_counter() - started) * 1000
        result = self._finalize_answer(
            full_text,
            search,
            language,
            hits,
            retrieval_ms,
            generation_ms,
            total_ms,
        )
        yield {"type": "done", "result": result.model_dump(mode="json")}
