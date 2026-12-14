"""Pydantic models for generated answers and their citations."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.retrieval.models import SearchResult

RefusalReason = Literal["no_hits", "low_score", "model_declined"]


class Citation(BaseModel):
    """A cited evidence chunk referenced as [index] in the answer."""

    index: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    language: str
    snippet: str


class AnswerResult(BaseModel):
    """Final answer with citations, refusal metadata, search diagnostics and timings."""

    answer: str
    answered: bool
    answer_language: str
    citations: list[Citation] = Field(default_factory=list)
    refusal_reason: RefusalReason | None = None
    search: SearchResult
    timings_ms: dict[str, float] = Field(default_factory=dict)
