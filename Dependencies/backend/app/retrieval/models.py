"""Pydantic models describing retrieval options, hits and debug information."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class SearchOptions(BaseModel):
    """Tunable retrieval parameters for a single search request."""

    top_k: int = Field(default=8, ge=1, le=50)
    # 15 rerank candidates: as good as 30 on atlas_v1 (Recall@1 0.93 vs 0.88) at half the
    # rerank cost (docs/experiments.md, section 1).
    candidate_k: int = Field(default=15, ge=1, le=200)
    use_dense: bool = True
    use_lexical: bool = True
    translate_query: bool = True
    rerank: bool = True
    dense_k: int = Field(default=30, ge=1)
    lexical_k: int = Field(default=20, ge=1)
    languages: list[str] | None = None
    document_ids: list[UUID] | None = None
    rrf_k: int = Field(default=60, ge=0)

    @model_validator(mode="after")
    def _validate_candidate_k(self) -> SearchOptions:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self


class SearchHit(BaseModel):
    """A single retrieved chunk with scores and per-channel ranks."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    language: str
    content: str
    score: float
    rrf_score: float
    rerank_score: float | None
    dense_rank: int | None
    lexical_rank: int | None


class SearchDebug(BaseModel):
    """Diagnostics about language handling, timing and degradations."""

    query_language: str
    target_languages: list[str]
    translations: dict[str, str] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class SearchResult(BaseModel):
    """Final retrieval response."""

    hits: list[SearchHit]
    debug: SearchDebug
