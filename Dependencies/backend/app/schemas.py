"""Pydantic request/response models for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.retrieval.models import SearchOptions


class WorkspaceCreate(BaseModel):
    """Payload for creating a knowledge base."""

    model_config = ConfigDict(from_attributes=True)

    name: str = Field(min_length=1, max_length=200)

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class WorkspaceOut(BaseModel):
    """Knowledge base as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    created_at: datetime
    document_count: int


class DocumentOut(BaseModel):
    """Document metadata as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    workspace_id: UUID
    filename: str
    status: Literal["pending", "processing", "indexed", "failed"]
    error: str | None
    page_count: int | None
    detected_languages: list[str]
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class UploadResult(BaseModel):
    """Result of an upload: the document plus whether it was newly created."""

    model_config = ConfigDict(from_attributes=True)

    document: DocumentOut
    created: bool


class SearchRequest(BaseModel):
    """Payload for a workspace retrieval search."""

    query: str = Field(min_length=1, max_length=2000)
    options: SearchOptions = Field(default_factory=SearchOptions)

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class ChatRequest(BaseModel):
    """Payload for a chat question against a workspace."""

    question: str = Field(min_length=1, max_length=2000)
    answer_language: str | None = Field(default=None, pattern=r"^[a-z]{2,8}$")
    options: SearchOptions = Field(default_factory=SearchOptions)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class ChunkTranslationOut(BaseModel):
    """Translation of a cited chunk in the requested target language."""

    chunk_id: UUID
    target_language: str
    source_language: str
    content: str
    cached: bool
