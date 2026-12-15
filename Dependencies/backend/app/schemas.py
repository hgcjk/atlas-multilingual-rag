"""Pydantic request/response models for the REST API."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.retrieval.models import SearchOptions

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_LANGUAGE_PATTERN = r"^[a-z]{2,8}$"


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


class UserOut(BaseModel):
    """User profile as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    preferred_language: str
    created_at: datetime


class UserRegister(BaseModel):
    """Payload for creating an account."""

    email: str = Field(max_length=320)
    password: str = Field(min_length=8, max_length=128)
    preferred_language: str | None = Field(default=None, pattern=_LANGUAGE_PATTERN)

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if not _EMAIL_PATTERN.match(normalized):
                raise ValueError("Invalid email address")
            return normalized
        return value


class LoginRequest(BaseModel):
    """Payload for logging in with email and password."""

    email: str
    password: str

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class TokenOut(BaseModel):
    """JWT access token response."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserUpdate(BaseModel):
    """Payload for updating the current user's profile."""

    preferred_language: str = Field(pattern=_LANGUAGE_PATTERN)
