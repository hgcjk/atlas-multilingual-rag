"""Shared FastAPI dependencies: database session, current user and ingestion service."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.generation.service import AnswerService
from app.ingestion.pipeline import IngestionService
from app.ingestion.tokenizer import load_tokenizer
from app.models.tables import User
from app.providers.factory import get_embedding, get_llm, get_reranker
from app.retrieval.retriever import Retriever
from app.storage import LocalFileStore
from app.vectorstore.qdrant_store import get_qdrant

DEV_USER_EMAIL = "dev@local"


def get_session() -> Iterator[Session]:
    """Yield a database session and close it when the request finishes."""
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()


def get_current_user(
    session: Annotated[Session, Depends(get_session)],
) -> User:
    """Return the development user, creating it on first use.

    Authentication is out of scope for this milestone; week 6 replaces this
    placeholder with JWT authentication.
    """
    user = session.scalars(select(User).where(User.email == DEV_USER_EMAIL)).first()
    if user is None:
        user = User(email=DEV_USER_EMAIL)
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


@lru_cache
def get_ingestion_service() -> IngestionService:
    """Return the process-wide ingestion service."""
    settings = get_settings()
    return IngestionService(
        session_factory=get_sessionmaker(),
        qdrant=get_qdrant(),
        embedder=get_embedding(),
        tokenizer=load_tokenizer(),
        file_store=LocalFileStore(settings.storage_dir),
        settings=settings,
        contextual_headers=settings.contextual_headers,
    )


@lru_cache
def get_retriever() -> Retriever:
    """Return the process-wide hybrid retriever."""
    return Retriever(
        session_factory=get_sessionmaker(),
        qdrant=get_qdrant(),
        embedder=get_embedding(),
        llm=get_llm(),
        reranker=get_reranker(),
        tokenizer=load_tokenizer(),
        settings=get_settings(),
    )


@lru_cache
def get_answer_service() -> AnswerService:
    """Return the process-wide answer generation service."""
    return AnswerService(
        retriever=get_retriever(),
        llm=get_llm(),
        settings=get_settings(),
    )


SessionDep = Annotated[Session, Depends(get_session)]
CurrentUserDep = Annotated[User, Depends(get_current_user)]
IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]
