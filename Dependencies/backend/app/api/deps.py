"""Shared FastAPI dependencies: database session, current user and ingestion service."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import InvalidTokenError, decode_access_token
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

_bearer_scheme = HTTPBearer(auto_error=False)


def get_session() -> Iterator[Session]:
    """Yield a database session and close it when the request finishes."""
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()


def get_or_create_dev_user(session: Session) -> User:
    """Return the development user, creating it on first use (for local scripts)."""
    user = session.scalars(select(User).where(User.email == DEV_USER_EMAIL)).first()
    if user is None:
        user = User(email=DEV_USER_EMAIL)
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_user(
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> User:
    """Return the current user, authenticating the Bearer token in jwt mode."""
    if settings.auth_mode == "dev":
        return get_or_create_dev_user(session)
    if credentials is None:
        raise _unauthorized("Not authenticated")
    try:
        user_id = decode_access_token(credentials.credentials, settings)
    except InvalidTokenError as exc:
        raise _unauthorized("Invalid or expired token") from exc
    user = session.get(User, user_id)
    if user is None:
        raise _unauthorized("Invalid or expired token")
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
CurrentUserDep = Annotated[User, Depends(require_user)]
IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
AnswerServiceDep = Annotated[AnswerService, Depends(get_answer_service)]
