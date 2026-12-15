import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, chat, chunks, documents, health, search, workspaces
from app.core.config import get_settings
from app.vectorstore.qdrant_store import ensure_collection, get_qdrant

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Best-effort Qdrant collection setup on startup; never block startup."""
    settings = get_settings()
    try:
        ensure_collection(get_qdrant(), settings)
    except Exception as exc:  # noqa: BLE001 - startup must continue when Qdrant is down
        logger.warning("Could not ensure Qdrant collection on startup: %s", exc)
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="Atlas API",
        description="Multilingual RAG Platform with Retrieval Evaluation",
        version="0.1.0",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(workspaces.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(search.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    app.include_router(chunks.router, prefix="/api")
    app.include_router(auth.router, prefix="/api")
    return app


app = create_app()
