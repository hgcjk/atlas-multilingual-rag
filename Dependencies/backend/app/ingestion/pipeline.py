"""End-to-end document ingestion: storage, parsing, chunking, embedding and indexing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from qdrant_client import QdrantClient, models
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker
from tokenizers import Tokenizer

from app.core.config import Settings
from app.ingestion.chunking import ChunkDraft, chunk_pages
from app.ingestion.headers import build_context_header, with_header
from app.ingestion.language import detect_document_languages, detect_language
from app.ingestion.lexical import lexical_vector
from app.ingestion.parsing import (
    MAX_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    FileTooLargeError,
    UnsupportedFileTypeError,
    file_sha256,
    parse_document,
)
from app.models.tables import Chunk, Document
from app.providers.base import EmbeddingProvider, EmbeddingResult
from app.storage import FileStore
from app.vectorstore.qdrant_store import DENSE, LEXICAL, SPARSE, ChunkPayload

logger = logging.getLogger(__name__)


def _validate_upload(filename: str, data: bytes) -> None:
    """Check upload size and extension before any database or storage write."""
    if len(data) > MAX_FILE_BYTES:
        raise FileTooLargeError(f"File exceeds maximum size of {MAX_FILE_BYTES} bytes")
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file type: {filename}")


class IngestionService:
    """Store, parse, embed and index uploaded documents into Postgres and Qdrant."""

    def __init__(
        self,
        session_factory: sessionmaker,
        qdrant: QdrantClient,
        embedder: EmbeddingProvider,
        tokenizer: Tokenizer,
        file_store: FileStore,
        settings: Settings,
        max_tokens: int = 400,
        overlap_tokens: int = 60,
        embed_batch_size: int = 32,
        upsert_batch_size: int = 64,
        contextual_headers: bool = False,
    ) -> None:
        self._session_factory = session_factory
        self._qdrant = qdrant
        self._embedder = embedder
        self._tokenizer = tokenizer
        self._file_store = file_store
        self._settings = settings
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens
        self._embed_batch_size = embed_batch_size
        self._upsert_batch_size = upsert_batch_size
        self.contextual_headers = contextual_headers

    @staticmethod
    def _storage_key(document_id: UUID, filename: str) -> str:
        return f"{document_id}{Path(filename).suffix.lower()}"

    def register_upload(
        self,
        workspace_id: UUID,
        owner_id: UUID,
        filename: str,
        data: bytes,
        title: str | None = None,
    ) -> tuple[Document, bool]:
        """Validate and store a new upload, de-duplicating by file hash per workspace."""
        _validate_upload(filename, data)
        digest = file_sha256(data)
        normalized_title = title.strip() if title else None
        normalized_title = normalized_title or None
        with self._session_factory() as session:
            existing = session.scalars(
                select(Document).where(
                    Document.workspace_id == workspace_id,
                    Document.file_hash == digest,
                )
            ).first()
            if existing is not None:
                if normalized_title and not existing.title:
                    existing.title = normalized_title
                    session.commit()
                    session.refresh(existing)
                session.expunge(existing)
                return existing, False

            document = Document(
                workspace_id=workspace_id,
                owner_id=owner_id,
                filename=filename,
                title=normalized_title,
                file_hash=digest,
                status="pending",
            )
            session.add(document)
            session.flush()
            self._file_store.save(self._storage_key(document.id, filename), data)
            session.commit()
            session.refresh(document)
            session.expunge(document)
            return document, True

    def _start_processing(
        self, document_id: UUID
    ) -> tuple[UUID, UUID, str, str | None] | None:
        """Mark a document as processing and return workspace, owner, filename and title."""
        with self._session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                return None
            document.status = "processing"
            session.commit()
            return document.workspace_id, document.owner_id, document.filename, document.title

    def _delete_chunks(self, document_id: UUID) -> None:
        with self._session_factory() as session:
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.commit()

    def _delete_qdrant_points(self, document_id: UUID, workspace_id: UUID) -> None:
        self._qdrant.delete(
            collection_name=self._settings.qdrant_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=str(document_id)),
                        ),
                        models.FieldCondition(
                            key="workspace_id",
                            match=models.MatchValue(value=str(workspace_id)),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    def _mark_failed(self, document_id: UUID, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"[:1000]
        try:
            with self._session_factory() as session:
                document = session.get(Document, document_id)
                if document is None:
                    return
                document.status = "failed"
                document.error = message
                session.commit()
        except Exception:
            logger.exception("Failed to mark document %s as failed", document_id)

    def _cleanup_failed(self, document_id: UUID, workspace_id: UUID, exc: Exception) -> None:
        try:
            self._delete_chunks(document_id)
        except Exception:
            logger.exception("Failed to delete chunks for document %s", document_id)
        try:
            self._delete_qdrant_points(document_id, workspace_id)
        except Exception:
            logger.exception("Failed to delete Qdrant points for document %s", document_id)
        self._mark_failed(document_id, exc)

    async def _embed_drafts(
        self,
        drafts: list[ChunkDraft],
        headers: list[str | None],
    ) -> list[EmbeddingResult]:
        embeddings: list[EmbeddingResult] = []
        for start in range(0, len(drafts), self._embed_batch_size):
            batch = drafts[start : start + self._embed_batch_size]
            batch_headers = headers[start : start + self._embed_batch_size]
            texts = [
                with_header(header, draft.content)
                for draft, header in zip(batch, batch_headers, strict=True)
            ]
            results = await self._embedder.embed(texts)
            if len(results) != len(batch):
                raise RuntimeError(
                    f"Embedding provider returned {len(results)} results for {len(batch)} texts"
                )
            embeddings.extend(results)
        return embeddings

    def _build_point(
        self,
        *,
        chunk_id: UUID,
        draft: ChunkDraft,
        context_header: str | None,
        language: str,
        embedding: EmbeddingResult,
        workspace_id: UUID,
        owner_id: UUID,
        document_id: UUID,
    ) -> models.PointStruct:
        vector: dict[str, Any] = {DENSE: embedding.dense}
        lexical_text = with_header(context_header, draft.content)
        lexical_indices, lexical_values = lexical_vector(self._tokenizer, lexical_text)
        if lexical_indices:
            vector[LEXICAL] = models.SparseVector(indices=lexical_indices, values=lexical_values)
        if embedding.sparse is not None:
            sparse_items = sorted(embedding.sparse.items())
            vector[SPARSE] = models.SparseVector(
                indices=[token_id for token_id, _ in sparse_items],
                values=[float(weight) for _, weight in sparse_items],
            )
        payload: ChunkPayload = {
            "chunk_id": str(chunk_id),
            "workspace_id": str(workspace_id),
            "document_id": str(document_id),
            "owner_id": str(owner_id),
            "language": language,
            "page_number": draft.page_number,
            "chunk_index": draft.chunk_index,
        }
        return models.PointStruct(id=str(chunk_id), vector=vector, payload=payload)

    async def process(self, document_id: UUID) -> None:
        """Parse, embed and index a document; failures are recorded, never raised."""
        try:
            started = self._start_processing(document_id)
        except Exception as exc:
            logger.exception("Failed to start processing document %s", document_id)
            self._mark_failed(document_id, exc)
            return
        if started is None:
            logger.warning("Document %s not found; skipping processing", document_id)
            return

        workspace_id, owner_id, filename, title = started
        try:
            data = self._file_store.load(self._storage_key(document_id, filename))
            parsed = parse_document(data, filename)
            drafts = chunk_pages(
                parsed.pages,
                self._tokenizer,
                self._max_tokens,
                self._overlap_tokens,
            )
            document_languages = detect_document_languages([page.text for page in parsed.pages])
            primary_language = document_languages[0] if document_languages else "und"
            languages = [
                draft.language
                if draft.language is not None
                else detect_language(draft.content, fallback=primary_language)
                for draft in drafts
            ]
            headers: list[str | None] = [
                build_context_header(title, filename, language)
                if self.contextual_headers
                else None
                for language in languages
            ]

            # Clear any previous data so re-processing or retrying is idempotent.
            self._delete_chunks(document_id)
            self._delete_qdrant_points(document_id, workspace_id)

            embeddings = await self._embed_drafts(drafts, headers)

            chunk_rows: list[Chunk] = []
            points: list[models.PointStruct] = []
            for draft, embedding, language, header in zip(
                drafts, embeddings, languages, headers, strict=True
            ):
                chunk_id = uuid4()
                chunk_rows.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document_id,
                        workspace_id=workspace_id,
                        chunk_index=draft.chunk_index,
                        page_number=draft.page_number,
                        language=language,
                        content=draft.content,
                        context_header=header,
                        token_count=draft.token_count,
                    )
                )
                points.append(
                    self._build_point(
                        chunk_id=chunk_id,
                        draft=draft,
                        context_header=header,
                        language=language,
                        embedding=embedding,
                        workspace_id=workspace_id,
                        owner_id=owner_id,
                        document_id=document_id,
                    )
                )

            for start in range(0, len(points), self._upsert_batch_size):
                self._qdrant.upsert(
                    collection_name=self._settings.qdrant_collection,
                    points=points[start : start + self._upsert_batch_size],
                    wait=True,
                )

            with self._session_factory() as session:
                document = session.get(Document, document_id)
                if document is None:
                    raise RuntimeError(f"Document {document_id} no longer exists")
                session.add_all(chunk_rows)
                document.status = "indexed"
                document.page_count = parsed.page_count
                document.detected_languages = document_languages
                document.error = None
                session.commit()
        except Exception as exc:
            logger.exception("Ingestion failed for document %s", document_id)
            self._cleanup_failed(document_id, workspace_id, exc)

    async def retry(self, document_id: UUID) -> bool:
        """Reprocess a failed document; return False if it is not in failed state."""
        with self._session_factory() as session:
            document = session.get(Document, document_id)
            if document is None or document.status != "failed":
                return False
        await self.process(document_id)
        return True

    def delete(self, document_id: UUID) -> bool:
        """Delete a document along with its chunks, vectors and stored original file."""
        with self._session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                return False
            workspace_id = document.workspace_id
            filename = document.filename
            self._delete_qdrant_points(document_id, workspace_id)
            self._file_store.delete(self._storage_key(document_id, filename))
            session.delete(document)
            session.commit()
        return True
