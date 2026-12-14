"""Document upload, listing, detail, delete and retry REST endpoints."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Response, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import CurrentUserDep, IngestionServiceDep, SessionDep
from app.ingestion.parsing import FileTooLargeError, UnsupportedFileTypeError
from app.models.tables import Chunk, Document, Workspace
from app.schemas import DocumentOut, UploadResult

router = APIRouter(tags=["documents"])


def _get_owned_workspace(session: Session, workspace_id: UUID, user_id: UUID) -> Workspace | None:
    workspace = session.get(Workspace, workspace_id)
    if workspace is None or workspace.owner_id != user_id:
        return None
    return workspace


def _get_owned_document(session: Session, document_id: UUID, user_id: UUID) -> Document | None:
    return session.scalars(
        select(Document)
        .join(Workspace, Document.workspace_id == Workspace.id)
        .where(Document.id == document_id, Workspace.owner_id == user_id)
    ).first()


def _chunk_count(session: Session, document_id: UUID) -> int:
    return session.scalar(
        select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
    ) or 0


def _chunk_counts(session: Session, document_ids: list[UUID]) -> dict[UUID, int]:
    if not document_ids:
        return {}
    rows = session.execute(
        select(Chunk.document_id, func.count(Chunk.id))
        .where(Chunk.document_id.in_(document_ids))
        .group_by(Chunk.document_id)
    ).all()
    return {document_id: count for document_id, count in rows}


def _to_document_out(document: Document, chunk_count: int) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        workspace_id=document.workspace_id,
        filename=document.filename,
        status=document.status,
        error=document.error,
        page_count=document.page_count,
        detected_languages=list(document.detected_languages or []),
        chunk_count=chunk_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


@router.post(
    "/workspaces/{workspace_id}/documents",
    response_model=UploadResult,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    workspace_id: UUID,
    background_tasks: BackgroundTasks,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    session: SessionDep,
    user: CurrentUserDep,
    service: IngestionServiceDep,
) -> UploadResult:
    """Upload a document; duplicate uploads return the existing document with 200."""
    if _get_owned_workspace(session, workspace_id, user.id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found")

    data = await file.read()
    try:
        document, created = service.register_upload(
            workspace_id, user.id, file.filename or "", data
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail="Unsupported file type") from exc
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail="File is too large") from exc

    result = UploadResult(
        document=_to_document_out(document, _chunk_count(session, document.id)),
        created=created,
    )
    if created:
        background_tasks.add_task(service.process, document.id)
    else:
        response.status_code = status.HTTP_200_OK
    return result


@router.get("/workspaces/{workspace_id}/documents", response_model=list[DocumentOut])
def list_documents(
    workspace_id: UUID,
    session: SessionDep,
    user: CurrentUserDep,
) -> list[DocumentOut]:
    """List documents in a workspace ordered by creation time descending."""
    if _get_owned_workspace(session, workspace_id, user.id) is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    documents = list(
        session.scalars(
            select(Document)
            .where(Document.workspace_id == workspace_id)
            .order_by(Document.created_at.desc())
        ).all()
    )
    counts = _chunk_counts(session, [document.id for document in documents])
    return [_to_document_out(document, counts.get(document.id, 0)) for document in documents]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: UUID,
    session: SessionDep,
    user: CurrentUserDep,
) -> DocumentOut:
    """Return a single document owned by the current user."""
    document = _get_owned_document(session, document_id, user.id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return _to_document_out(document, _chunk_count(session, document_id))


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: UUID,
    session: SessionDep,
    user: CurrentUserDep,
    service: IngestionServiceDep,
) -> Response:
    """Delete a document together with its chunks, vectors and stored file."""
    document = _get_owned_document(session, document_id, user.id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if not service.delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/documents/{document_id}/retry",
    response_model=DocumentOut,
    status_code=status.HTTP_202_ACCEPTED,
)
def retry_document(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    session: SessionDep,
    user: CurrentUserDep,
    service: IngestionServiceDep,
) -> DocumentOut:
    """Schedule reprocessing of a failed document."""
    document = _get_owned_document(session, document_id, user.id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if document.status != "failed":
        raise HTTPException(status_code=409, detail="Only failed documents can be retried")
    result = _to_document_out(document, _chunk_count(session, document_id))
    background_tasks.add_task(service.retry, document_id)
    return result
