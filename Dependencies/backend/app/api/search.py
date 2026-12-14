"""Retrieval search REST endpoint."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.api.deps import CurrentUserDep, RetrieverDep, SessionDep
from app.models.tables import Workspace
from app.retrieval.models import SearchResult
from app.schemas import SearchRequest

router = APIRouter(tags=["search"])


@router.post("/workspaces/{workspace_id}/search", response_model=SearchResult)
async def search_workspace(
    workspace_id: UUID,
    payload: SearchRequest,
    session: SessionDep,
    user: CurrentUserDep,
    retriever: RetrieverDep,
) -> SearchResult:
    """Search a workspace's indexed chunks with hybrid retrieval."""
    workspace = session.get(Workspace, workspace_id)
    if workspace is None or workspace.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Workspace not found")
    try:
        return await retriever.search(workspace_id, payload.query, payload.options)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Search failed: upstream provider error ({type(exc).__name__})",
        ) from exc
