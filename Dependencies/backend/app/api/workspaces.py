"""Workspace (knowledge base) REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import func, select

from app.api.deps import CurrentUserDep, SessionDep
from app.models.tables import Document, Workspace
from app.schemas import WorkspaceCreate, WorkspaceOut

router = APIRouter(tags=["workspaces"])


@router.post("/workspaces", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
def create_workspace(
    payload: WorkspaceCreate,
    session: SessionDep,
    user: CurrentUserDep,
) -> WorkspaceOut:
    """Create a knowledge base owned by the current user."""
    workspace = Workspace(owner_id=user.id, name=payload.name)
    session.add(workspace)
    session.commit()
    session.refresh(workspace)
    return WorkspaceOut(
        id=workspace.id,
        name=workspace.name,
        created_at=workspace.created_at,
        document_count=0,
    )


@router.get("/workspaces", response_model=list[WorkspaceOut])
def list_workspaces(session: SessionDep, user: CurrentUserDep) -> list[WorkspaceOut]:
    """List the current user's knowledge bases ordered by creation time ascending."""
    workspaces = list(
        session.scalars(
            select(Workspace)
            .where(Workspace.owner_id == user.id)
            .order_by(Workspace.created_at.asc())
        ).all()
    )
    counts: dict = {}
    if workspaces:
        workspace_ids = [workspace.id for workspace in workspaces]
        rows = session.execute(
            select(Document.workspace_id, func.count(Document.id))
            .where(Document.workspace_id.in_(workspace_ids))
            .group_by(Document.workspace_id)
        ).all()
        counts = {workspace_id: count for workspace_id, count in rows}
    return [
        WorkspaceOut(
            id=workspace.id,
            name=workspace.name,
            created_at=workspace.created_at,
            document_count=counts.get(workspace.id, 0),
        )
        for workspace in workspaces
    ]
