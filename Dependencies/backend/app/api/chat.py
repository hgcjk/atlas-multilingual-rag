"""Grounded chat endpoints: JSON answers and SSE token streaming."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import date, datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import AnswerServiceDep, CurrentUserDep, SessionDep
from app.generation.models import AnswerResult
from app.generation.service import AnswerService
from app.models.tables import Workspace
from app.schemas import ChatRequest

router = APIRouter(tags=["chat"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _format_sse_event(event: dict[str, Any]) -> str:
    """Serialize one event dict into the SSE wire format."""
    payload = json.dumps(event, ensure_ascii=False, default=_json_default)
    return f"event: {event['type']}\ndata: {payload}\n\n"


def _ensure_owned_workspace(session: Session, workspace_id: UUID, user_id: UUID) -> None:
    workspace = session.get(Workspace, workspace_id)
    if workspace is None or workspace.owner_id != user_id:
        raise HTTPException(status_code=404, detail="Workspace not found")


@router.post("/workspaces/{workspace_id}/chat", response_model=AnswerResult)
async def chat_workspace(
    workspace_id: UUID,
    payload: ChatRequest,
    session: SessionDep,
    user: CurrentUserDep,
    service: AnswerServiceDep,
) -> AnswerResult:
    """Answer a question from a workspace's evidence with citations."""
    _ensure_owned_workspace(session, workspace_id, user.id)
    try:
        return await service.answer(
            workspace_id,
            payload.question,
            answer_language=payload.answer_language,
            options=payload.options,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Chat failed: upstream provider error ({type(exc).__name__})",
        ) from exc


async def _stream_sse(
    service: AnswerService,
    workspace_id: UUID,
    payload: ChatRequest,
) -> AsyncIterator[str]:
    try:
        async for event in service.answer_stream(
            workspace_id,
            payload.question,
            answer_language=payload.answer_language,
            options=payload.options,
        ):
            yield _format_sse_event(event)
    except Exception as exc:
        yield _format_sse_event(
            {
                "type": "error",
                "message": (
                    f"Chat failed: upstream provider error ({type(exc).__name__})"
                ),
            }
        )


@router.post("/workspaces/{workspace_id}/chat/stream")
async def chat_workspace_stream(
    workspace_id: UUID,
    payload: ChatRequest,
    session: SessionDep,
    user: CurrentUserDep,
    service: AnswerServiceDep,
) -> StreamingResponse:
    """Stream retrieval diagnostics, answer tokens and the final result as SSE."""
    _ensure_owned_workspace(session, workspace_id, user.id)
    return StreamingResponse(
        _stream_sse(service, workspace_id, payload),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
