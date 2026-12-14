from fastapi import APIRouter, Response, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text

from app.core.config import get_settings

router = APIRouter(tags=["health"])


def check_postgres() -> tuple[bool, str | None]:
    from app.db.session import get_engine

    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, None
    except Exception as exc:  # noqa: BLE001 - surface any connectivity error
        return False, f"{type(exc).__name__}: {exc}"[:300]


def check_qdrant() -> tuple[bool, str | None]:
    from app.vectorstore.qdrant_store import get_qdrant

    try:
        get_qdrant().get_collections()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"[:300]


@router.get("/health")
async def health(response: Response) -> dict:
    s = get_settings()
    pg_ok, pg_err = await run_in_threadpool(check_postgres)
    qd_ok, qd_err = await run_in_threadpool(check_qdrant)
    healthy = pg_ok and qd_ok
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if healthy else "degraded",
        "provider_mode": s.provider_mode,
        "components": {
            "postgres": {"ok": pg_ok, "error": pg_err},
            "qdrant": {"ok": qd_ok, "error": qd_err},
        },
    }
