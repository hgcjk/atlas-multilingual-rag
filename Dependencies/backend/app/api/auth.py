"""Authentication endpoints: registration, login and profile management."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.deps import CurrentUserDep, SessionDep
from app.core.config import Settings, get_settings
from app.core.security import create_access_token, hash_password, verify_password
from app.models.tables import User
from app.schemas import LoginRequest, TokenOut, UserOut, UserRegister, UserUpdate

router = APIRouter(prefix="/auth", tags=["auth"])

SettingsDep = Annotated[Settings, Depends(get_settings)]

_INVALID_CREDENTIALS = "Invalid email or password"
_AUTH_HEADERS = {"WWW-Authenticate": "Bearer"}


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegister, session: SessionDep) -> UserOut:
    """Create a new account with email and password."""
    existing = session.scalars(select(User).where(User.email == payload.email)).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        )
    user = User(
        email=payload.email,
        password_hash=hash_password(payload.password),
        preferred_language=payload.preferred_language or "en",
    )
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        ) from exc
    session.refresh(user)
    return UserOut.model_validate(user)


@router.post("/login", response_model=TokenOut)
def login(payload: LoginRequest, session: SessionDep, settings: SettingsDep) -> TokenOut:
    """Exchange email and password for a JWT access token."""
    user = session.scalars(select(User).where(User.email == payload.email)).first()
    if (
        user is None
        or not user.password_hash
        or not verify_password(payload.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=_INVALID_CREDENTIALS,
            headers=_AUTH_HEADERS,
        )
    return TokenOut(
        access_token=create_access_token(user.id, settings),
        expires_in=settings.jwt_expire_minutes * 60,
    )


@router.get("/me", response_model=UserOut)
def read_me(user: CurrentUserDep) -> UserOut:
    """Return the authenticated user's profile."""
    return UserOut.model_validate(user)


@router.patch("/me", response_model=UserOut)
def update_me(payload: UserUpdate, session: SessionDep, user: CurrentUserDep) -> UserOut:
    """Update the authenticated user's preferred language."""
    stored = session.get(User, user.id)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers=_AUTH_HEADERS,
        )
    stored.preferred_language = payload.preferred_language
    session.commit()
    session.refresh(stored)
    return UserOut.model_validate(stored)
