"""Password hashing and JWT access token helpers."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from uuid import UUID

import bcrypt
import jwt

from app.core.config import Settings

_BCRYPT_MAX_BYTES = 72
_TOKEN_TYPE = "access"


class InvalidTokenError(Exception):
    """Raised when an access token is malformed, expired or has the wrong signature."""


def _password_bytes(password: str) -> bytes:
    """Return the bcrypt input bytes, pre-hashing passwords longer than 72 bytes."""
    raw = password.encode("utf-8")
    if len(raw) > _BCRYPT_MAX_BYTES:
        return hashlib.sha256(raw).digest()
    return raw


def hash_password(password: str) -> str:
    """Hash a password with bcrypt (SHA-256 pre-hash above 72 bytes)."""
    return bcrypt.hashpw(_password_bytes(password), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    """Return whether a plain-text password matches a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(_password_bytes(password), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(user_id: UUID, settings: Settings) -> str:
    """Create a signed JWT access token for a user."""
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
        "type": _TOKEN_TYPE,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> UUID:
    """Validate a JWT access token and return the user id it belongs to."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError("Invalid or expired token") from exc
    if payload.get("type") != _TOKEN_TYPE:
        raise InvalidTokenError("Invalid token type")
    subject = payload.get("sub")
    if not isinstance(subject, str):
        raise InvalidTokenError("Invalid token subject")
    try:
        return UUID(subject)
    except ValueError as exc:
        raise InvalidTokenError("Invalid token subject") from exc
