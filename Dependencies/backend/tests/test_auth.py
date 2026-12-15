"""Offline tests for password hashing, JWT auth and multi-user isolation."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import deps
from app.core.config import Settings, get_settings
from app.core.security import (
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.db.base import Base
from app.generation.service import AnswerService
from app.ingestion.pipeline import IngestionService
from app.main import create_app
from app.models import Chunk, User
from app.providers.factory import get_llm
from app.providers.mock import MockEmbeddingProvider, MockLLMProvider, MockRerankerProvider
from app.retrieval.retriever import Retriever
from app.storage import InMemoryFileStore
from app.vectorstore.qdrant_store import ensure_collection
from tests.helpers import build_pdf, build_tokenizer

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

SECRET = "test-secret-key-at-least-32-bytes-long!!"
PASSWORD = "correct-horse-battery"

A_TEXT = "Alpha secret astronomy protocol observes distant galaxies with precision."
B_TEXT = "Beta public biology handbook explains cellular respiration clearly."
QUERY = "Beta public biology handbook explains cellular respiration"


def make_settings(**overrides: object) -> Settings:
    """Build isolated JWT settings for tests."""
    values: dict[str, object] = {
        "auth_mode": "jwt",
        "jwt_secret": SECRET,
        "jwt_algorithm": "HS256",
        "jwt_expire_minutes": 30,
    }
    values.update(overrides)
    return Settings(**values)


@dataclass
class AuthEnv:
    app: FastAPI
    client: TestClient
    session_factory: sessionmaker
    settings: Settings
    qdrant: QdrantClient

    def register(self, email: str, password: str = PASSWORD, **extra: object):
        return self.client.post(
            "/api/auth/register",
            json={"email": email, "password": password, **extra},
        )

    def login(self, email: str, password: str = PASSWORD):
        return self.client.post(
            "/api/auth/login", json={"email": email, "password": password}
        )

    def auth_headers(self, email: str, password: str = PASSWORD) -> dict[str, str]:
        response = self.login(email, password)
        assert response.status_code == 200
        return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture
def env() -> Iterator[AuthEnv]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    settings = make_settings(
        provider_mode="mock",
        embedding_dim=16,
        qdrant_collection="auth_test",
    )
    qdrant = QdrantClient(":memory:")
    ensure_collection(qdrant, settings)
    tokenizer = build_tokenizer([A_TEXT.lower(), B_TEXT.lower(), QUERY.lower()])
    embedder = MockEmbeddingProvider(dimension=16)
    service = IngestionService(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        tokenizer=tokenizer,
        file_store=InMemoryFileStore(),
        settings=settings,
        max_tokens=25,
        overlap_tokens=0,
    )
    retriever = Retriever(
        session_factory=session_factory,
        qdrant=qdrant,
        embedder=embedder,
        llm=MockLLMProvider(),
        reranker=MockRerankerProvider(),
        tokenizer=tokenizer,
        settings=settings,
    )

    app = create_app()

    def override_get_session() -> Iterator[Session]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[deps.get_session] = override_get_session
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[deps.get_ingestion_service] = lambda: service
    app.dependency_overrides[deps.get_retriever] = lambda: retriever
    app.dependency_overrides[deps.get_answer_service] = lambda: AnswerService(
        retriever=retriever, llm=MockLLMProvider(), settings=settings
    )
    app.dependency_overrides[get_llm] = lambda: MockLLMProvider()

    client = TestClient(app)
    yield AuthEnv(
        app=app,
        client=client,
        session_factory=session_factory,
        settings=settings,
        qdrant=qdrant,
    )
    app.dependency_overrides.clear()


# --- security helpers -------------------------------------------------------


def test_hash_and_verify_password():
    hashed = hash_password(PASSWORD)
    assert hashed != PASSWORD
    assert hashed.startswith("$2")
    assert verify_password(PASSWORD, hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_long_password_is_prehashed_not_truncated():
    first = "a" * 72 + "first-suffix"
    second = "a" * 72 + "second-suffix"
    hashed = hash_password(first)
    assert verify_password(first, hashed) is True
    assert verify_password(second, hashed) is False

    unicode_password = "é" * 50
    assert len(unicode_password.encode("utf-8")) > 72
    unicode_hash = hash_password(unicode_password)
    assert verify_password(unicode_password, unicode_hash) is True


def test_verify_password_rejects_malformed_hash():
    assert verify_password(PASSWORD, "not-a-bcrypt-hash") is False


def test_create_and_decode_access_token_roundtrip():
    settings = make_settings()
    user_id = uuid4()
    token = create_access_token(user_id, settings)
    assert decode_access_token(token, settings) == user_id
    payload = jwt.decode(token, SECRET, algorithms=["HS256"])
    assert payload["sub"] == str(user_id)
    assert payload["type"] == "access"
    assert "exp" in payload and "iat" in payload


def test_expired_access_token_is_rejected():
    settings = make_settings()
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": now - timedelta(hours=2),
            "exp": now - timedelta(hours=1),
            "type": "access",
        },
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(expired, settings)
    negative_settings = make_settings(jwt_expire_minutes=-5)
    with pytest.raises(InvalidTokenError):
        decode_access_token(create_access_token(uuid4(), negative_settings), settings)


def test_access_token_with_wrong_signature_is_rejected():
    settings = make_settings()
    other_settings = make_settings(jwt_secret="another-secret-key-at-least-32-bytes!")
    token = create_access_token(uuid4(), other_settings)
    with pytest.raises(InvalidTokenError):
        decode_access_token(token, settings)


def test_access_token_with_wrong_type_is_rejected():
    settings = make_settings()
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": now,
            "exp": now + timedelta(minutes=30),
            "type": "refresh",
        },
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(token, settings)


def test_malformed_access_token_is_rejected():
    with pytest.raises(InvalidTokenError):
        decode_access_token("not-a-jwt", make_settings())


# --- auth API ---------------------------------------------------------------


def test_register_returns_user_profile_and_stores_hash(env: AuthEnv):
    response = env.register("User@Example.COM", preferred_language="fr")
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "user@example.com"
    assert body["preferred_language"] == "fr"
    assert UUID(body["id"])
    assert body["created_at"]
    assert "password" not in body
    assert "password_hash" not in body

    with env.session_factory() as session:
        user = session.scalars(select(User).where(User.email == "user@example.com")).one()
        assert user.password_hash is not None
        assert user.password_hash != PASSWORD
        assert verify_password(PASSWORD, user.password_hash)


def test_register_defaults_preferred_language_to_en(env: AuthEnv):
    response = env.register("default@example.com")
    assert response.status_code == 201
    assert response.json()["preferred_language"] == "en"


def test_register_duplicate_email_returns_409(env: AuthEnv):
    assert env.register("dup@example.com").status_code == 201
    duplicate = env.register("DUP@example.com")
    assert duplicate.status_code == 409


@pytest.mark.parametrize(
    "email",
    [
        "not-an-email",
        "missing@domain",
        "two@@example.com",
        "space in@example.com",
        "@example.com",
        "user@.com",
        "",
    ],
)
def test_register_invalid_email_returns_422(env: AuthEnv, email: str):
    assert env.register(email).status_code == 422


@pytest.mark.parametrize("password", ["short", "7chars!", "x" * 129])
def test_register_invalid_password_returns_422(env: AuthEnv, password: str):
    assert env.register("pw@example.com", password=password).status_code == 422


def test_login_returns_bearer_token_and_profile_is_accessible(env: AuthEnv):
    assert env.register("login@example.com").status_code == 201
    response = env.login("Login@Example.com")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"access_token", "token_type", "expires_in"}
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == env.settings.jwt_expire_minutes * 60
    user_id = decode_access_token(body["access_token"], env.settings)

    me = env.client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"}
    )
    assert me.status_code == 200
    assert me.json()["id"] == str(user_id)
    assert me.json()["email"] == "login@example.com"


def test_login_unknown_email_and_wrong_password_return_same_401(env: AuthEnv):
    assert env.register("fail@example.com").status_code == 201
    wrong_password = env.login("fail@example.com", "wrong-password")
    unknown_user = env.login("nobody@example.com", PASSWORD)

    for response in (wrong_password, unknown_user):
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid email or password"
        assert response.headers["www-authenticate"] == "Bearer"


def test_login_user_without_password_hash_returns_401(env: AuthEnv):
    with env.session_factory() as session:
        session.add(User(email="nopass@example.com"))
        session.commit()
    response = env.login("nopass@example.com")
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password"


def test_me_without_token_returns_401_with_challenge_header(env: AuthEnv):
    response = env.client.get("/api/auth/me")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_me_with_invalid_token_returns_401(env: AuthEnv):
    assert env.register("invalid@example.com").status_code == 201
    for header_value in (
        "Bearer not-a-jwt",
        "Bearer",
        create_access_token(uuid4(), env.settings),
    ):
        response = env.client.get(
            "/api/auth/me", headers={"Authorization": header_value}
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"

    wrong_secret_token = create_access_token(
        uuid4(), make_settings(jwt_secret="other-secret-key-at-least-32-bytes!!")
    )
    response = env.client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {wrong_secret_token}"}
    )
    assert response.status_code == 401

    expired = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": datetime.now(UTC) - timedelta(hours=2),
            "exp": datetime.now(UTC) - timedelta(hours=1),
            "type": "access",
        },
        SECRET,
        algorithm="HS256",
    )
    response = env.client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert response.status_code == 401

    missing_user_token = create_access_token(uuid4(), env.settings)
    response = env.client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {missing_user_token}"}
    )
    assert response.status_code == 401


def test_patch_me_updates_preferred_language(env: AuthEnv):
    assert env.register("patch@example.com").status_code == 201
    headers = env.auth_headers("patch@example.com")

    response = env.client.patch(
        "/api/auth/me", json={"preferred_language": "zh"}, headers=headers
    )
    assert response.status_code == 200
    assert response.json()["preferred_language"] == "zh"

    me = env.client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["preferred_language"] == "zh"

    with env.session_factory() as session:
        user = session.scalars(select(User).where(User.email == "patch@example.com")).one()
        assert user.preferred_language == "zh"


@pytest.mark.parametrize("language", ["EN", "e", "englishhh", "zh-cn", "12", ""])
def test_patch_me_invalid_language_returns_422(env: AuthEnv, language: str):
    assert env.register("badlang@example.com").status_code == 201
    headers = env.auth_headers("badlang@example.com")
    response = env.client.patch(
        "/api/auth/me", json={"preferred_language": language}, headers=headers
    )
    assert response.status_code == 422


def test_patch_me_requires_token(env: AuthEnv):
    response = env.client.patch("/api/auth/me", json={"preferred_language": "fr"})
    assert response.status_code == 401


# --- dev mode compatibility -------------------------------------------------


def test_dev_mode_allows_requests_without_token(env: AuthEnv):
    dev_settings = env.settings.model_copy(update={"auth_mode": "dev"})
    env.app.dependency_overrides[get_settings] = lambda: dev_settings

    listing = env.client.get("/api/workspaces")
    assert listing.status_code == 200
    assert listing.json() == []

    created = env.client.post("/api/workspaces", json={"name": "Dev KB"})
    assert created.status_code == 201
    names = [workspace["name"] for workspace in env.client.get("/api/workspaces").json()]
    assert names == ["Dev KB"]

    me = env.client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["email"] == "dev@local"


# --- multi-user isolation ---------------------------------------------------


def test_multi_user_access_isolation(env: AuthEnv):
    assert env.register("alice@example.com").status_code == 201
    assert env.register("bob@example.com").status_code == 201
    alice = env.auth_headers("alice@example.com")
    bob = env.auth_headers("bob@example.com")

    alice_ws = env.client.post("/api/workspaces", json={"name": "Alice KB"}, headers=alice)
    assert alice_ws.status_code == 201
    ws_a = alice_ws.json()["id"]
    bob_ws = env.client.post("/api/workspaces", json={"name": "Bob KB"}, headers=bob)
    assert bob_ws.status_code == 201
    ws_b = bob_ws.json()["id"]

    pdf_a = build_pdf([[(A_TEXT, "helv")]])
    pdf_b = build_pdf([[(B_TEXT, "helv")]])
    upload_a = env.client.post(
        f"/api/workspaces/{ws_a}/documents",
        files={"file": ("alpha.pdf", pdf_a, "application/pdf")},
        headers=alice,
    )
    assert upload_a.status_code == 201
    doc_a = upload_a.json()["document"]["id"]
    upload_b = env.client.post(
        f"/api/workspaces/{ws_b}/documents",
        files={"file": ("beta.pdf", pdf_b, "application/pdf")},
        headers=bob,
    )
    assert upload_b.status_code == 201
    doc_b = upload_b.json()["document"]["id"]

    assert env.client.get(f"/api/documents/{doc_a}", headers=alice).json()["status"] == "indexed"
    assert env.client.get(f"/api/documents/{doc_b}", headers=bob).json()["status"] == "indexed"

    with env.session_factory() as session:
        chunk_a_ids = set(
            session.scalars(select(Chunk.id).where(Chunk.workspace_id == UUID(ws_a))).all()
        )
        chunk_b_ids = set(
            session.scalars(select(Chunk.id).where(Chunk.workspace_id == UUID(ws_b))).all()
        )
    assert chunk_a_ids and chunk_b_ids
    chunk_a_id = next(iter(chunk_a_ids))
    point_count = env.qdrant.count(env.settings.qdrant_collection, exact=True).count
    assert point_count == len(chunk_a_ids) + len(chunk_b_ids)

    # Lists only contain the caller's own workspaces.
    alice_list = env.client.get("/api/workspaces", headers=alice).json()
    bob_list = env.client.get("/api/workspaces", headers=bob).json()
    assert [item["id"] for item in alice_list] == [ws_a]
    assert [item["id"] for item in bob_list] == [ws_b]

    # Bob cannot read, delete, search, chat or translate anything owned by Alice.
    assert env.client.get(f"/api/documents/{doc_a}", headers=bob).status_code == 404
    assert env.client.delete(f"/api/documents/{doc_a}", headers=bob).status_code == 404
    assert (
        env.client.post(f"/api/documents/{doc_a}/retry", headers=bob).status_code == 404
    )
    assert (
        env.client.get(f"/api/workspaces/{ws_a}/documents", headers=bob).status_code == 404
    )
    assert (
        env.client.post(
            f"/api/workspaces/{ws_a}/documents",
            files={"file": ("intrude.pdf", pdf_b, "application/pdf")},
            headers=bob,
        ).status_code
        == 404
    )
    assert (
        env.client.post(
            f"/api/workspaces/{ws_a}/search", json={"query": QUERY}, headers=bob
        ).status_code
        == 404
    )
    assert (
        env.client.post(
            f"/api/workspaces/{ws_a}/chat", json={"question": QUERY}, headers=bob
        ).status_code
        == 404
    )
    assert (
        env.client.post(
            f"/api/workspaces/{ws_a}/chat/stream", json={"question": QUERY}, headers=bob
        ).status_code
        == 404
    )
    assert (
        env.client.get(
            f"/api/chunks/{chunk_a_id}/translation", params={"lang": "zh"}, headers=bob
        ).status_code
        == 404
    )

    # Alice's data is still intact after Bob's failed delete attempt.
    assert env.client.get(f"/api/documents/{doc_a}", headers=alice).status_code == 200
    assert (
        env.client.get(
            f"/api/chunks/{chunk_a_id}/translation", params={"lang": "en"}, headers=alice
        ).status_code
        == 200
    )

    # Searching Bob's workspace only ever returns Bob's chunks.
    search_b = env.client.post(
        f"/api/workspaces/{ws_b}/search", json={"query": QUERY}, headers=bob
    )
    assert search_b.status_code == 200
    hits = search_b.json()["hits"]
    assert hits
    returned_ids = {UUID(hit["chunk_id"]) for hit in hits}
    assert returned_ids <= chunk_b_ids
    assert returned_ids.isdisjoint(chunk_a_ids)
    assert all(hit["document_id"] == doc_b for hit in hits)
    assert all(A_TEXT not in hit["content"] for hit in hits)

    cross_query = env.client.post(
        f"/api/workspaces/{ws_b}/search", json={"query": A_TEXT}, headers=bob
    )
    assert cross_query.status_code == 200
    for hit in cross_query.json()["hits"]:
        assert UUID(hit["chunk_id"]) in chunk_b_ids
