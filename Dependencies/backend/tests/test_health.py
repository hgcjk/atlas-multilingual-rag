import pytest
from fastapi.testclient import TestClient

from app.api import health
from app.main import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(health, "check_postgres", lambda: (True, None))
    monkeypatch.setattr(health, "check_qdrant", lambda: (True, None))
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["provider_mode"] == "mock"
    assert body["components"]["postgres"]["ok"] is True


def test_health_degraded_when_qdrant_down(client, monkeypatch):
    monkeypatch.setattr(health, "check_postgres", lambda: (True, None))
    monkeypatch.setattr(health, "check_qdrant", lambda: (False, "ConnectError"))
    r = client.get("/api/health")
    assert r.status_code == 503
    assert r.json()["components"]["qdrant"]["error"] == "ConnectError"


def test_cors_allows_vue_dev_server(client, monkeypatch):
    monkeypatch.setattr(health, "check_postgres", lambda: (True, None))
    monkeypatch.setattr(health, "check_qdrant", lambda: (True, None))
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_openapi_under_api_prefix(client):
    assert client.get("/api/openapi.json").status_code == 200
