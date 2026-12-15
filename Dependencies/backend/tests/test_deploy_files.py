"""Static checks for the CI workflow and Docker deployment files (no Docker or network)."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - fall back to text assertions without PyYAML
    yaml = None

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEPENDENCIES_DIR = BACKEND_DIR.parent
REPO_ROOT = DEPENDENCIES_DIR.parent

CI_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
DOCKERFILE_PATH = BACKEND_DIR / "Dockerfile"
ENTRYPOINT_PATH = BACKEND_DIR / "docker-entrypoint.sh"
DOCKERIGNORE_PATH = BACKEND_DIR / ".dockerignore"
COMPOSE_PATH = DEPENDENCIES_DIR / "docker-compose.yml"


def _read(path: Path) -> str:
    assert path.is_file(), f"missing file: {path}"
    return path.read_text(encoding="utf-8")


def _workflow_triggers(workflow: dict) -> dict:
    # PyYAML follows YAML 1.1, where an unquoted `on` key is parsed as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), "workflow has no `on` triggers"
    return triggers


def test_ci_workflow_structure():
    text = _read(CI_PATH)
    if yaml is None:
        assert "on:" in text and "jobs:" in text
        assert "cache-dependency-glob" in text
        return
    workflow = yaml.safe_load(text)
    assert isinstance(workflow, dict)
    triggers = _workflow_triggers(workflow)
    assert "pull_request" in triggers
    push = triggers.get("push")
    assert isinstance(push, dict)
    assert "main" in push.get("branches", [])
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and jobs
    job = next(iter(jobs.values()))
    assert job.get("runs-on") == "ubuntu-latest"


def test_ci_workflow_contains_required_commands():
    text = _read(CI_PATH)
    assert "actions/checkout@v4" in text
    assert "astral-sh/setup-uv@v5" in text
    assert "cache-dependency-glob: Dependencies/backend/uv.lock" in text
    assert "working-directory: Dependencies/backend" in text
    assert "uv python install 3.12" in text
    assert "uv sync --extra dev --extra eval --locked" in text
    assert "uv run ruff check ." in text
    assert "uv run pytest -q -p no:cacheprovider" in text
    assert "PROVIDER_MODE: mock" in text
    assert "AUTH_MODE: jwt" in text
    assert re.search(r"JWT_SECRET:\s*\S+", text)


def test_ci_workflow_env_and_cache():
    text = _read(CI_PATH)
    if yaml is None:
        assert "enable-cache: true" in text
        return
    workflow = yaml.safe_load(text)
    assert isinstance(workflow, dict)
    env: dict = {}
    for job in workflow.get("jobs", {}).values():
        env.update(job.get("env", {}) or {})
    env.update(workflow.get("env", {}) or {})
    assert env.get("PROVIDER_MODE") == "mock"
    assert env.get("AUTH_MODE") == "jwt"
    assert isinstance(env.get("JWT_SECRET"), str) and env["JWT_SECRET"]
    steps = []
    for job in workflow.get("jobs", {}).values():
        steps.extend(job.get("steps", []) or [])
    setup_uv = [s for s in steps if str(s.get("uses", "")).startswith("astral-sh/setup-uv@")]
    assert setup_uv, "setup-uv step missing"
    with_cfg = setup_uv[0].get("with", {}) or {}
    assert with_cfg.get("enable-cache") is True
    assert with_cfg.get("cache-dependency-glob") == "Dependencies/backend/uv.lock"
    runs = [str(s.get("run", "")) for s in steps]
    assert any("ruff check" in run for run in runs)
    assert any("pytest" in run for run in runs)


def test_dockerfile_static_checks():
    text = _read(DOCKERFILE_PATH)
    lines = [line.strip() for line in text.splitlines()]
    assert any(line.startswith("FROM python:3.12-slim") for line in lines)
    assert re.search(r"COPY --from=ghcr\.io/astral-sh/uv:\S+ /uv /bin/uv", text)
    assert "uv sync --locked --no-dev --no-install-project" in text
    for required in ("COPY app/", "COPY alembic/", "alembic.ini", "COPY scripts/"):
        assert required in text, f"Dockerfile should copy {required}"
    assert re.search(r"(?m)^USER\s+(?!root\b|0\b)\S+", text), "Dockerfile must run as non-root"
    assert re.search(r"(?m)^EXPOSE\s+8000\b", text)
    assert "ENTRYPOINT" in text and "docker-entrypoint.sh" in text
    copy_lines = [
        line for line in lines if line.startswith("COPY ") and not line.startswith("COPY --from")
    ]
    assert not any("assets" in line or "data" in line for line in copy_lines)


def test_entrypoint_runs_migrations_then_uvicorn():
    text = _read(ENTRYPOINT_PATH)
    assert "set -e" in text
    assert "alembic upgrade head" in text
    assert "uvicorn app.main:app --host 0.0.0.0 --port 8000" in text
    assert text.index("alembic upgrade head") < text.index("uvicorn app.main:app")


def test_dockerignore_excludes_required_paths():
    entries = {line.strip() for line in _read(DOCKERIGNORE_PATH).splitlines() if line.strip()}
    required = {
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "data/",
        "assets/",
        ".env",
        "tests/",
    }
    assert required <= entries


def _check_compose_text(text: str) -> None:
    assert "api:" in text
    assert 'profiles: ["full"]' in text
    assert "build: ./backend" in text
    assert "env_file: ./backend/.env" in text
    assert "DATABASE_URL: postgresql+psycopg://atlas:atlas@postgres:5432/atlas" in text
    assert "QDRANT_URL: http://qdrant:6333" in text
    assert "condition: service_healthy" in text
    assert ':8000"' in text
    assert "web:" in text and "build: ./frontend" in text
    assert "./backend/assets:/app/assets:ro" in text
    assert "/api/health" in text


def test_compose_api_service():
    text = _read(COMPOSE_PATH)
    if yaml is None:
        _check_compose_text(text)
        return
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    services = data.get("services")
    assert isinstance(services, dict)
    assert "postgres" in services and "qdrant" in services
    api = services.get("api")
    assert isinstance(api, dict)
    assert "full" in api.get("profiles", [])
    assert api.get("build") == "./backend"
    assert api.get("env_file") == "./backend/.env"
    env = api.get("environment", {})
    assert env.get("DATABASE_URL") == "postgresql+psycopg://atlas:atlas@postgres:5432/atlas"
    assert env.get("QDRANT_URL") == "http://qdrant:6333"
    depends_on = api.get("depends_on", {})
    assert isinstance(depends_on, dict)
    for dependency in ("postgres", "qdrant"):
        assert depends_on[dependency].get("condition") == "service_healthy"
    # The API listens on 8000 inside the network; its host port is configurable.
    assert any(str(port).endswith(":8000") for port in api.get("ports", []))
    volumes = api.get("volumes", [])
    assert any(volume.endswith(":ro") for volume in volumes)
    assert any("/app/data" in volume for volume in volumes)
    healthcheck = api.get("healthcheck", {})
    assert "/api/health" in str(healthcheck.get("test", ""))
    assert "api_data" in (data.get("volumes") or {})


def test_compose_web_service_proxies_api():
    text = _read(COMPOSE_PATH)
    if yaml is None:
        assert "build: ./frontend" in text
    else:
        web = yaml.safe_load(text)["services"]["web"]
        assert "full" in web.get("profiles", [])
        assert web.get("build") == "./frontend"
        assert web["depends_on"]["api"]["condition"] == "service_healthy"
    nginx = _read(DEPENDENCIES_DIR / "frontend" / "nginx.conf")
    assert "proxy_pass http://api:8000" in nginx
    assert "proxy_buffering off" in nginx  # SSE answers must stream
    assert "try_files $uri $uri/ /index.html" in nginx
