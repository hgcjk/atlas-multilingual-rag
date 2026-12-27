"""The evaluation must find the indexed knowledge base and refuse to score an empty one."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.models import Chunk, Document, User, Workspace
from scripts import judge_answers, run_eval


@pytest.fixture
def factory() -> sessionmaker:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def add_workspace(factory: sessionmaker, email: str, name: str, chunks: int) -> Workspace:
    with factory() as session:
        user = User(email=email)
        workspace = Workspace(owner=user, name=name)
        document = Document(
            owner=user, workspace=workspace, filename="a.pdf", file_hash=email[0] * 64
        )
        for index in range(chunks):
            document.chunks.append(
                Chunk(workspace=workspace, chunk_index=index, page_number=1, language="fr",
                      content="x", context_header="[Document: a]")
            )
        session.add_all([user, workspace, document])
        session.commit()
        return workspace


def test_finds_knowledge_base_given_to_another_account(factory: sessionmaker) -> None:
    add_workspace(factory, "dev@local", "atlas-corpus-ctx", chunks=0)
    real = add_workspace(factory, "me@example.com", "atlas-corpus-ctx", chunks=3)
    assert run_eval.find_indexed_workspace(factory, "atlas-corpus-ctx") == real.id


def test_missing_or_empty_knowledge_base_stops_before_any_call(
    factory: sessionmaker, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    add_workspace(factory, "dev@local", "atlas-corpus-ctx", chunks=0)
    monkeypatch.setattr(run_eval, "get_sessionmaker", lambda: factory)

    def forbidden() -> None:
        raise AssertionError("no provider may be called")

    monkeypatch.setattr(run_eval, "get_retriever", forbidden)
    monkeypatch.setattr(run_eval, "get_answer_service", forbidden)
    dataset = str(judge_answers.DATASET)
    config = str(judge_answers.ROOT / "evaluation" / "configs" / "experiments.json")
    for name in ("atlas-corpus-ctx", "missing"):
        code = run_eval.main(["--dataset", dataset, "--config", config, "--workspace-name", name])
        assert code == 1
    assert "'atlas-corpus-ctx' (0 chunks)" in capsys.readouterr().out
    with factory() as session:
        assert session.scalar(select(func.count(Workspace.id))) == 1  # none created
