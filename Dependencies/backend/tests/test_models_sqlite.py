"""Models must also work on SQLite so ingestion/API tests need no Postgres."""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models import Chunk, Document, User, Workspace


def test_models_roundtrip_on_sqlite():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        u = User(email="dev@local")
        w = Workspace(owner=u, name="default")
        d = Document(owner=u, workspace=w, filename="a.pdf", file_hash="h" * 64,
                     detected_languages=["fr", "en"])
        d.chunks.append(Chunk(workspace=w, chunk_index=0, page_number=1, language="fr",
                              content="bonjour"))
        s.add_all([u, w, d])
        s.commit()
        got = s.scalars(select(Document)).one()
        assert got.detected_languages == ["fr", "en"]
        assert got.chunks[0].workspace_id == w.id
