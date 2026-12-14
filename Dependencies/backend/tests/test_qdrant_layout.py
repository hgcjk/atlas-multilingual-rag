import warnings

from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.vectorstore.qdrant_store import DENSE, LEXICAL, SPARSE, ensure_collection

warnings.filterwarnings("ignore", message="Payload indexes have no effect")


def test_ensure_collection_layout_and_filtered_lexical_search():
    s = Settings(embedding_dim=8, qdrant_collection="t")
    c = QdrantClient(":memory:")
    assert ensure_collection(c, s) is True
    assert ensure_collection(c, s) is False
    sparse_cfg = c.get_collection("t").config.params.sparse_vectors
    assert sparse_cfg[LEXICAL].modifier == models.Modifier.IDF
    assert SPARSE in sparse_cfg

    def point(i, ws, idx):
        return models.PointStruct(
            id=i,
            vector={DENSE: [0.1] * 8, LEXICAL: models.SparseVector(indices=idx, values=[1.0])},
            payload={"workspace_id": ws, "language": "fr"},
        )

    c.upsert("t", [point(1, "w1", [42]), point(2, "w2", [42])])
    hits = c.query_points(
        "t",
        query=models.SparseVector(indices=[42], values=[1.0]),
        using=LEXICAL,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="workspace_id", match=models.MatchValue(value="w1"))]
        ),
    ).points
    assert [h.id for h in hits] == [1]


def test_outdated_empty_collection_is_recreated():
    s = Settings(embedding_dim=8, qdrant_collection="old")
    c = QdrantClient(":memory:")
    c.create_collection(
        "old", vectors_config={DENSE: models.VectorParams(size=8, distance=models.Distance.COSINE)}
    )
    assert ensure_collection(c, s) is True
    assert LEXICAL in c.get_collection("old").config.params.sparse_vectors
