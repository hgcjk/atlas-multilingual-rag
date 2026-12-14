"""Qdrant collection layout: one point per chunk (point id == chunks.id).

Named vectors
- "dense"   : cloud BGE-M3 dense embedding (cosine, size = EMBEDDING_DIM). Cross-lingual.
- "lexical" : keyword channel. Token-id -> BM25-style TF weight computed locally with the
              BGE-M3 tokenizer; Qdrant applies IDF server-side (Modifier.IDF). NOT cross-lingual:
              queries must be translated into each document language before hitting it.
- "sparse"  : reserved for BGE-M3 learned sparse weights if a backend ever provides them.

Payload (see ChunkPayload) is indexed on workspace_id / document_id / owner_id / language.
Every search MUST filter on workspace_id.
"""

from functools import lru_cache
from typing import TypedDict

from qdrant_client import QdrantClient, models

from app.core.config import Settings, get_settings

DENSE = "dense"
LEXICAL = "lexical"
SPARSE = "sparse"
KEYWORD_INDEXES = ("workspace_id", "document_id", "owner_id", "language")


class ChunkPayload(TypedDict):
    chunk_id: str
    workspace_id: str
    document_id: str
    owner_id: str
    language: str
    page_number: int
    chunk_index: int


@lru_cache
def get_qdrant() -> QdrantClient:
    s = get_settings()
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None, timeout=10)


def _layout_ok(client: QdrantClient, name: str) -> bool:
    info = client.get_collection(name)
    sparse = info.config.params.sparse_vectors or {}
    return LEXICAL in sparse and SPARSE in sparse


def ensure_collection(client: QdrantClient, s: Settings) -> bool:
    """Create (or upgrade an EMPTY outdated) collection. Returns True if (re)created."""
    name = s.qdrant_collection
    if client.collection_exists(name):
        if _layout_ok(client, name):
            return False
        if client.count(name, exact=True).count > 0:
            raise RuntimeError(
                f"Qdrant collection '{name}' has an outdated layout and contains data; "
                "re-index into a new collection instead of upgrading in place."
            )
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: models.VectorParams(size=s.embedding_dim, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            LEXICAL: models.SparseVectorParams(modifier=models.Modifier.IDF),
            SPARSE: models.SparseVectorParams(),
        },
    )
    for field in KEYWORD_INDEXES:
        client.create_payload_index(
            collection_name=name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    return True
