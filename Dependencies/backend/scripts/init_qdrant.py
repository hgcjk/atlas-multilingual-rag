"""Create the Qdrant collection (dense + sparse + payload indexes).

Run: python -m scripts.init_qdrant
"""

from app.core.config import get_settings
from app.vectorstore.qdrant_store import ensure_collection, get_qdrant

if __name__ == "__main__":
    s = get_settings()
    created = ensure_collection(get_qdrant(), s)
    print(f"collection '{s.qdrant_collection}': {'created' if created else 'already exists'}")
