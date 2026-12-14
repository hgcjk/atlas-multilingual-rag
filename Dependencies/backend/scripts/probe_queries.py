"""Sanity probe on the real corpus: a handful of cross-lingual questions with known answers.

Not the evaluation (that needs a labelled set) - just a quick look at whether the right
documents and pages come back, in which language, and how answers look.
Run from backend/: python -m scripts.probe_queries [--workspace-name atlas-corpus]
"""

import argparse
import asyncio
import time

from qdrant_client import models
from sqlalchemy import func, select

from app.api.deps import get_answer_service, get_retriever
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.models.tables import Chunk
from app.retrieval.models import SearchOptions
from app.vectorstore.qdrant_store import get_qdrant
from scripts.ingest_corpus import get_or_create_workspace

# (question, where the answer should be, ask for a full answer?)
PROBES: list[tuple[str, str, bool]] = [
    ("《巴黎协定》要把全球平均气温升幅控制在什么水平？",
     "Paris Agreement, Art. 2 (zh/en/fr)", True),
    ("Quelles pratiques d'IA sont interdites par le règlement européen sur l'IA ?",
     "EU AI Act, Art. 5 (en only) -> fr->en", True),
    ("When do China's interim measures for generative AI services take effect?",
     "生成式人工智能服务管理暂行办法 第二十四条 (zh only) -> en->zh", True),
    ("法国人工智能委员会建议在人工智能领域投入多少公共资金？",
     "French AI Commission report (fr/en) -> zh->fr/en", False),
    ("What does the French Climate and Resilience law change for poorly insulated rental "
     "housing?", "Loi climat dossier de presse (fr only) -> en->fr", False),
    ("Quand la Chine prévoit-elle d'atteindre le pic de ses émissions de CO2 ?",
     "Chinese climate white paper (zh only) -> fr->zh", False),
    ("开放科学的核心价值是什么？", "UNESCO Open Science (zh/en/fr)", False),
    ("What is the minimum wage in France in 2026?", "NOT in corpus -> should refuse", True),
]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace-name", default="atlas-corpus")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    s = get_settings()
    sf = get_sessionmaker()
    _, ws_id, created = get_or_create_workspace(sf, args.workspace_name)
    if created:
        print("workspace did not exist - run the ingestion first")
        return
    with sf() as session:
        n_chunks = session.scalar(select(func.count(Chunk.id)).where(Chunk.workspace_id == ws_id))
    n_points = get_qdrant().count(
        s.qdrant_collection, exact=True,
        count_filter=models.Filter(must=[models.FieldCondition(
            key="workspace_id", match=models.MatchValue(value=str(ws_id)))]),
    ).count
    print(f"integrity: postgres chunks={n_chunks} qdrant points={n_points} "
          f"{'OK' if n_chunks == n_points else 'MISMATCH'}\n")

    retriever, answers = get_retriever(), get_answer_service()
    for q, expected, ask in PROBES:
        print("=" * 100)
        print(f"Q: {q}\n   expected: {expected}")
        t = time.perf_counter()
        res = await retriever.search(ws_id, q, SearchOptions(top_k=args.top_k))
        d = res.debug
        print(f"   query_lang={d.query_language} translations={d.translations} "
              f"warnings={d.warnings} {(time.perf_counter() - t) * 1000:.0f} ms")
        for i, h in enumerate(res.hits, 1):
            print(f"   #{i} {h.score:.3f} dense={h.dense_rank} lex={h.lexical_rank} [{h.language}] "
                  f"{h.filename}:p{h.page_number} | {h.content[:90]!r}")
        if ask:
            a = await answers.answer(ws_id, q)
            cites = ", ".join(f"[{c.index}] {c.filename}:p{c.page_number}" for c in a.citations)
            print(f"   ANSWER (answered={a.answered}, refusal={a.refusal_reason}):\n   "
                  f"{a.answer[:600]}\n   citations: {cites}")


if __name__ == "__main__":
    asyncio.run(main())
