"""Fill missing parallel-language evidence in a draft CSV and add review hints.

The drafting tool aligns quotes across languages by looking at nearby pages only, which fails
when page numbering drifts between language versions (e.g. the Chinese Paris Agreement has
20 pages vs 27 in English). This script finds candidates with the retriever instead
(search restricted to the target document), asks the LLM to align the quote, validates it
verbatim, and writes `<draft>_realigned.csv` with an extra `review_hint` column.

Run from backend/: python -m scripts.realign_drafts [draft.csv]   (default: newest draft)
"""

import argparse
import asyncio
import csv
import re
import sys
from pathlib import Path
from uuid import UUID

from app.api.deps import get_retriever
from app.providers.factory import get_llm
from app.retrieval.models import SearchOptions
from scripts.draft_questions import (
    CSV_COLUMNS,
    ContentChunk,
    DraftStats,
    align_evidence_for_language,
    find_workspace_id,
    load_corpus_documents,
)
from scripts.ingest_corpus import parse_sources_table

DRAFTS = Path(__file__).resolve().parents[3] / "evaluation" / "drafts"
CORPUS = Path(__file__).resolve().parents[3] / "corpus"
OUT_COLUMNS = (*CSV_COLUMNS, "review_hint")

# Hand-written review notes for the first draft (item_id -> note).
MANUAL_HINTS = {
    "q0005": "Ambiguous: many documents talk about 'Member States'. Name the document "
             "(UNESCO Recommendation on Open Science) in all three questions.",
    "q0012": "Very obscure (drafting history of 'may' vs 'shall'); consider deleting.",
    "q0015": "Answer is in a figure caption; fine, but make sure the question names the IPCC "
             "report.",
    "q0034": "Say 'the Paris Agreement' instead of 'this Agreement'.",
    "q0038": "Say 'the Paris Agreement' instead of 'this Agreement'.",
    "u0002": "RISKY: the French AI Commission report does discuss budgets (e.g. a EUR 500M "
             "fund, investment levels), so this is probably partly answerable. Suggest n.",
    "u0010": "Check: the recommendation's introduction may describe the consultation process. "
             "If unsure, n.",
}
VAGUE = re.compile(
    r"\b(the passage|this passage|the text|the document|the report|this agreement)\b"
    r"|文中|文章|这段|该报告|本协定|根据文|passage",
    re.IGNORECASE,
)


def item_hint(item_id: str, rows: list[dict[str, str]]) -> str:
    hints = []
    if item_id in MANUAL_HINTS:
        hints.append(MANUAL_HINTS[item_id])
    if any(VAGUE.search(r["question"]) for r in rows):
        hints.append("Question refers to 'the passage/text/report': rewrite it to be "
                     "self-contained and name the document.")
    return " | ".join(hints)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("draft", nargs="?")
    ap.add_argument("--workspace-name", default="atlas-corpus")
    args = ap.parse_args()
    draft = Path(args.draft) if args.draft else max(
        (p for p in DRAFTS.glob("draft_*.csv") if not p.stem.endswith("_realigned")),
        key=lambda p: p.stat().st_mtime,
    )
    rows = list(csv.DictReader(draft.open(encoding="utf-8-sig")))
    print(f"draft: {draft.name} ({len(rows)} rows)")

    from app.db.session import get_sessionmaker

    sf = get_sessionmaker()
    ws_id = find_workspace_id(sf, args.workspace_name)
    if ws_id is None:
        print(f"ERROR: workspace not found: {args.workspace_name}")
        return 1
    ws_id = UUID(str(ws_id))
    sources = parse_sources_table((CORPUS / "SOURCES.md").read_text(encoding="utf-8"))
    docs = load_corpus_documents(sf, ws_id, sources)
    groups: dict[str, list] = {}
    for d in docs:
        if d.parallel_group:
            groups.setdefault(d.parallel_group, []).append(d)

    retriever, llm, stats = get_retriever(), get_llm(), DraftStats()
    items: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        items.setdefault(r["item_id"], []).append(r)

    added = failed = 0
    for item_id, item_rows in items.items():
        r0 = item_rows[0]
        group = r0.get("parallel_group") or ""
        if group in groups and r0.get("ev1_quote"):
            have = {r0[f"ev{i}_file"] for i in (1, 2, 3) if r0.get(f"ev{i}_file")}
            source_quote = r0["ev1_quote"]
            for doc in groups[group]:
                if doc.filename in have:
                    continue
                res = await retriever.search(ws_id, source_quote, SearchOptions(
                    top_k=8, candidate_k=30, languages=[doc.language],
                    document_ids=[UUID(doc.document_id)]))
                cands = [ContentChunk(chunk_index=h.chunk_index, page_number=h.page_number,
                                      content=h.content, language=h.language)
                         for h in res.hits]
                ev = await align_evidence_for_language(
                    llm, source_quote, cands, doc.filename, language=doc.language, stats=stats)
                slot = next((i for i in (1, 2, 3) if not r0.get(f"ev{i}_file")), None)
                if ev is None or slot is None:
                    failed += 1
                    print(f"  {item_id}: no aligned quote in {doc.filename}")
                    continue
                for r in item_rows:
                    r[f"ev{slot}_file"], r[f"ev{slot}_page"] = ev.file, str(ev.page or "")
                    r[f"ev{slot}_quote"] = ev.quote
                have.add(doc.filename)
                added += 1
                print(f"  {item_id}: + {doc.filename} p{ev.page}")
        hint = item_hint(item_id, item_rows)
        for r in item_rows:
            r["review_hint"] = hint

    out = draft.with_name(draft.stem + "_realigned.csv")
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(OUT_COLUMNS))
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in OUT_COLUMNS})
    print(f"\nadded evidence: {added}, still missing: {failed}, LLM calls: {stats.llm_calls}")
    print(f"items with review hints: {sum(1 for v in items.values() if v[0]['review_hint'])}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
