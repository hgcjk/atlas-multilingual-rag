"""End-to-end smoke test against a running API + real Postgres/Qdrant.

Run: python -m scripts.e2e_smoke [--base http://127.0.0.1:8000]
Creates a workspace, uploads a generated 3-page FR/EN/ZH PDF, waits for indexing, checks
Qdrant point counts, duplicate upload, and delete. Exit code 0 = all checks passed.
"""

import argparse
import sys
import time

import httpx
import pymupdf

from app.core.config import get_settings


def make_pdf() -> bytes:
    doc = pymupdf.open()
    pages = [
        ("helv", "Règlement des études 2026. Un étudiant ajourné peut se présenter à la session "
         "de rattrapage. La note de rattrapage remplace la note initiale si elle est meilleure."),
        ("helv", "Study regulations 2026. Students who fail a module may sit the resit session. "
         "The resit grade replaces the first grade only when it is higher."),
        ("china-s", "二零二六年学业规定。未通过考试的学生可以参加补考。"
         "补考成绩高于原成绩时替换原成绩。每门课程每学年只能补考一次，补考时间由学院统一安排。"),
    ]
    for font, text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 60, 545, 780), text, fontname=font, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


def qdrant_count(document_id: str) -> int:
    s = get_settings()
    r = httpx.post(
        f"{s.qdrant_url}/collections/{s.qdrant_collection}/points/count",
        json={"exact": True, "filter": {"must": [
            {"key": "document_id", "match": {"value": document_id}}]}},
        timeout=10,
    )
    r.raise_for_status()
    return r.json()["result"]["count"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    base = ap.parse_args().base.rstrip("/") + "/api"
    c = httpx.Client(base_url=base, timeout=60)

    h = c.get("/health")
    check(h.status_code == 200, f"health 200 ({h.json().get('provider_mode')})")

    ws = c.post("/workspaces", json={"name": f"smoke-{int(time.time())}"})
    check(ws.status_code == 201, "create workspace")
    ws_id = ws.json()["id"]

    pdf = make_pdf()
    up = c.post(f"/workspaces/{ws_id}/documents",
                files={"file": ("reglement_2026.pdf", pdf, "application/pdf")})
    check(up.status_code == 201, f"upload -> {up.status_code}")
    doc_id = up.json()["document"]["id"]

    doc = {}
    for _ in range(120):
        doc = c.get(f"/documents/{doc_id}").json()
        if doc["status"] in ("indexed", "failed"):
            break
        time.sleep(1)
    print("document:", doc)
    check(doc["status"] == "indexed", "document indexed")
    check(doc["page_count"] == 3, "page_count == 3")
    check(doc["chunk_count"] > 0, f"chunk_count = {doc['chunk_count']}")
    check(set(doc["detected_languages"]) >= {"fr", "en", "zh"},
          f"languages {doc['detected_languages']}")
    n = qdrant_count(doc_id)
    check(n == doc["chunk_count"], f"qdrant points ({n}) == chunks")

    check(doc["chunk_count"] == 3, "one chunk per language (fr/en/zh pages)")

    # Cross-lingual retrieval: Chinese question, answers exist in fr / en / zh chunks.
    q = "补考成绩什么时候会替换原来的成绩？"
    sr = c.post(f"/workspaces/{ws_id}/search", json={"query": q, "options": {"top_k": 3}})
    check(sr.status_code == 200, f"search -> {sr.status_code} {sr.text[:200]}")
    res = sr.json()
    dbg = res["debug"]
    print("search debug:", {k: dbg[k] for k in ("query_language", "target_languages",
                                                 "translations", "timings_ms", "warnings")})
    for i, h in enumerate(res["hits"], 1):
        print(f"  #{i} score={h['score']:.3f} dense={h['dense_rank']} lex={h['lexical_rank']} "
              f"[{h['language']}] {h['filename']}:p{h['page_number']} {h['content'][:60]}")
    check(dbg["query_language"] == "zh", "query language detected as zh")
    check(set(dbg["translations"]) == {"en", "fr"}, "query translated to en + fr in one call")
    check(not dbg["warnings"], f"no warnings {dbg['warnings']}")
    check({h["language"] for h in res["hits"]} == {"fr", "en", "zh"},
          "top-3 hits cover fr, en and zh")

    fr = c.post(f"/workspaces/{ws_id}/search",
                json={"query": q, "options": {"top_k": 3, "languages": ["fr"]}}).json()
    check(fr["hits"] and all(h["language"] == "fr" for h in fr["hits"]),
          "languages=['fr'] filter returns only French")

    dup = c.post(f"/workspaces/{ws_id}/documents",
                 files={"file": ("copy.pdf", pdf, "application/pdf")})
    check(dup.status_code == 200 and dup.json()["created"] is False, "duplicate upload -> 200")

    d = c.delete(f"/documents/{doc_id}")
    check(d.status_code == 204, "delete -> 204")
    check(c.get(f"/documents/{doc_id}").status_code == 404, "deleted doc -> 404")
    check(qdrant_count(doc_id) == 0, "qdrant points removed")
    print("E2E: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
