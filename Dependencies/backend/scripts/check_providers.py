"""Minimal live check of the cloud providers (3 small calls). Never prints API keys.

Run from backend/: python -m scripts.check_providers
"""

import asyncio
import sys
import time

from app.core.config import get_settings
from app.providers.factory import build_embedding, build_llm, build_reranker


async def main() -> int:
    s = get_settings()
    print(f"PROVIDER_MODE={s.provider_mode}")
    for name, base, model, key in (
        ("embedding", s.embedding_api_base, s.embedding_model, s.embedding_api_key),
        ("reranker", s.reranker_api_base, s.reranker_model, s.reranker_api_key),
        ("llm", s.llm_api_base, s.llm_model, s.llm_api_key),
    ):
        print(f"{name:9}: {base} {model} key_set={bool(key)}")
    if s.provider_mode != "cloud":
        print("FAIL: set PROVIDER_MODE=cloud in backend/.env")
        return 1
    ok = True

    texts = ["Un étudiant ajourné peut passer la session de rattrapage.",
             "Students who fail a module may sit the resit session.",
             "未通过考试的学生可以参加补考。"]
    try:
        t = time.perf_counter()
        vecs = await build_embedding(s).embed(texts)
        dims = {len(v.dense) for v in vecs}

        def cos(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        print(f"PASS embedding: {len(vecs)} vectors, dim={dims}, "
              f"{(time.perf_counter() - t) * 1000:.0f} ms, "
              f"cos(fr,en)={cos(vecs[0].dense, vecs[1].dense):.3f} "
              f"cos(fr,zh)={cos(vecs[0].dense, vecs[2].dense):.3f}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"FAIL embedding: {exc}")

    try:
        t = time.perf_counter()
        res = await build_reranker(s).rerank(
            "补考规则是什么？",
            [texts[0], "La bibliothèque ouvre à 8h.", texts[1], "Le parking est gratuit."],
        )
        print(f"PASS rerank: {[(r.index, round(r.score, 3)) for r in res]}, "
              f"{(time.perf_counter() - t) * 1000:.0f} ms")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"FAIL rerank: {exc}")

    try:
        t = time.perf_counter()
        tr = await build_llm(s).translate_query("补考规则是什么？", ["fr", "en"])
        print(f"PASS llm translate (1 call): {tr}, {(time.perf_counter() - t) * 1000:.0f} ms")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"FAIL llm: {exc}")

    print("PROVIDERS: ALL OK" if ok else "PROVIDERS: SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
