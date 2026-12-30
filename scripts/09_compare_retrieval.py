"""Compare vector-only, BM25, and hybrid retrieval on hard questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieve import ROOT, Retriever


OUT_PATH = ROOT / "data" / "chroma" / "retrieval_compare.json"
QUESTIONS = [
    {
        "q": "נמצאו 3 חרקים באורז, מה עושים?",
        "need_page": 15,
        "need_any": ["אורז", "3 חרקים"],
    },
    {
        "q": "עד מתי מותר להשתמש בקטניות אחרי ברירה?",
        "need_page": 36,
        "need_any": ["24 שעות"],
    },
    {
        "q": "איך מסמנים מחבת, ומה הדין בשבת?",
        "need_page": 60,
        "need_any": ["מחבת", "ידית"],
    },
    {
        "q": "האם מותר לשנות טמפרטורה בעגלת חימום?",
        "need_page": 95,
        "need_any": ["טמפרטורת עגלת החימום"],
    },
    {
        "q": "האם סופגניות חייבות בהפרשת חלה?",
        "need_page": 43,
        "need_any": ["סופגניות", "ללא ברכה"],
    },
    {
        "q": "מה בודקים ברשת של נפת הקמח?",
        "need_page": 33,
        "need_any": ["חור מוגדל או קרע"],
    },
    {
        "q": "מה כשרות המוצרים בכפר נופש?",
        "need_page": 134,
        "need_any": ["כפר נופש", "מדיניות הכשרות"],
    },
    {
        "q": "מה כשרות המוצרים בחיבוק חם?",
        "need_page": 134,
        "need_any": ["חיבוק חם", "מהדרין"],
    },
]


def hit_ok(chunk: dict, spec: dict) -> bool:
    blob = f"{chunk['title']}\n{chunk['text']}"
    return chunk["page"] == spec["need_page"] and all(token in blob for token in spec["need_any"])


def pack(retriever: Retriever, ranked: list[tuple[str, float]], spec: dict) -> dict:
    hits = []
    found_rank = None
    for rank, (chunk_id, score) in enumerate(ranked[:5], start=1):
        chunk = retriever.by_id[chunk_id]
        ok = hit_ok(chunk, spec)
        if ok and found_rank is None:
            found_rank = rank
        hits.append(
            {
                "rank": rank,
                "id": chunk_id,
                "page": chunk["page"],
                "title": chunk["title"],
                "score": round(float(score), 4),
                "match": ok,
            }
        )
    return {"found_rank": found_rank, "hits": hits}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    retriever = Retriever()
    report = []
    scores = {"vector": 0, "bm25": 0, "hybrid": 0}

    for spec in QUESTIONS:
        row = {"question": spec["q"]}
        print("Q:", spec["q"])
        for name, ranked in (
            ("vector", retriever.vector_search(spec["q"], k=20)),
            ("bm25", retriever.bm25_search(spec["q"], k=20)),
            ("hybrid", retriever.hybrid_search(spec["q"], k=20)),
        ):
            packed = pack(retriever, ranked, spec)
            row[name] = packed
            if packed["found_rank"] is not None:
                scores[name] += 1
            top = packed["hits"][0]
            status = f"hit@{packed['found_rank']}" if packed["found_rank"] else "MISS"
            print(f"  {name:6} {status:7} top={top['id']} p{top['page']} | {top['title'][:60]}")
        print()
        report.append(row)

    summary = {"questions": len(QUESTIONS), "top5_hits": scores, "rows": report}
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"questions": len(QUESTIONS), "top5_hits": scores}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
