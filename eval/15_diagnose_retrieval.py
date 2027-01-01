"""Diagnose current retrieval ranks without changing retrieve.py or answer.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from retrieve import ROOT, Retriever


OUT_PATH = ROOT / "documentation" / "reports" / "eval" / "retrieval_diagnosis.json"
SEARCH_K = 30
ANSWER_K = 6
RRF_K = 60

QUESTIONS = [
    {
        "id": "kasher_utensils",
        "question": "איך מכשירים כלים?",
        "expect_pages": [103, 104],
    },
    {
        "id": "hagal_utensil",
        "question": "איך מגעילים כלי?",
        "expect_pages": [103, 104],
    },
    {
        "id": "meat_utensil_for_milk",
        "question": "מה עושים עם כלי בשרי שהשתמשו בו לחלב?",
        "expect_pages": [103],
    },
    {
        "id": "fry_pan_paraphrase_short",
        "question": "איך מבדילים בין כלי טיגון בשרי לחלבי?",
        "expect_pages": [60],
    },
    {
        "id": "keveret_file_short",
        "question": "מה חייב להיות בתיק של כוורת?",
        "expect_pages": [126],
    },
    {
        "id": "kitchenette_short",
        "question": "מותר להעביר אוכל ממטבחון לחדר אוכל?",
        "expect_pages": [122],
    },
    {
        "id": "pillbox_kasher",
        "question": "איך מכשירים כלים בפילבוקס?",
        "expect_pages": [124],
    },
    {
        "id": "pan_paraphrase",
        "question": "איך מבדילים בין כלי טיגון בשרי לחלבי, והאם מותר להשתמש בו ביום המנוחה?",
        "expect_pages": [60],
    },
    {
        "id": "keveret_file",
        "question": "מה חייב להימצא בתיק הכשרות של זכיין בכוורת?",
        "expect_pages": [126],
    },
    {
        "id": "kitchenette",
        "question": "במטבחון שבו מבשלים, מותר להעביר משם אוכל לחדר האוכל של היחידה?",
        "expect_pages": [122],
    },
]


def page_rank(retriever: Retriever, ranked: list[tuple[str, float]], pages: list[int]) -> dict[int, int | None]:
    found = {page: None for page in pages}
    for rank, (chunk_id, _) in enumerate(ranked, start=1):
        page = int(retriever.by_id[chunk_id]["page"])
        if page in found and found[page] is None:
            found[page] = rank
    return found


def pack_hits(retriever: Retriever, ranked: list[tuple[str, float]], limit: int) -> list[dict]:
    hits = []
    for rank, (chunk_id, score) in enumerate(ranked[:limit], start=1):
        chunk = retriever.by_id[chunk_id]
        hits.append(
            {
                "rank": rank,
                "id": chunk_id,
                "page": chunk["page"],
                "title": chunk["title"],
                "score": round(float(score), 4),
                "halachic": bool(chunk.get("halachic")),
            }
        )
    return hits


def fuse(vector: list[tuple[str, float]], bm25: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for rank, (chunk_id, _) in enumerate(vector, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, (chunk_id, _) in enumerate(bm25, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]


def window_flags(rank: int | None) -> dict[str, bool]:
    return {
        "in_top_6": rank is not None and rank <= 6,
        "in_top_20": rank is not None and rank <= 20,
        "in_top_30": rank is not None and rank <= 30,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    retriever = Retriever()
    rows = []

    for spec in QUESTIONS:
        question = spec["question"]
        pages = spec["expect_pages"]
        vector = retriever.vector_search(question, k=SEARCH_K)
        bm25 = retriever.bm25_search(question, k=SEARCH_K)
        hybrid_today = retriever.hybrid_search(question, k=20)
        hybrid_deep = fuse(vector, bm25, k=SEARCH_K)
        sent_today = hybrid_today[:ANSWER_K]

        ranks = {
            "vector": page_rank(retriever, vector, pages),
            "bm25": page_rank(retriever, bm25, pages),
            "hybrid_today": page_rank(retriever, hybrid_today, pages),
            "hybrid_deep": page_rank(retriever, hybrid_deep, pages),
        }
        sent_pages = [int(retriever.by_id[chunk_id]["page"]) for chunk_id, _ in sent_today]
        in_final_context = {page: page in sent_pages for page in pages}

        row = {
            "id": spec["id"],
            "question": question,
            "expect_pages": pages,
            "sent_today": pack_hits(retriever, sent_today, ANSWER_K),
            "in_final_context": in_final_context,
            "ranks": ranks,
            "windows": {
                method: {str(page): window_flags(rank) for page, rank in method_ranks.items()}
                for method, method_ranks in ranks.items()
            },
            "top_pages": {
                "vector": pack_hits(retriever, vector, 8),
                "bm25": pack_hits(retriever, bm25, 8),
                "hybrid_today": pack_hits(retriever, hybrid_today, 8),
            },
        }
        rows.append(row)

        print(f"Q: {question}")
        print("  sent:", ", ".join(f"p{hit['page']}:{hit['title'][:28]}" for hit in row["sent_today"]))
        for page in pages:
            print(
                "  page",
                page,
                "vector",
                ranks["vector"][page],
                "bm25",
                ranks["bm25"][page],
                "hybrid",
                ranks["hybrid_today"][page],
                "deep",
                ranks["hybrid_deep"][page],
                "final",
                in_final_context[page],
            )
        print()

    report = {
        "search_k": SEARCH_K,
        "answer_k": ANSWER_K,
        "note": "hybrid_today matches answer.py: hybrid_search k=20, then first 6 chunks. Deep ranks use k=30 without changing production retrieval.",
        "rows": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
