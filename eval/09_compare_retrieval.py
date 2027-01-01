"""Compare vector-only, BM25, and balanced RRF hybrid retrieval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from retrieve import ROOT, Retriever


QUESTIONS_PATH = ROOT / "eval" / "questions.json"
OUT_PATH = ROOT / "documentation" / "reports" / "eval" / "retrieval_compare.json"


def pack(retriever: Retriever, ranked: list[tuple[str, float]], expect_page: int | None) -> dict:
    hits = []
    found_rank = None
    non_halachic = []
    for rank, (chunk_id, score) in enumerate(ranked[:5], start=1):
        chunk = retriever.by_id[chunk_id]
        matched = expect_page is not None and chunk["page"] == expect_page
        if matched and found_rank is None:
            found_rank = rank
        if not chunk.get("halachic"):
            non_halachic.append(chunk_id)
        hits.append(
            {
                "rank": rank,
                "id": chunk_id,
                "page": chunk["page"],
                "halachic": chunk["halachic"],
                "title": chunk["title"],
                "score": round(float(score), 4),
                "match": matched,
            }
        )
    return {"found_rank": found_rank, "non_halachic": non_halachic, "hits": hits}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    scored = [item for item in questions if item["expect_page"] is not None]
    report = []
    scores = {"vector": 0, "bm25": 0, "hybrid": 0}
    leaks = []

    for spec in questions:
        row = {"id": spec["id"], "kind": spec["kind"], "question": spec["question"]}
        print("Q:", spec["question"])
        for name, ranked in (
            ("vector", retriever.vector_search(spec["question"], k=20)),
            ("bm25", retriever.bm25_search(spec["question"], k=20)),
            ("hybrid", retriever.hybrid_search(spec["question"], k=20)),
        ):
            packed = pack(retriever, ranked, spec["expect_page"])
            row[name] = packed
            if spec["expect_page"] is not None and packed["found_rank"] is not None:
                scores[name] += 1
            if packed["non_halachic"]:
                leaks.append({"question": spec["id"], "method": name, "ids": packed["non_halachic"]})
            top = packed["hits"][0]
            status = f"hit@{packed['found_rank']}" if packed["found_rank"] else "MISS"
            print(f"  {name:6} {status:7} top={top['id']} p{top['page']} | {top['title'][:60]}")
        print()
        report.append(row)

    summary = {
        "scored_questions": len(scored),
        "top5_page_hits": scores,
        "non_halachic_in_top5": leaks,
        "rows": report,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scored_questions": len(scored), "top5_page_hits": scores, "leaks": leaks}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
