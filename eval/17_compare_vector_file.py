"""Compare Chroma vector search with the exported embeddings file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from retrieve import CHROMA_DIR, COLLECTION_NAME, ROOT, VECTORS_PATH, Retriever, rrf_fuse

QUESTIONS_PATH = ROOT / "eval" / "questions.json"
OUT_PATH = ROOT / "data" / "vectors" / "chroma_compare.json"


def chroma_vector_search(collection, retriever: Retriever, query: str, k: int) -> list[tuple[str, float]]:
    result = collection.query(
        query_embeddings=[retriever.embed(query)],
        n_results=k,
        where={"halachic": True},
        include=["distances"],
    )
    return [
        (chunk_id, float(distance))
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0])
    ]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    payload = np.load(VECTORS_PATH, allow_pickle=False)
    ids = [str(item) for item in payload["ids"].tolist()]
    halachic = np.asarray(payload["halachic"], dtype=bool)
    retriever = Retriever()
    chunk_ids = [chunk["id"] for chunk in retriever.chunks]
    missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in set(ids)]
    extra = [chunk_id for chunk_id in ids if chunk_id not in retriever.by_id]
    order_matches_chunks = ids == chunk_ids
    searchable = [chunk_id for chunk_id, flag in zip(ids, halachic) if flag]
    expected_halachic = [chunk["id"] for chunk in retriever.search_chunks]

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    questions = [
        item
        for item in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        if item["expect_page"] is not None
    ]

    rows = []
    vector_matches = 0
    hybrid_matches = 0
    for spec in questions:
        query = spec["question"]
        chroma_vec = chroma_vector_search(collection, retriever, query, k=5)
        file_vec = retriever.vector_search_file(query, k=5)
        chroma_ids = [chunk_id for chunk_id, _ in chroma_vec]
        file_ids = [chunk_id for chunk_id, _ in file_vec]
        vector_ok = chroma_ids == file_ids

        chroma_hybrid = rrf_fuse(
            [chroma_vector_search(collection, retriever, query, k=40), retriever.bm25_search(query, k=40)],
            k=5,
        )
        file_hybrid = rrf_fuse(
            [retriever.vector_search_file(query, k=40), retriever.bm25_search(query, k=40)],
            k=5,
        )
        hybrid_ok = [chunk_id for chunk_id, _ in chroma_hybrid] == [chunk_id for chunk_id, _ in file_hybrid]
        vector_matches += int(vector_ok)
        hybrid_matches += int(hybrid_ok)
        rows.append(
            {
                "id": spec["id"],
                "question": query,
                "vector_match": vector_ok,
                "hybrid_match": hybrid_ok,
                "chroma_vector_top5": chroma_ids,
                "file_vector_top5": file_ids,
                "chroma_hybrid_top5": [chunk_id for chunk_id, _ in chroma_hybrid],
                "file_hybrid_top5": [chunk_id for chunk_id, _ in file_hybrid],
            }
        )
        print(f"{spec['id']} vector={vector_ok} hybrid={hybrid_ok}")

    report = {
        "chunk_count": len(ids),
        "halachic_count": int(halachic.sum()),
        "missing_from_file": missing,
        "extra_in_file": extra,
        "order_matches_chunks": order_matches_chunks,
        "halachic_ids_match": searchable == expected_halachic,
        "vector_top5_matches": vector_matches,
        "hybrid_top5_matches": hybrid_matches,
        "scored_questions": len(questions),
        "passed": (
            not missing
            and not extra
            and int(halachic.sum()) == 826
            and searchable == expected_halachic
            and vector_matches == len(questions)
            and hybrid_matches == len(questions)
        ),
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "rows"}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
