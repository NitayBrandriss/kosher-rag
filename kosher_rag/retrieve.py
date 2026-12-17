"""Retrieve the most relevant chunks for a question.

Flow: embed the query → cosine similarity over the local numpy index → top-k.
"""

from __future__ import annotations

from dataclasses import dataclass

from kosher_rag.config import Settings, load_settings
from kosher_rag.embed import embed_texts
from kosher_rag.store import count_stored, query_similar


@dataclass(frozen=True)
class RetrievedChunk:
    """One hit from the vector store."""

    id: str
    text: str
    source: str
    page_number: int | None
    score: float | None  # cosine similarity (higher ≈ more relevant)


DEFAULT_TOP_K = 5


def retrieve(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Return top_k chunks most similar to the question.

    Requires OPENAI_API_KEY (to embed the question).

    TODO (learn/decide):
    - How large should top_k be?
    - Hybrid search (keyword + vector)?
    - Re-ranking after the first retrieval pass?
    - Filtering by source / page?
    """
    settings = settings or load_settings(require_openai=True)
    question = question.strip()
    if not question:
        return []

    if count_stored(settings) == 0:
        print("Vector store is empty. Run: python main.py ingest")
        return []

    query_vectors = embed_texts([question], settings=settings)
    hits = query_similar(query_vectors[0], top_k=top_k, settings=settings)

    out: list[RetrievedChunk] = []
    for record, score in hits:
        page = record.get("page_number")
        out.append(
            RetrievedChunk(
                id=str(record.get("id", "")),
                text=str(record.get("text", "")),
                source=str(record.get("source", "")),
                page_number=None if page is None else int(page),
                score=score,
            )
        )
    return out
