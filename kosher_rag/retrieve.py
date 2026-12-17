"""Retrieve the most relevant chunks for a question.

Flow: embed the query → similarity search in the vector store.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kosher_rag.config import Settings, load_settings
from kosher_rag.embed import embed_texts
from kosher_rag.store import get_collection


@dataclass(frozen=True)
class RetrievedChunk:
    """One hit from the vector store."""

    id: str
    text: str
    source: str
    page_number: int | None
    distance: float | None  # Chroma distance (lower ≈ closer for cosine space)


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

    query_vectors = embed_texts([question], settings=settings)
    collection = get_collection(settings)
    if collection.count() == 0:
        print("Vector store is empty. Run: python main.py ingest")
        return []

    result = collection.query(
        query_embeddings=query_vectors,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return _parse_query_result(result)


def _parse_query_result(result: dict[str, Any]) -> list[RetrievedChunk]:
    """Flatten Chroma's nested list response into RetrievedChunk rows."""
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    hits: list[RetrievedChunk] = []
    for i, chunk_id in enumerate(ids):
        meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
        page = meta.get("page_number")
        hits.append(
            RetrievedChunk(
                id=chunk_id,
                text=documents[i] if i < len(documents) else "",
                source=str(meta.get("source", "")),
                page_number=None if page in (None, -1) else int(page),
                distance=float(distances[i]) if i < len(distances) else None,
            )
        )
    return hits
