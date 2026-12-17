"""Persist and query chunk embeddings.

We use ChromaDB (local, persistent) because it is beginner-friendly:
you get metadata + similarity search without writing FAISS index boilerplate.
Swap later if you want lower-level control (e.g. FAISS).
"""

from __future__ import annotations

from typing import Any

import chromadb

from kosher_rag.chunk import Chunk
from kosher_rag.config import Settings, load_settings


COLLECTION_NAME = "kosher_rag_chunks"


def get_collection(settings: Settings | None = None) -> Any:
    """Open (or create) the local Chroma collection under data/chroma/."""
    settings = settings or load_settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        # cosine is a common default for OpenAI embedding vectors
        metadata={"hnsw:space": "cosine"},
    )


def upsert_embeddings(
    pairs: list[tuple[Chunk, list[float]]],
    *,
    settings: Settings | None = None,
) -> int:
    """Store chunk text + vector + metadata. Returns number of items written.

    TODO (learn/decide):
    - When to wipe vs update (re-ingest strategy)
    - Collection naming per corpus / experiment
    - Deduplicating chunk ids across runs
    """
    if not pairs:
        return 0

    collection = get_collection(settings)
    ids = [chunk.id for chunk, _ in pairs]
    embeddings = [vector for _, vector in pairs]
    documents = [chunk.text for chunk, _ in pairs]
    metadatas: list[dict[str, Any]] = [
        {
            "source": chunk.source,
            "page_number": chunk.page_number if chunk.page_number is not None else -1,
        }
        for chunk, _ in pairs
    ]
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(ids)


def count_stored(settings: Settings | None = None) -> int:
    """How many chunks are currently in the collection."""
    return int(get_collection(settings).count())
