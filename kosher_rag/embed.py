"""Turn text chunks into vectors with OpenAI embeddings.

Requires OPENAI_API_KEY. Fails with a clear message if the key is missing.
"""

from __future__ import annotations

from openai import OpenAI

from kosher_rag.chunk import Chunk
from kosher_rag.config import Settings, load_settings


def get_openai_client(settings: Settings | None = None) -> OpenAI:
    """Build an OpenAI client; requires a configured API key."""
    settings = settings or load_settings(require_openai=True)
    assert settings.openai_api_key  # guarded by require_openai
    return OpenAI(api_key=settings.openai_api_key)


def embed_texts(
    texts: list[str],
    *,
    settings: Settings | None = None,
) -> list[list[float]]:
    """Embed a list of strings. Returns one vector per input string.

    TODO (learn/decide):
    - Batch size / rate limits for larger corpora
    - Caching embeddings so re-indexing is cheaper
    - Whether to normalize vectors for cosine similarity
    """
    settings = settings or load_settings(require_openai=True)
    if not texts:
        return []

    client = get_openai_client(settings)
    # OpenAI embedding API accepts a list; keep batches modest for learning runs
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    # response.data is ordered by index
    ordered = sorted(response.data, key=lambda row: row.index)
    return [list(row.embedding) for row in ordered]


def embed_chunks(
    chunks: list[Chunk],
    *,
    settings: Settings | None = None,
) -> list[tuple[Chunk, list[float]]]:
    """Embed each chunk's text. Pair results back with the Chunk metadata."""
    vectors = embed_texts([c.text for c in chunks], settings=settings)
    return list(zip(chunks, vectors, strict=True))
