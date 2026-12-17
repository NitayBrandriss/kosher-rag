"""Split documents into chunks for embedding / retrieval.

Starter: naive fixed-size character windows with overlap.
TODO (learn/decide with Nitay): better strategies — sentence/paragraph splits,
token-aware sizes, preserving page metadata, handling Hebrew vs English, etc.
"""

from __future__ import annotations

from dataclasses import dataclass

from kosher_rag.ingest import IngestedDocument


@dataclass(frozen=True)
class Chunk:
    """One text chunk ready for embedding."""

    id: str
    text: str
    source: str
    page_number: int | None
    # Extra fields you might add later: start/end offsets, section titles, …


# Starter defaults — not "the right answer"; tune while learning.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Naive character windows.

    TODO: Replace or improve this. Ideas to explore:
    - Split on paragraphs / sentences first, then pack to size
    - Use a tokenizer so size matches the embedding model's limits
    - Keep structure (headings) attached to chunks
    """
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks


def chunk_documents(
    documents: list[IngestedDocument],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk each page separately so we keep source + page metadata.

    TODO: Decide whether to chunk per-page (current) or concatenate the whole
    PDF first (can help when sentences cross page breaks).
    """
    out: list[Chunk] = []
    for doc in documents:
        for page in doc.pages:
            pieces = chunk_text(page.text, chunk_size=chunk_size, overlap=overlap)
            for i, piece in enumerate(pieces):
                chunk_id = f"{doc.source}::p{page.page_number}::{i}"
                out.append(
                    Chunk(
                        id=chunk_id,
                        text=piece,
                        source=doc.source,
                        page_number=page.page_number,
                    )
                )
    return out
