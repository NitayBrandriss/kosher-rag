"""Persist and query chunk embeddings with a simple local store.

Why not Chroma/FAISS here?
Python 3.15 on Windows currently has no onnxruntime / faiss-cpu wheels, so those
packages cannot install. This store keeps the learning loop visible:

  vectors → numpy array on disk
  metadata → JSON on disk
  query → cosine similarity + top-k (plain numpy)

You can open the JSON and inspect what was indexed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kosher_rag.chunk import Chunk
from kosher_rag.config import Settings, load_settings

VECTORS_FILE = "vectors.npy"
META_FILE = "meta.json"


@dataclass
class LocalIndex:
    """In-memory view of the on-disk index."""

    vectors: np.ndarray  # shape (n, dim), float32
    records: list[dict[str, Any]]  # parallel to vectors rows


def _index_paths(settings: Settings) -> tuple[Path, Path]:
    root = settings.index_dir
    return root / VECTORS_FILE, root / META_FILE


def _empty_index() -> LocalIndex:
    return LocalIndex(vectors=np.zeros((0, 0), dtype=np.float32), records=[])


def load_index(settings: Settings | None = None) -> LocalIndex:
    """Load vectors + metadata from disk (or empty if not created yet)."""
    settings = settings or load_settings()
    vectors_path, meta_path = _index_paths(settings)
    if not vectors_path.exists() or not meta_path.exists():
        return _empty_index()

    vectors = np.load(vectors_path)
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    if len(records) != len(vectors):
        raise RuntimeError(
            f"Index corrupt: {len(records)} meta rows vs {len(vectors)} vectors. "
            "Delete data/index/ and re-run ingest."
        )
    return LocalIndex(vectors=vectors.astype(np.float32, copy=False), records=records)


def save_index(index: LocalIndex, settings: Settings | None = None) -> None:
    """Write the index to data/index/ (gitignored)."""
    settings = settings or load_settings()
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    vectors_path, meta_path = _index_paths(settings)
    np.save(vectors_path, index.vectors.astype(np.float32, copy=False))
    meta_path.write_text(
        json.dumps(index.records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def upsert_embeddings(
    pairs: list[tuple[Chunk, list[float]]],
    *,
    settings: Settings | None = None,
) -> int:
    """Merge chunk+vector pairs into the local index (replace same ids).

    TODO (learn/decide):
    - Wipe-and-rebuild vs incremental upsert
    - Multiple indexes per experiment
    """
    if not pairs:
        return 0

    settings = settings or load_settings()
    index = load_index(settings)

    by_id = {rec["id"]: i for i, rec in enumerate(index.records)}
    vectors = list(index.vectors) if len(index.vectors) else []
    records = list(index.records)

    for chunk, vector in pairs:
        row = {
            "id": chunk.id,
            "text": chunk.text,
            "source": chunk.source,
            "page_number": chunk.page_number,
        }
        vec = np.asarray(vector, dtype=np.float32)
        if chunk.id in by_id:
            i = by_id[chunk.id]
            records[i] = row
            vectors[i] = vec
        else:
            by_id[chunk.id] = len(records)
            records.append(row)
            vectors.append(vec)

    stacked = (
        np.stack(vectors, axis=0).astype(np.float32)
        if vectors
        else np.zeros((0, 0), dtype=np.float32)
    )
    save_index(LocalIndex(vectors=stacked, records=records), settings)
    return len(pairs)


def count_stored(settings: Settings | None = None) -> int:
    """How many chunks are currently indexed."""
    return len(load_index(settings).records)


def cosine_similarity_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against every row in matrix.

    Returns shape (n,) — higher means more similar.
    """
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)

    q = query.astype(np.float32).reshape(-1)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return np.zeros((matrix.shape[0],), dtype=np.float32)
    q = q / q_norm

    row_norms = np.linalg.norm(matrix, axis=1)
    # Avoid divide-by-zero for empty embedding rows
    safe = np.where(row_norms == 0, 1.0, row_norms)
    normalized = matrix / safe[:, None]
    normalized[row_norms == 0] = 0.0
    return normalized @ q


def query_similar(
    query_vector: list[float] | np.ndarray,
    *,
    top_k: int = 5,
    settings: Settings | None = None,
) -> list[tuple[dict[str, Any], float]]:
    """Return top_k (record, cosine_similarity) pairs, highest first."""
    index = load_index(settings)
    if len(index.records) == 0:
        return []

    scores = cosine_similarity_matrix(
        np.asarray(query_vector, dtype=np.float32),
        index.vectors,
    )
    k = min(top_k, len(scores))
    # argpartition then sort the top-k slice for readable ranking
    top_idx = np.argpartition(-scores, kth=k - 1)[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    return [(index.records[int(i)], float(scores[int(i)])) for i in top_idx]
