"""Export the existing Chroma embeddings to a file. Does not call OpenAI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "kashrut_guide"
OUT_DIR = ROOT / "data" / "vectors"
OUT_PATH = OUT_DIR / "embeddings.npz"
SUMMARY_PATH = OUT_DIR / "summary.json"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    data = collection.get(include=["embeddings", "metadatas"])
    ids = list(data["ids"])
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    halachic = np.asarray([bool(meta.get("halachic")) for meta in data["metadatas"]], dtype=bool)
    if embeddings.shape != (len(ids), 1536):
        raise SystemExit(f"unexpected embedding shape {embeddings.shape}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, ids=np.asarray(ids), embeddings=embeddings, halachic=halachic)
    summary = {
        "source": "data/chroma",
        "collection": COLLECTION_NAME,
        "path": "data/vectors/embeddings.npz",
        "chunk_count": len(ids),
        "halachic_count": int(halachic.sum()),
        "dimensions": int(embeddings.shape[1]),
        "space": (collection.metadata or {}).get("hnsw:space"),
        "embed_model": (collection.metadata or {}).get("embed_model"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
