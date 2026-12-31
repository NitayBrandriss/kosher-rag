"""Confirm Chroma stores image paths and no Base64 payloads."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import chromadb

from retrieve import CHROMA_DIR, COLLECTION_NAME


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
    data = collection.get(include=["metadatas", "documents"])
    keys = set()
    base64_hits = 0
    path_values = 0
    for metadata, document in zip(data["metadatas"], data["documents"]):
        keys.update(metadata.keys())
        blob = " ".join(str(value) for value in metadata.values()) + " " + (document or "")
        if "base64" in blob.lower() or "data:image" in blob.lower():
            base64_hits += 1
        png = str(metadata.get("png", ""))
        if png.startswith("data/pages/") and png.endswith(".png"):
            path_values += 1
    print("count", collection.count())
    print("metadata_keys", sorted(keys))
    print("path_values", path_values)
    print("base64_hits", base64_hits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
