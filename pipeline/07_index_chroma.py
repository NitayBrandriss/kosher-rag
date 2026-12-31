"""Index chunks in a new Chroma collection with text-embedding-3-small."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

import chromadb


ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"
CHROMA_DIR = ROOT / "data" / "chroma"
SUMMARY_PATH = CHROMA_DIR / "index_summary.json"
COLLECTION_NAME = "kashrut_guide"
EMBED_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64
PRICE_PER_MILLION = 0.02


def load_chunks() -> list[dict]:
    rows = []
    for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def embed_batch(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    tokens = int(getattr(response.usage, "total_tokens", 0) or 0)
    return vectors, tokens


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is missing")

    chunks = load_chunks()
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = [collection.name for collection in chroma.list_collections()]
    if COLLECTION_NAME in existing:
        chroma.delete_collection(COLLECTION_NAME)
    collection = chroma.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )

    client = OpenAI(api_key=api_key)
    total_tokens = 0
    started = time.time()

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors, tokens = embed_batch(client, [chunk["search_text"] for chunk in batch])
        total_tokens += tokens
        collection.add(
            ids=[chunk["id"] for chunk in batch],
            embeddings=vectors,
            documents=[chunk["text"] for chunk in batch],
            metadatas=[
                {
                    "page": int(chunk["page"]),
                    "kind": chunk["kind"],
                    "page_kind": chunk["page_kind"],
                    "halachic": bool(chunk["halachic"]),
                    "title": chunk["title"],
                    "png": chunk["png"],
                    "search_text": chunk["search_text"][:1500],
                }
                for chunk in batch
            ],
        )
        print(f"indexed {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    elapsed = round(time.time() - started, 2)
    cost = round(total_tokens / 1_000_000 * PRICE_PER_MILLION, 6)
    summary = {
        "collection": COLLECTION_NAME,
        "chroma_dir": str(CHROMA_DIR.relative_to(ROOT)).replace("\\", "/"),
        "embed_model": EMBED_MODEL,
        "chunk_count": collection.count(),
        "tokens": total_tokens,
        "usd": cost,
        "seconds": elapsed,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
