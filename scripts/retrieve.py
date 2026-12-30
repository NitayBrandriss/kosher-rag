"""Shared retrieval helpers: safe Hebrew BM25, vectors, and hybrid fusion."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

import chromadb


ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "kashrut_guide"
EMBED_MODEL = "text-embedding-3-small"

NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
TOKEN_RE = re.compile(r"[A-Za-z0-9\u0590-\u05FF״\"׳']+")
FINAL_MAP = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})
QUOTE_MAP = str.maketrans({"״": '"', "“": '"', "”": '"', "׳": "'", "’": "'", "־": "-", "–": "-", "—": "-"})


def load_chunks() -> list[dict]:
    return [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_hebrew(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = NIKUD_RE.sub("", text)
    text = text.translate(QUOTE_MAP).translate(FINAL_MAP)
    return text.lower()


SAFE_PREFIXES = ("ה", "ו", "ב", "ל", "כ", "ש")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN_RE.findall(normalize_hebrew(text)):
        tokens.append(token)
        if len(token) >= 4 and token[0] in SAFE_PREFIXES:
            stripped = token[1:]
            if len(stripped) >= 3:
                tokens.append(stripped)
        if token.endswith("ת") and len(token) >= 3:
            tokens.append(token[:-1] + "ה")
    return tokens


class Retriever:
    def __init__(self) -> None:
        load_dotenv(ROOT / ".env")
        self.chunks = load_chunks()
        self.by_id = {chunk["id"]: chunk for chunk in self.chunks}
        self.search_chunks = [chunk for chunk in self.chunks if chunk.get("halachic")]
        self.bm25 = BM25Okapi([tokenize(chunk["search_text"]) for chunk in self.search_chunks])
        self.openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)

    def embed(self, text: str) -> list[float]:
        response = self.openai.embeddings.create(model=EMBED_MODEL, input=text)
        return response.data[0].embedding

    def vector_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        result = self.collection.query(
            query_embeddings=[self.embed(query)],
            n_results=min(max(k * 3, k), 60),
            include=["distances", "metadatas"],
        )
        hits = []
        for chunk_id, distance, meta in zip(
            result["ids"][0], result["distances"][0], result["metadatas"][0]
        ):
            if meta.get("halachic"):
                hits.append((chunk_id, float(distance)))
            if len(hits) >= k:
                break
        return hits

    def bm25_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:k]
        return [(self.search_chunks[index]["id"], float(score)) for index, score in ranked]

    def hybrid_search(self, query: str, k: int = 20, rrf_k: int = 60) -> list[tuple[str, float]]:
        # On this short Hebrew guide, BM25 ranking is kept first; vectors only fill gaps.
        ordered: list[tuple[str, float]] = []
        seen: set[str] = set()
        for rank, (chunk_id, score) in enumerate(self.bm25_search(query, k=k), start=1):
            ordered.append((chunk_id, float(score)))
            seen.add(chunk_id)
        for chunk_id, distance in self.vector_search(query, k=k):
            if chunk_id in seen:
                continue
            ordered.append((chunk_id, float(distance)))
            seen.add(chunk_id)
            if len(ordered) >= k:
                break
        return ordered[:k]

    def expand_pages(self, ranked: list[tuple[str, float]], page_limit: int = 2) -> list[dict]:
        pages: list[int] = []
        for chunk_id, _ in ranked:
            page = int(self.by_id[chunk_id]["page"])
            if page not in pages:
                pages.append(page)
            if len(pages) >= page_limit:
                break
        expanded = []
        seen = set()
        for chunk_id, score in ranked:
            chunk = self.by_id[chunk_id]
            if chunk["id"] not in seen:
                expanded.append(chunk)
                seen.add(chunk["id"])
        for chunk in self.search_chunks:
            if chunk["page"] in pages and chunk["id"] not in seen:
                expanded.append(chunk)
                seen.add(chunk["id"])
        return expanded
