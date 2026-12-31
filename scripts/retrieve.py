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
CANDIDATE_K = 40
RRF_K = 60

NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
TOKEN_RE = re.compile(r"[A-Za-z0-9\u0590-\u05FF״\"׳']+")
FINAL_MAP = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})
QUOTE_MAP = str.maketrans({"״": '"', "“": '"', "”": '"', "׳": "'", "’": "'", "־": "-", "–": "-", "—": "-"})
NEXT_PAGE_RE = re.compile(r"בעמוד הבא|בעמ[׳'\"]? הבא")


def openai_api_key() -> str | None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("OPENAI_API_KEY")
    except Exception:
        return None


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


def rrf_fuse(
    rankings: list[list[tuple[str, float]]],
    k: int,
    rrf_k: int = RRF_K,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for index, ranked in enumerate(rankings):
        weight = 1.0 if weights is None else weights[index]
        for rank, (chunk_id, _) in enumerate(ranked, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]


def select_chunks(
    retriever: "Retriever",
    ranked: list[tuple[str, float]],
    k: int,
    per_page: int = 3,
) -> list[dict]:
    chunks: list[dict] = []
    page_counts: dict[int, int] = {}
    for chunk_id, score in ranked:
        chunk = dict(retriever.by_id[chunk_id])
        page = int(chunk["page"])
        if page_counts.get(page, 0) >= per_page:
            continue
        chunk["score"] = score
        chunks.append(chunk)
        page_counts[page] = page_counts.get(page, 0) + 1
        if len(chunks) >= k:
            break
    return chunks


def attach_next_pages(
    retriever: "Retriever",
    chunks: list[dict],
    per_page: int = 3,
) -> list[dict]:
    selected_ids = {chunk["id"] for chunk in chunks}
    selected_pages = {int(chunk["page"]) for chunk in chunks}
    extra: list[dict] = []
    pages_pointing_ahead = set()
    for candidate in retriever.search_chunks:
        page = int(candidate["page"])
        if page not in selected_pages:
            continue
        text = f"{candidate.get('title') or ''} {candidate.get('text') or ''}"
        if NEXT_PAGE_RE.search(text):
            pages_pointing_ahead.add(page)
    for page in sorted(pages_pointing_ahead):
        next_page = page + 1
        if next_page in selected_pages:
            continue
        added = 0
        for candidate in retriever.search_chunks:
            if int(candidate["page"]) != next_page or candidate["id"] in selected_ids:
                continue
            extra.append(dict(candidate))
            selected_ids.add(candidate["id"])
            added += 1
            if added >= per_page:
                break
        if added:
            selected_pages.add(next_page)
    return chunks + extra


class Retriever:
    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.by_id = {chunk["id"]: chunk for chunk in self.chunks}
        self.search_chunks = [chunk for chunk in self.chunks if chunk.get("halachic")]
        self.bm25 = BM25Okapi([tokenize(chunk["search_text"]) for chunk in self.search_chunks])
        self.openai = OpenAI(api_key=openai_api_key())
        self.collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
        self._embeddings: dict[str, list[float]] = {}

    def embed(self, text: str) -> list[float]:
        cached = self._embeddings.get(text)
        if cached is not None:
            return cached
        response = self.openai.embeddings.create(model=EMBED_MODEL, input=text)
        vector = response.data[0].embedding
        self._embeddings[text] = vector
        return vector

    def vector_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        result = self.collection.query(
            query_embeddings=[self.embed(query)],
            n_results=k,
            where={"halachic": True},
            include=["distances", "metadatas"],
        )
        return [
            (chunk_id, float(distance))
            for chunk_id, distance in zip(result["ids"][0], result["distances"][0])
        ]

    def bm25_search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:k]
        return [(self.search_chunks[index]["id"], float(score)) for index, score in ranked]

    def hybrid_search(
        self,
        query: str,
        k: int = 20,
        rrf_k: int = RRF_K,
        candidate_k: int | None = None,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[tuple[str, float]]:
        pool = candidate_k or k
        return rrf_fuse(
            [
                self.vector_search(query, k=pool),
                self.bm25_search(query, k=pool),
            ],
            k=k,
            rrf_k=rrf_k,
            weights=[vector_weight, bm25_weight],
        )

    def dual_hybrid_search(
        self,
        original: str,
        rewritten: str | None = None,
        k: int = CANDIDATE_K,
        candidate_k: int = CANDIDATE_K,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[tuple[str, float]]:
        rankings = [
            self.hybrid_search(
                original,
                k=candidate_k,
                candidate_k=candidate_k,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
            )
        ]
        rewrite = (rewritten or "").strip()
        if rewrite and rewrite != original.strip():
            rankings.append(
                self.hybrid_search(
                    rewrite,
                    k=candidate_k,
                    candidate_k=candidate_k,
                    vector_weight=vector_weight,
                    bm25_weight=bm25_weight,
                )
            )
        if len(rankings) == 1:
            return rankings[0][:k]
        return rrf_fuse(rankings, k=k)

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
