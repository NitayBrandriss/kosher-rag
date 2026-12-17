"""Simple CLI that shows the RAG flow end-to-end.

Examples (from the repo root, with venv active):

  python main.py ingest          # PDFs → text → chunks → (embed+store if key set)
  python main.py ask "..."       # retrieve + answer (needs API key + prior ingest)
  python main.py status          # show folders / key / store count
"""

from __future__ import annotations

import argparse
import sys

from kosher_rag.answer import answer_question
from kosher_rag.chunk import chunk_documents
from kosher_rag.config import load_settings
from kosher_rag.ingest import load_pdfs
from kosher_rag.retrieve import retrieve
from kosher_rag.store import count_stored, upsert_embeddings


def cmd_status(_: argparse.Namespace) -> int:
    settings = load_settings()
    print("kosher-rag status")
    print(f"  pdf_dir:       {settings.pdf_dir.resolve()}")
    print(f"  chroma_dir:    {settings.chroma_dir.resolve()}")
    print(f"  chat_model:    {settings.chat_model}")
    print(f"  embed_model:   {settings.embedding_model}")
    print(f"  openai_key:    {'set' if settings.has_openai_key else 'MISSING'}")
    try:
        n = count_stored(settings)
        print(f"  stored_chunks: {n}")
    except Exception as exc:  # pragma: no cover - defensive for first-run chalk
        print(f"  stored_chunks: (unavailable: {exc})")
    return 0


def cmd_ingest(_: argparse.Namespace) -> int:
    """Load PDFs and chunk them. Embed+store only if OPENAI_API_KEY is set."""
    settings = load_settings()
    print(f"Looking for PDFs in {settings.pdf_dir.resolve()}")
    documents = load_pdfs(settings.pdf_dir)
    if not documents:
        return 1

    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunk(s) (naive character splitter — see chunk.py)")

    if not settings.has_openai_key:
        print(
            "\nOPENAI_API_KEY not set — stopping before embed/store.\n"
            "Copy .env.example → .env, add your key, then re-run:\n"
            "  python main.py ingest"
        )
        return 0

    # Import here so `ingest` without a key does not need a working embed path
    from kosher_rag.embed import embed_chunks

    print(f"Embedding with {settings.embedding_model} …")
    pairs = embed_chunks(chunks, settings=settings)
    n = upsert_embeddings(pairs, settings=settings)
    print(f"Stored {n} chunk(s) in Chroma at {settings.chroma_dir.resolve()}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = load_settings(require_openai=True)
    question = args.question.strip()
    print(f"Q: {question}")
    hits = retrieve(question, top_k=args.top_k, settings=settings)
    if not hits:
        print("No chunks retrieved.")
        return 1

    print(f"Retrieved {len(hits)} chunk(s):")
    for h in hits:
        page = f"p.{h.page_number}" if h.page_number is not None else "p.?"
        dist = f"{h.distance:.4f}" if h.distance is not None else "?"
        preview = h.text.replace("\n", " ")[:80]
        print(f"  - {h.source} {page} (distance={dist}): {preview}…")

    print("\nA:")
    print(answer_question(question, hits, settings=settings))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="kosher-rag: PDF ingest → chunk → embed → retrieve → answer"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show config and store status")
    p_status.set_defaults(func=cmd_status)

    p_ingest = sub.add_parser(
        "ingest",
        help="Load PDFs from data/pdfs/, chunk, and optionally embed+store",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question against the indexed chunks")
    p_ask.add_argument("question", type=str, help="Question to ask")
    p_ask.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many chunks to retrieve (default: 5)",
    )
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
