"""Generate an answer from retrieved context + the user question (OpenAI chat).

Requires OPENAI_API_KEY.
"""

from __future__ import annotations

from kosher_rag.config import Settings, load_settings
from kosher_rag.embed import get_openai_client
from kosher_rag.retrieve import RetrievedChunk


SYSTEM_PROMPT = """You are a helpful assistant answering questions using ONLY the
provided context excerpts from the user's PDF documents.

Rules:
- If the context is not enough, say so clearly — do not invent facts.
- Cite sources by file name and page when you can (e.g. [file.pdf p.3]).
- Keep answers clear and concise.
"""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a single context block for the prompt.

    TODO (learn/decide): citation format, max context length, ordering.
    """
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        page = f"p.{chunk.page_number}" if chunk.page_number is not None else "p.?"
        parts.append(
            f"[{i}] ({chunk.source} {page})\n{chunk.text}"
        )
    return "\n\n".join(parts)


def answer_question(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    settings: Settings | None = None,
) -> str:
    """Call the chat model with question + retrieved context.

    TODO (learn/decide):
    - Temperature / other generation knobs
    - Whether to refuse when retrieval scores are weak
    - Streaming answers for the CLI
    - Stretch: clarifying follow-ups when context is thin
    """
    settings = settings or load_settings(require_openai=True)
    if not chunks:
        return (
            "I don't have any retrieved context yet. "
            "Ingest PDFs first (`python main.py ingest`), then ask again."
        )

    client = get_openai_client(settings)
    user_content = (
        f"Context:\n{build_context(chunks)}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the context above."
    )

    response = client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
    )
    message = response.choices[0].message.content
    return (message or "").strip()
