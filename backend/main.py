"""Public ask API for the kashrut demo."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

def find_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here.parent, here, Path.cwd(), Path.cwd().parent]:
        if (candidate / "scripts" / "retrieve.py").exists():
            return candidate
    return here.parent


ROOT = find_root()
sys.path.insert(0, str(ROOT / "scripts"))

from answer import (  # noqa: E402
    GENERIC_ERROR_MESSAGE,
    MAX_HISTORY_TURNS,
    Answerer,
    classify_openai_error,
    page_image_url,
    public_error_message,
)
from retrieve import Retriever  # noqa: E402


ANSWER_MODEL = "gpt-6-luna"
MAX_QUESTION_CHARS = 500
MAX_HISTORY_QUESTION_CHARS = 500
MAX_HISTORY_ANSWER_CHARS = 2000

app = FastAPI(title="Kashrut guide demo")
_answerer: Answerer | None = None


class HistoryTurn(BaseModel):
    question: str = ""
    answer: str = ""
    role: str | None = None


class AskRequest(BaseModel):
    question: str = ""
    history: list[HistoryTurn] = Field(default_factory=list)


def get_answerer() -> Answerer:
    global _answerer
    if _answerer is None:
        _answerer = Answerer(Retriever())
    return _answerer


def clean_history(turns: list[HistoryTurn]) -> list[dict]:
    cleaned: list[dict] = []
    for turn in turns[-MAX_HISTORY_TURNS:]:
        if turn.role not in (None, "user", "assistant"):
            raise ValueError("history role is not allowed")
        question = (turn.question or "").strip()
        answer = (turn.answer or "").strip()
        if len(question) > MAX_HISTORY_QUESTION_CHARS or len(answer) > MAX_HISTORY_ANSWER_CHARS:
            raise ValueError("history turn is too long")
        if question:
            cleaned.append({"question": question, "answer": answer})
    return cleaned


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/ask")
def ask(payload: AskRequest):
    question = (payload.question or "").strip()
    if not question:
        return JSONResponse({"error": "כתבו שאלה לפני השליחה.", "kind": "invalid"}, status_code=400)
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": "השאלה ארוכה מדי.", "kind": "invalid"}, status_code=400)
    if len(payload.history) > MAX_HISTORY_TURNS:
        return JSONResponse({"error": "היסטוריית השיחה ארוכה מדי.", "kind": "invalid"}, status_code=400)
    try:
        history = clean_history(payload.history)
    except ValueError as exc:
        return JSONResponse({"error": str(exc), "kind": "invalid"}, status_code=400)

    try:
        result = get_answerer().answer(question, ANSWER_MODEL, history=history)
    except Exception as exc:
        kind = classify_openai_error(exc) or "error"
        status = 429 if kind == "rate_limit" else 503 if kind == "quota" else 500
        return JSONResponse(
            {"error": public_error_message(exc) if kind != "error" else GENERIC_ERROR_MESSAGE, "kind": kind},
            status_code=status,
        )

    pages = result.get("pages") or []
    return {
        "sufficient": bool(result.get("sufficient")),
        "answer": result.get("answer") or "",
        "citations": result.get("citations") or [],
        "pages": pages,
        "image_urls": [page_image_url(int(page)) for page in pages],
    }
