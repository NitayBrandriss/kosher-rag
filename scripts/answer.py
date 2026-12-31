"""Answer a kashrut question only from retrieved guide chunks."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieve import EMBED_MODEL, ROOT, Retriever


MODEL_PRICES = {
    "gpt-6-luna": {"input": 0.10, "output": 0.50},
    "gpt-6.1-terra": {"input": 1.00, "output": 5.00},
}
CODE_RE = re.compile(r"\d{2}-\d{2}-\d{2}")
VISUAL_KINDS = {"table_row", "table_cell", "figure"}
MAX_PAGE_IMAGES = 3

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sufficient", "answer", "citations"],
    "properties": {
        "sufficient": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["page", "quote"],
                "properties": {
                    "page": {"type": "integer"},
                    "quote": {"type": "string"},
                },
            },
        },
    },
}

SYSTEM_PROMPT = """אתה עונה על שאלות כשרות רק מתוך הקטעים שסופקו ממדריך השגחת כשרות בצה״ל.
כללים:
- אל תוסיף הלכה, מנהג, זמן המתנה, או ידע שלא כתוב בקטעים.
- אם הקטעים לא נותנים תשובה ברורה לשאלה, החזר sufficient=false ואמור שהמדריך לא נותן תשובה חד-משמעית.
- אם הקטע מדבר על מוצר, כלי או מקום מסוים, אל תחיל את הכלל על מוצר אחר.
- אם השאלה מבקשת תוכן של תיק, רשימה או מסמך, ענה רק אם הקטע מפרט את אותו תיק, רשימה או מסמך.
- אם השאלה מבקשת אישור של המשגיח והקטע דורש גורם אחר, אל תאשר את הפעולה.
- sufficient=true רק אם הקטעים עונים על השאלה עצמה. אם הם עוסקים בנושא קרוב בלבד, החזר sufficient=false.
- אל תסיק איסור או היתר לשאלה שהקטעים לא דנים בה במפורש.
- אם יש הבדל בין יחידה, כוורת, פילבוקס, רכש חוץ, מטבחון או משלחת, ציין את ההבדל רק אם הוא מופיע בקטעים.
- quote חייב להיות ציטוט קצר מתוך אחד הקטעים, בלי לנסח מחדש את הכלל.
- שמור מספרים וקודי הוראה כמו 05-02-14 בדיוק כפי שהם מופיעים.
- אם צורף צילום עמוד, הצילום הוא המקור הרשמי של אותו עמוד. אם הטקסט שחולץ סותר את הצילום, ענה לפי הצילום.
- אם צורפה היסטוריית שיחה, השתמש בה רק כדי להבין למה שאלת ההמשך מתייחסת. התשובה עצמה עדיין רק מהקטעים.
- אל תענה מתוך תשובה קודמת אם הקטעים הנוכחיים לא תומכים בכך.
- ענה בעברית קצרה וברורה."""

MAX_HISTORY_TURNS = 6
FOLLOWUP_PREFIXES = ("ומה", "ואם", "ולגבי", "ואז", "גם ", "אז ", "לגבי זה", "ובאותו")


def history_block(history: list[dict] | None) -> str:
    if not history:
        return ""
    lines = ["היסטוריית השיחה האחרונה (להבנת שאלות המשך בלבד):"]
    for turn in history[-MAX_HISTORY_TURNS:]:
        question = (turn.get("question") or "").strip()
        answer = (turn.get("answer") or "").strip()
        if not question:
            continue
        lines.append(f"משתמש: {question}")
        if answer:
            lines.append(f"עוזר: {answer}")
    return "\n".join(lines)


def is_followup(question: str, history: list[dict] | None) -> bool:
    if not history:
        return False
    text = (question or "").strip()
    if not text:
        return False
    if len(text) <= 28 or len(text.split()) <= 5:
        return True
    return text.startswith(FOLLOWUP_PREFIXES)


def retrieval_query(question: str, history: list[dict] | None) -> str:
    question = (question or "").strip()
    if not is_followup(question, history):
        return question
    previous = (history[-1].get("question") or "").strip()
    if not previous:
        return question
    return f"{previous} {question}"


def source_block(chunks: list[dict]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{index}] עמוד {chunk['page']} | {chunk['title']}\n{chunk['text']}"
        )
    return "\n\n".join(blocks)


def estimate_usd(model: str, usage) -> float:
    prices = MODEL_PRICES.get(model, {"input": 0.0, "output": 0.0})
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    return round(
        input_tokens / 1_000_000 * prices["input"] + output_tokens / 1_000_000 * prices["output"],
        6,
    )


class Answerer:
    def __init__(self, retriever: Retriever | None = None) -> None:
        load_dotenv(ROOT / ".env")
        self.retriever = retriever or Retriever()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.visual_pages = {
            int(chunk["page"])
            for chunk in self.retriever.chunks
            if chunk.get("kind") in VISUAL_KINDS
        }

    def retrieve(self, question: str, k: int = 6) -> list[dict]:
        ranked = self.retriever.hybrid_search(question, k=20)
        chunks = []
        for chunk_id, score in ranked[:k]:
            chunk = dict(self.retriever.by_id[chunk_id])
            chunk["score"] = score
            chunks.append(chunk)
        return chunks

    def visual_page_images(self, chunks: list[dict]) -> list[int]:
        pages: list[int] = []
        for chunk in chunks:
            page = int(chunk["page"])
            if page in self.visual_pages and page not in pages:
                pages.append(page)
            if len(pages) >= MAX_PAGE_IMAGES:
                break
        return pages

    def answer(
        self,
        question: str,
        model: str,
        k: int = 6,
        history: list[dict] | None = None,
    ) -> dict:
        history = history or []
        chunks = self.retrieve(retrieval_query(question, history), k=k)
        image_pages = self.visual_page_images(chunks)
        prompt_parts = []
        history_text = history_block(history)
        if history_text:
            prompt_parts.append(history_text)
        prompt_parts.append(f"שאלה נוכחית: {question}")
        prompt_parts.append(f"קטעים:\n{source_block(chunks)}")
        user_content: list[dict] = [
            {
                "type": "input_text",
                "text": "\n\n".join(prompt_parts),
            }
        ]
        for page in image_pages:
            png_path = ROOT / "data" / "pages" / f"page_{page:03d}.png"
            if not png_path.exists():
                continue
            encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
            user_content.append({"type": "input_text", "text": f"צילום רשמי של עמוד {page}:"})
            user_content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{encoded}",
                    "detail": "high",
                }
            )
        response = self.client.responses.create(
            model=model,
            reasoning={"effort": "none"},
            max_output_tokens=900,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "kashrut_answer",
                    "strict": True,
                    "schema": ANSWER_SCHEMA,
                }
            },
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        payload = json.loads(response.output_text)
        pages = []
        for citation in payload.get("citations") or []:
            page = int(citation["page"])
            if page not in pages:
                pages.append(page)
        return {
            "question": question,
            "model": model,
            "sufficient": bool(payload["sufficient"]),
            "answer": payload["answer"],
            "citations": payload["citations"],
            "pages": pages,
            "pngs": [f"data/pages/page_{page:03d}.png" for page in pages],
            "image_pages": image_pages,
            "sources": [
                {
                    "id": chunk["id"],
                    "page": chunk["page"],
                    "title": chunk["title"],
                    "png": chunk["png"],
                }
                for chunk in chunks
            ],
            "usd": estimate_usd(model, response.usage),
        }


def wrap_codes(text: str) -> str:
    escaped = html.escape(text or "")
    return CODE_RE.sub(lambda match: f'<span dir="ltr">{match.group(0)}</span>', escaped)
