"""Recheck the questions where the answer pass was ambiguous."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from answer import Answerer
from retrieve import Retriever


QUESTIONS = [
    "מה חייב להימצא בתיק הכשרות של זכיין בכוורת?",
    "איזו כשרות נדרשת לבשר ולחלב שנמכרים בדוכן כוורת?",
    "האם מותר לבשל בשר בחלב במטבח צבאי אם המשגיח מאשר?",
    "האם סופגניות חייבות בהפרשת חלה?",
    "מה כשרות המוצרים בחיבוק חם?",
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    answerer = Answerer(Retriever())
    for question in QUESTIONS:
        print("Q:", question)
        for model in ("gpt-6-luna", "gpt-6.1-terra"):
            result = answerer.answer(question, model)
            print(model, "sufficient=", result["sufficient"], "pages=", result["pages"], "images=", result["image_pages"], result["usd"])
            print(result["answer"])
            print("---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
