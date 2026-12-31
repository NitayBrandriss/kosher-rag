"""Compare luna and terra answers on the eval questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from answer import Answerer
from retrieve import ROOT, Retriever


QUESTIONS_PATH = ROOT / "eval" / "questions.json"
OUT_PATH = ROOT / "data" / "answers" / "compare.json"
MODELS = ("gpt-6-luna", "gpt-6.1-terra")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    answerer = Answerer(Retriever())
    rows = []
    totals = {model: 0.0 for model in MODELS}

    for spec in questions:
        row = {"id": spec["id"], "kind": spec["kind"], "question": spec["question"], "expect_page": spec["expect_page"]}
        print("Q:", spec["question"])
        for model in MODELS:
            result = answerer.answer(spec["question"], model)
            totals[model] += result["usd"]
            page_hit = spec["expect_page"] in result["pages"] if spec["expect_page"] else None
            row[model] = {
                "sufficient": result["sufficient"],
                "answer": result["answer"],
                "citations": result["citations"],
                "pages": result["pages"],
                "image_pages": result.get("image_pages") or [],
                "page_hit": page_hit,
                "usd": result["usd"],
            }
            print(
                f"  {model} sufficient={result['sufficient']} pages={result['pages']} "
                f"hit={page_hit} ${result['usd']}"
            )
            print("   ", result["answer"][:180].replace("\n", " "))
        print()
        rows.append(row)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary = {"usd": {model: round(value, 6) for model, value in totals.items()}, "rows": rows}
    OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["usd"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
