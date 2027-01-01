"""Measure rewrite+dual retrieval variants and check the ship gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from answer import Answerer, is_followup
from retrieve import CANDIDATE_K, ROOT, Retriever, attach_next_pages, select_chunks


QUESTIONS_PATH = ROOT / "eval" / "questions.json"
OUT_PATH = ROOT / "documentation" / "reports" / "eval" / "gate_eval.json"
ANSWER_MODEL = "gpt-6-luna"

REQUIRED = [
    {"id": "kasher_utensils", "question": "איך מכשירים כלים?", "expect_pages": [103, 104]},
    {"id": "hagal_utensil", "question": "איך מגעילים כלי?", "expect_pages": [103, 104]},
    {"id": "meat_utensil_for_milk", "question": "מה עושים עם כלי בשרי שהשתמשו בו לחלב?", "expect_pages": [103]},
    {"id": "pillbox_kasher", "question": "איך מכשירים כלים בפילבוקס?", "expect_pages": [124]},
    {"id": "appliances_holiday", "question": "מה אסור לעשות במכשירי חשמל בחג?", "expect_pages": [111]},
    {"id": "keveret_file_short", "question": "מה חייב להיות בתיק של כוורת?", "expect_pages": [126]},
    {"id": "kitchenette_short", "question": "מותר להעביר אוכל ממטבחון לחדר אוכל?", "expect_pages": [122]},
    {"id": "fry_pan_short", "question": "איך מבדילים בין כלי טיגון בשרי לחלבי?", "expect_pages": [60]},
]

VARIANTS = [
    {"id": "w50_k6", "vector_weight": 1.0, "bm25_weight": 1.0, "k": 6},
    {"id": "w50_k8", "vector_weight": 1.0, "bm25_weight": 1.0, "k": 8},
    {"id": "w65_k6", "vector_weight": 0.35, "bm25_weight": 0.65, "k": 6},
    {"id": "w65_k8", "vector_weight": 0.35, "bm25_weight": 0.65, "k": 8},
]


def page_rank(retriever: Retriever, ranked: list[tuple[str, float]], pages: list[int]) -> dict[int, int | None]:
    found = {page: None for page in pages}
    for rank, (chunk_id, _) in enumerate(ranked, start=1):
        page = int(retriever.by_id[chunk_id]["page"])
        if page in found and found[page] is None:
            found[page] = rank
    return found


def first_page_rank(retriever: Retriever, ranked: list[tuple[str, float]], page: int) -> int | None:
    return page_rank(retriever, ranked, [page])[page]


def non_halachic(retriever: Retriever, chunks: list[dict]) -> list[str]:
    return [chunk["id"] for chunk in chunks if not chunk.get("halachic")]


def score_variant(
    retriever: Retriever,
    ranked: list[tuple[str, float]],
    expect_pages: list[int],
    k: int,
) -> dict:
    selected = attach_next_pages(
        retriever,
        select_chunks(retriever, ranked, k=k, per_page=3),
        per_page=3,
    )
    selected_pages = [int(chunk["page"]) for chunk in selected]
    ranks = page_rank(retriever, ranked, expect_pages)
    return {
        "ranks": ranks,
        "in_top_5": any(rank is not None and rank <= 5 for rank in ranks.values()),
        "in_top_20": any(rank is not None and rank <= 20 for rank in ranks.values()),
        "in_final_context": any(page in selected_pages for page in expect_pages),
        "selected_pages": selected_pages,
        "leaks": non_halachic(retriever, selected),
        "pages_in_context": {str(page): page in selected_pages for page in expect_pages},
    }


def choose_variant(rows: list[dict]) -> str:
    required_ids = {"kasher_utensils", "pillbox_kasher", "appliances_holiday"}
    scored = []
    for variant in VARIANTS:
        required_ok = True
        hits_22 = 0
        utensils_pages = set()
        for row in rows:
            result = row["variants"][variant["id"]]
            if row["id"] in required_ids and not result["in_final_context"]:
                required_ok = False
            if row["id"] == "kasher_utensils":
                utensils_pages = {int(page) for page, present in result["pages_in_context"].items() if present}
            if row.get("scored_22") and result["in_top_5"]:
                hits_22 += 1
        scored.append(
            {
                "id": variant["id"],
                "required_ok": required_ok and {103, 104}.issubset(utensils_pages),
                "hits_22": hits_22,
                "k": variant["k"],
                "bm25_weight": variant["bm25_weight"],
            }
        )
    eligible = [item for item in scored if item["required_ok"] and item["hits_22"] >= 19]
    if not eligible:
        eligible = scored
    eligible.sort(key=lambda item: (not item["required_ok"], -item["hits_22"], item["k"], -item["bm25_weight"]))
    return eligible[0]["id"], scored


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    followup_history = [{"question": "איך מכשירים כלים?", "answer": "בודקים במדריך."}]
    followup_checks = {
        "short_standalone": is_followup("איך מכשירים כלים?", None) is False,
        "short_with_history_not_followup": is_followup("איך מכשירים כלים?", followup_history) is False,
        "real_followup": is_followup("ומה לגבי פילבוקס?", followup_history) is True,
        "pronoun_followup": is_followup("ומה עם זה?", followup_history) is True,
    }
    print("followup", followup_checks)

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    answerer = Answerer(retriever)
    rows = []

    eval_specs = []
    for spec in questions:
        if spec["expect_page"] is None:
            continue
        eval_specs.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "expect_pages": [spec["expect_page"]],
                "scored_22": True,
            }
        )
    seen = {item["id"] for item in eval_specs}
    for spec in REQUIRED:
        if spec["id"] not in seen:
            eval_specs.append({**spec, "scored_22": False})

    for spec in eval_specs:
        rewritten = answerer.rewrite_search_query(spec["question"])
        row = {
            "id": spec["id"],
            "question": spec["question"],
            "rewritten": rewritten,
            "expect_pages": spec["expect_pages"],
            "scored_22": spec["scored_22"],
            "variants": {},
        }
        print(f"Q: {spec['question']}")
        print(f"  rewrite: {rewritten}")
        for variant in VARIANTS:
            ranked = retriever.dual_hybrid_search(
                spec["question"],
                rewritten,
                k=CANDIDATE_K,
                candidate_k=CANDIDATE_K,
                vector_weight=variant["vector_weight"],
                bm25_weight=variant["bm25_weight"],
            )
            packed = score_variant(retriever, ranked, spec["expect_pages"], variant["k"])
            row["variants"][variant["id"]] = packed
            print(
                f"  {variant['id']} top5={packed['in_top_5']} "
                f"top20={packed['in_top_20']} final={packed['in_final_context']} "
                f"pages={packed['selected_pages']}"
            )
        print()
        rows.append(row)

    chosen, variant_scores = choose_variant(rows)
    chosen_spec = next(item for item in VARIANTS if item["id"] == chosen)
    answerer.answer_k = chosen_spec["k"]
    answerer.vector_weight = chosen_spec["vector_weight"]
    answerer.bm25_weight = chosen_spec["bm25_weight"]

    citations = []
    answer_usd = 0.0
    cite_ids = {"kasher_utensils", "pillbox_kasher", "appliances_holiday"}
    for spec in REQUIRED:
        if spec["id"] not in cite_ids:
            continue
        result = answerer.answer(spec["question"], ANSWER_MODEL, k=chosen_spec["k"])
        answer_usd += result["usd"]
        cited_pages = result.get("pages") or []
        citations.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "rewritten_query": result.get("rewritten_query"),
                "sufficient": result["sufficient"],
                "answer": result["answer"],
                "cited_pages": cited_pages,
                "cited_in_answer": any(page in cited_pages for page in spec["expect_pages"]),
                "source_pages": [source["page"] for source in result["sources"]],
                "usd": result["usd"],
            }
        )
        print(
            f"answer {spec['id']} cited={cited_pages} "
            f"hit={citations[-1]['cited_in_answer']} ${result['usd']}"
        )

    chosen_rows = []
    hits_22 = 0
    leaks = []
    for row in rows:
        packed = row["variants"][chosen]
        if row["scored_22"] and packed["in_top_5"]:
            hits_22 += 1
        if packed["leaks"]:
            leaks.append({"id": row["id"], "ids": packed["leaks"]})
        chosen_rows.append(
            {
                "id": row["id"],
                "question": row["question"],
                "rewritten": row["rewritten"],
                "expect_pages": row["expect_pages"],
                "in_top_20": packed["in_top_20"],
                "in_final_context": packed["in_final_context"],
                "pages_in_context": packed["pages_in_context"],
                "selected_pages": packed["selected_pages"],
                "ranks": packed["ranks"],
            }
        )

    required_lookup = {row["id"]: row for row in chosen_rows}
    utensils = required_lookup["kasher_utensils"]
    gates = {
        "followup": all(followup_checks.values()),
        "utensils_pages": utensils["pages_in_context"].get("103") and utensils["pages_in_context"].get("104"),
        "utensils_cited": next(item["cited_in_answer"] for item in citations if item["id"] == "kasher_utensils"),
        "pillbox": required_lookup["pillbox_kasher"]["in_final_context"],
        "appliances": required_lookup["appliances_holiday"]["in_final_context"],
        "hits_22": hits_22 >= 19,
        "no_leaks": not leaks,
    }
    report = {
        "followup_checks": followup_checks,
        "variant_scores": variant_scores,
        "chosen_variant": chosen,
        "chosen_settings": chosen_spec,
        "hits_22": hits_22,
        "leaks": leaks,
        "gates": gates,
        "passed": all(gates.values()),
        "rewrite_usd": round(sum(answerer._rewrite_usd.values()), 6),
        "answer_usd": round(answer_usd, 6),
        "citations": citations,
        "rows": chosen_rows,
        "all_variants": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"chosen": chosen, "hits_22": hits_22, "gates": gates, "passed": report["passed"]}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
