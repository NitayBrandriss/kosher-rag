"""Compare PyMuPDF text, page PNGs, and gpt-6-luna vision JSON on 6 sample pages."""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "Docs"
PAGES_DIR = ROOT / "data" / "pages"
OUT_DIR = ROOT / "data" / "extract_sample"
SAMPLE_PAGES = (10, 14, 33, 43, 60, 134)
DPI = 200
MODEL = "gpt-6-luna"
INPUT_PRICE_PER_M = 0.10
CACHED_INPUT_PRICE_PER_M = 0.01
OUTPUT_PRICE_PER_M = 0.50
CONTEXT_WINDOW = 28

# Instruction codes, decimals, ranges, and plain numbers. Order-independent later.
NUMBER_RE = re.compile(
    r"(?<!\w)("
    r"\d{2}-\d{2}-\d{2}"
    r"|\d+(?:[.,]\d+)?"
    r")(?!\w)"
)
HEBREW_WORD_RE = re.compile(r"[\u0590-\u05FF]{2,}")
JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

VISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "page",
        "headings",
        "cards",
        "tables",
        "figures",
        "numbers",
        "full_text",
        "notes",
    ],
    "properties": {
        "page": {"type": "integer"},
        "headings": {"type": "array", "items": {"type": "string"}},
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "text"],
                "properties": {
                    "title": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
        },
        "tables": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "markdown"],
                "properties": {
                    "title": {"type": "string"},
                    "markdown": {"type": "string"},
                },
            },
        },
        "figures": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["caption", "description"],
                "properties": {
                    "caption": {"type": "string"},
                    "description": {"type": "string"},
                },
            },
        },
        "numbers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["value", "context"],
                "properties": {
                    "value": {"type": "string"},
                    "context": {"type": "string"},
                },
            },
        },
        "full_text": {"type": "string"},
        "notes": {"type": "string"},
    },
}

PROMPT = """אתה מחלץ תוכן מעמוד של מדריך השגחת כשרות בצה״ל.
קרא את העמוד מימין לשמאל, מלמעלה למטה, לפי מה שרואים בצילום.

כללים מחייבים:
- העתק מספרים, כמויות, טמפרטורות, מק״טים וקודי הוראה כמו שהם מופיעים, כולל מקפים ונקודות.
- אל תנחש טקסט חסר, מטושטש או חתוך. אם משהו לא קריא, כתוב [לא קריא].
- אל תוסיף הלכה, הסבר או כלל שלא כתוב בעמוד.
- אל תמזג כרטיסים או כלים שונים. כל כרטיס נשאר נפרד.
- אם יש טבלה, שמור את כותרות העמודות ואת כל השורות ב-Markdown.
- אם יש איור, תאר רק את מה שנראה, ושמור את הכיתוב אם יש.
- החזר JSON בלבד, בלי טקסט מסביב.

שדות:
- page: מספר העמוד המודפס אם הוא מופיע, אחרת מספר העמוד שקיבלת.
- headings: כותרות לפי סדר הקריאה.
- cards: כרטיסי מוצר/כלי/סעיף, כל אחד עם title ו-text.
- tables: טבלאות עם title ו-markdown.
- figures: איורים עם caption ו-description.
- numbers: כל מספר או קוד שמופיע בעמוד, עם value והקשר קצר של 20-30 תווים.
- full_text: כל הטקסט הקריא בעמוד לפי סדר הקריאה, כולל טבלאות וכיתובי איורים.
- notes: הערות על בעיות קריאה בלבד, או מחרוזת ריקה.
"""


def find_pdf() -> Path:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {PDF_DIR}")
    return pdfs[0]


def page_stem(page_number: int) -> str:
    return f"page_{page_number:03d}"


def extract_numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text or "")


def normalize_number(value: str) -> str:
    return value.replace(",", ".").strip()


def number_counter(values: list[str]) -> Counter[str]:
    return Counter(normalize_number(v) for v in values)


def nearby_context(text: str, number: str, window: int = CONTEXT_WINDOW) -> list[str]:
    contexts: list[str] = []
    if not text:
        return contexts
    start = 0
    needle = number
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        left = max(0, idx - window)
        right = min(len(text), idx + len(needle) + window)
        snippet = re.sub(r"\s+", " ", text[left:right]).strip()
        contexts.append(snippet)
        start = idx + len(needle)
    return contexts


def hebrew_neighbors(snippet: str) -> set[str]:
    return set(HEBREW_WORD_RE.findall(snippet))


def compare_number_contexts(
    pymupdf_text: str,
    vision_text: str,
    numbers: list[str],
) -> list[dict]:
    rows = []
    for number in numbers:
        pdf_contexts = nearby_context(pymupdf_text, number)
        vis_contexts = nearby_context(vision_text, number)
        pdf_words = set().union(*(hebrew_neighbors(c) for c in pdf_contexts)) if pdf_contexts else set()
        vis_words = set().union(*(hebrew_neighbors(c) for c in vis_contexts)) if vis_contexts else set()
        overlap = sorted(pdf_words & vis_words)
        union = pdf_words | vis_words
        score = (len(overlap) / len(union)) if union else 0.0
        rows.append(
            {
                "number": number,
                "pymupdf_contexts": pdf_contexts[:4],
                "vision_contexts": vis_contexts[:4],
                "shared_hebrew_words": overlap,
                "overlap_score": round(score, 3),
                "suspicious": bool(pdf_contexts and vis_contexts and score < 0.15),
            }
        )
    return rows


def vision_plain_text(payload: dict) -> str:
    parts: list[str] = [payload.get("full_text") or ""]
    for heading in payload.get("headings") or []:
        parts.append(heading)
    for card in payload.get("cards") or []:
        parts.append(card.get("title") or "")
        parts.append(card.get("text") or "")
    for table in payload.get("tables") or []:
        parts.append(table.get("title") or "")
        parts.append(table.get("markdown") or "")
    for figure in payload.get("figures") or []:
        parts.append(figure.get("caption") or "")
        parts.append(figure.get("description") or "")
    for item in payload.get("numbers") or []:
        parts.append(item.get("value") or "")
        parts.append(item.get("context") or "")
    return "\n".join(part for part in parts if part)


def parse_json_payload(raw: str) -> dict:
    text = (raw or "").strip()
    text = JSON_FENCE_RE.sub("", text).strip()
    return json.loads(text)


def usage_cost(usage) -> dict:
    if usage is None:
        return {
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "usd": 0.0,
        }
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    details = getattr(usage, "input_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    out_details = getattr(usage, "output_tokens_details", None)
    reasoning = int(getattr(out_details, "reasoning_tokens", 0) or 0) if out_details else 0
    uncached = max(0, input_tokens - cached)
    usd = (
        uncached * INPUT_PRICE_PER_M
        + cached * CACHED_INPUT_PRICE_PER_M
        + output_tokens * OUTPUT_PRICE_PER_M
    ) / 1_000_000
    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "usd": round(usd, 6),
    }


def render_and_extract(doc, page_number: int) -> dict:
    page = doc[page_number - 1]
    stem = page_stem(page_number)
    png_path = PAGES_DIR / f"{stem}.png"
    pix = page.get_pixmap(dpi=DPI, alpha=False)
    pix.save(png_path)

    text_default = page.get_text("text") or ""
    text_sorted = page.get_text("text", sort=True) or ""
    blocks = page.get_text("blocks", sort=True) or []
    block_lines = []
    for block in blocks:
        if len(block) >= 5 and isinstance(block[4], str) and block[4].strip():
            x0, y0, x1, y1 = block[:4]
            block_lines.append(f"[{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}]\n{block[4].rstrip()}")

    (OUT_DIR / f"{stem}.pymupdf.txt").write_text(text_default, encoding="utf-8")
    (OUT_DIR / f"{stem}.pymupdf.sort.txt").write_text(text_sorted, encoding="utf-8")
    (OUT_DIR / f"{stem}.pymupdf.blocks.txt").write_text("\n\n".join(block_lines), encoding="utf-8")

    return {
        "page": page_number,
        "png_path": png_path,
        "width": pix.width,
        "height": pix.height,
        "text_default": text_default,
        "text_sorted": text_sorted,
    }


def call_vision(client: OpenAI, page_number: int, png_path: Path) -> tuple[dict, dict, str]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    prompt = f"{PROMPT}\nמספר העמוד לבדיקה: {page_number}\n"
    last_error = None
    raw = ""
    usage_info = usage_cost(None)

    for attempt in range(1, 3):
        try:
            response = client.responses.create(
                model=MODEL,
                reasoning={"effort": "none"},
                max_output_tokens=8000,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "kashrut_page_extract",
                        "strict": True,
                        "schema": VISION_SCHEMA,
                    }
                },
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/png;base64,{b64}",
                                "detail": "high",
                            },
                        ],
                    }
                ],
            )
            raw = response.output_text or ""
            usage_info = usage_cost(response.usage)
            payload = parse_json_payload(raw)
            return payload, usage_info, raw
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"  vision attempt {attempt} failed for page {page_number}: {exc}", flush=True)
            time.sleep(2 * attempt)

    raise RuntimeError(f"Vision extraction failed for page {page_number}: {last_error}\nRAW:\n{raw}")


def compare_page(extracted: dict, vision: dict) -> dict:
    # sort=True reverses Hebrew letters on this PDF, so compare against default order.
    pdf_text = extracted["text_default"] or extracted["text_sorted"]
    vis_text = vision_plain_text(vision)
    pdf_numbers = extract_numbers(pdf_text)
    vis_numbers = extract_numbers(vis_text)
    pdf_set = set(normalize_number(n) for n in pdf_numbers)
    vis_set = set(normalize_number(n) for n in vis_numbers)
    shared = sorted(pdf_set & vis_set, key=lambda x: (len(x), x))
    only_pdf = sorted(pdf_set - vis_set, key=lambda x: (len(x), x))
    only_vision = sorted(vis_set - pdf_set, key=lambda x: (len(x), x))
    context_rows = compare_number_contexts(pdf_text, vis_text, shared)
    suspicious = [row for row in context_rows if row["suspicious"]]
    return {
        "page": extracted["page"],
        "png": str(extracted["png_path"].relative_to(ROOT)).replace("\\", "/"),
        "image_size": [extracted["width"], extracted["height"]],
        "pymupdf_chars": len(extracted["text_default"]),
        "pymupdf_sort_chars": len(extracted["text_sorted"]),
        "vision_chars": len(vis_text),
        "pymupdf_numbers": pdf_numbers,
        "vision_numbers": vis_numbers,
        "pymupdf_number_counts": dict(number_counter(pdf_numbers)),
        "vision_number_counts": dict(number_counter(vis_numbers)),
        "shared_numbers": shared,
        "only_pymupdf": only_pdf,
        "only_vision": only_vision,
        "context_checks": context_rows,
        "suspicious_contexts": suspicious,
        "vision_notes": vision.get("notes") or "",
        "vision_headings": vision.get("headings") or [],
        "vision_card_titles": [c.get("title") for c in (vision.get("cards") or [])],
        "vision_table_titles": [t.get("title") for t in (vision.get("tables") or [])],
        "vision_figure_count": len(vision.get("figures") or []),
    }


def md_escape(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def write_report(pdf_path: Path, page_reports: list[dict], usages: list[dict]) -> Path:
    total_usd = round(sum(u["usd"] for u in usages), 6)
    total_in = sum(u["input_tokens"] for u in usages)
    total_out = sum(u["output_tokens"] for u in usages)
    total_reason = sum(u["reasoning_tokens"] for u in usages)
    lines = [
        "# דוח ניסוי חילוץ על 6 עמודים",
        "",
        f"- קובץ: `{pdf_path.name}`",
        f"- מודל: `{MODEL}` עם `reasoning.effort=none`",
        f"- רזולוציה: {DPI} DPI",
        f"- טוקנים: input {total_in}, output {total_out}, reasoning {total_reason}",
        f"- עלות משוערת לפי usage: **${total_usd:.4f}**",
        "",
        "השוואת המספרים אינה תלויה בסדר RTL. פער מספרים או הקשר חשוד דורש קריאה ידנית מול צילום העמוד.",
        "",
    ]
    for report, usage in zip(page_reports, usages):
        lines.extend(
            [
                f"## עמוד {report['page']}",
                "",
                f"- צילום: `{report['png']}` ({report['image_size'][0]}x{report['image_size'][1]})",
                f"- תווי PyMuPDF: {report['pymupdf_chars']} / עם sort: {report['pymupdf_sort_chars']} (sort הופך אותיות עבריות במדריך הזה)",
                f"- תווי Vision: {report['vision_chars']}",
                f"- עלות העמוד: ${usage['usd']:.4f} (in {usage['input_tokens']}, out {usage['output_tokens']}, reasoning {usage['reasoning_tokens']})",
                f"- כותרות Vision: {', '.join(report['vision_headings']) or '—'}",
                f"- כרטיסים: {', '.join(t for t in report['vision_card_titles'] if t) or '—'}",
                f"- טבלאות: {', '.join(t for t in report['vision_table_titles'] if t) or '—'}",
                f"- איורים שתוארו: {report['vision_figure_count']}",
                f"- הערות Vision: {report['vision_notes'] or '—'}",
                "",
                f"- מספרים משותפים: {', '.join(report['shared_numbers']) or '—'}",
                f"- רק ב-PyMuPDF: {', '.join(report['only_pymupdf']) or '—'}",
                f"- רק ב-Vision: {', '.join(report['only_vision']) or '—'}",
                "",
            ]
        )
        if report["suspicious_contexts"]:
            lines.append("הקשרים חשודים ליד מספרים משותפים:")
            lines.append("")
            lines.append("| מספר | חפיפת מילים | הקשר PyMuPDF | הקשר Vision |")
            lines.append("| --- | --- | --- | --- |")
            for row in report["suspicious_contexts"]:
                pdf_ctx = md_escape(" / ".join(row["pymupdf_contexts"][:2]))
                vis_ctx = md_escape(" / ".join(row["vision_contexts"][:2]))
                lines.append(
                    f"| {row['number']} | {row['overlap_score']} | {pdf_ctx} | {vis_ctx} |"
                )
            lines.append("")
        else:
            lines.append("לא נמצאו הקשרים חשודים אוטומטית ליד המספרים המשותפים.")
            lines.append("")

        lines.append("כל בדיקות ההקשר:")
        lines.append("")
        lines.append("| מספר | חפיפה | חשוד | מילים משותפות |")
        lines.append("| --- | --- | --- | --- |")
        for row in report["context_checks"]:
            shared_words = ", ".join(row["shared_hebrew_words"][:8]) or "—"
            lines.append(
                f"| {row['number']} | {row['overlap_score']} | {'כן' if row['suspicious'] else 'לא'} | {shared_words} |"
            )
        if not report["context_checks"]:
            lines.append("| — | — | — | אין מספרים משותפים |")
        lines.append("")

    report_path = ROOT / "documentation" / "reports" / "extraction" / "sample.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is missing", file=sys.stderr)
        return 1

    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = find_pdf()
    print(f"PDF: {pdf_path.name}")
    doc = pymupdf.open(pdf_path)
    print(f"pages in PDF: {doc.page_count}")

    client = OpenAI()
    page_reports = []
    usages = []

    for page_number in SAMPLE_PAGES:
        print(f"page {page_number}: render + pymupdf", flush=True)
        extracted = render_and_extract(doc, page_number)
        print(
            f"  png {extracted['width']}x{extracted['height']}, "
            f"text {len(extracted['text_default'])} chars, "
            f"sort {len(extracted['text_sorted'])} chars",
            flush=True,
        )
        print(f"page {page_number}: vision", flush=True)
        vision, usage, raw = call_vision(client, page_number, extracted["png_path"])
        stem = page_stem(page_number)
        (OUT_DIR / f"{stem}.vision.json").write_text(
            json.dumps(vision, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (OUT_DIR / f"{stem}.vision.raw.txt").write_text(raw, encoding="utf-8")
        comparison = compare_page(extracted, vision)
        (OUT_DIR / f"{stem}.numbers.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        page_reports.append(comparison)
        usages.append(usage)
        print(
            f"  usage in={usage['input_tokens']} out={usage['output_tokens']} "
            f"reasoning={usage['reasoning_tokens']} usd={usage['usd']}",
            flush=True,
        )

    summary = {
        "pdf": pdf_path.name,
        "model": MODEL,
        "dpi": DPI,
        "pages": page_reports,
        "usage": usages,
        "total_usd": round(sum(u["usd"] for u in usages), 6),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path = write_report(pdf_path, page_reports, usages)
    print(f"wrote {report_path}")
    print(f"total usd: {summary['total_usd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
