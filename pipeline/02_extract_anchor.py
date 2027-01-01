"""Text-anchored Vision extraction on the 6 sample pages."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import unicodedata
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
PYMUPDF_DIR = ROOT / "data" / "extract_sample"
OUT_ROOT = ROOT / "data" / "extract_anchor"
SAMPLE_PAGES = (10, 14, 33, 43, 60, 134)

MODEL_PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached": 0.01, "output": 0.50},
    "gpt-6.1-terra": {"input": 1.00, "cached": 0.05, "output": 5.00},
}

NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
TOKEN_RE = re.compile(r"[א-ת]+|\d{2}-\d{2}-\d{2}|\d+(?:[.,]\d+)?")
NUMBER_RE = re.compile(r"(?<!\w)(\d{2}-\d{2}-\d{2}|\d+(?:[.,]\d+)?)(?!\w)")
JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
QUOTE_MAP = str.maketrans(
    {
        "״": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "׳": "'",
        "’": "'",
        "‘": "'",
        "־": "-",
        "–": "-",
        "—": "-",
    }
)

VISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["page", "headings", "cards", "tables", "figures", "numbers", "notes"],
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
        "notes": {"type": "string"},
    },
}

PROMPT = """אתה מסדר תוכן מעמוד של מדריך השגחת כשרות בצה״ל.
תקבל צילום של העמוד וגם טקסט שחולץ מ-PyMuPDF.

חלוקת תפקידים:
- התמונה קובעת סדר קריאה מימין לשמאל, מבנה טבלה, שיוך עמודות, מספרים בהקשר, וקודים עם מקף.
- טקסט PyMuPDF הוא עוגן איות בלבד למילים, שמות מוצרים, שמות חרקים וראשי תיבות.
- אל תעתיק מ-PyMuPDF ניקוד שבור, מספרים דבוקים למילים, או קודים שפורקו. אם בטקסט כתוב עַשְׁנּור הקמח, ק״ג ביום10, חיילים.500 או 02 / 14 במקום 05-02-14, תקן לפי התמונה.
- אל תמציא מילה, תא, מספר או כלל שלא מופיעים בתמונה או בטקסט.
- אם משהו לא קריא, כתוב [לא קריא].
- אל תוסיף הלכה או הסבר.

החזר JSON בלבד עם יחידות מובנות, בלי שדה full_text:
- page: מספר העמוד.
- headings: כותרות לפי סדר הקריאה.
- cards: כרטיסים או סעיפים, כל אחד עם title ו-text. אל תמזג כרטיסים שונים.
- tables: טבלאות עם title ו-markdown, כולל כותרות עמודות וכל השורות.
- figures: איורים עם caption ו-description. תיאור האיור לא מחליף את הטקסט המתומלל.
- numbers: כל מספר או קוד, עם value והקשר קצר.
- notes: הערות קריאה בלבד, או מחרוזת ריקה.
"""

PAGE_14_EXTRA = """
בעמוד הזה יש רשת תמונות של חרקים. לכל חרק:
- שמור את הכיתוב המדויק כפי שמופיע ליד התמונה.
- הוסף ב-figures תיאור ויזואלי קצר של מה שנראה בתמונה.
- אל תחליף את שם החרק בתיאור.
"""


def find_pdf() -> Path:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {PDF_DIR}")
    return pdfs[0]


def page_stem(page_number: int) -> str:
    return f"page_{page_number:03d}"


def run_dir(model: str, effort: str, dpi: int) -> Path:
    safe_model = model.replace(".", "_")
    path = OUT_ROOT / f"{safe_model}_{effort}_{dpi}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def letter_count(text: str) -> int:
    return len(re.findall(r"[\u0590-\u05FFA-Za-z0-9]", text or ""))


def parse_json_payload(raw: str) -> dict:
    text = JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
    return json.loads(text)


def build_full_text(payload: dict) -> str:
    parts: list[str] = []
    for heading in payload.get("headings") or []:
        if heading:
            parts.append(heading)
    for card in payload.get("cards") or []:
        title = (card.get("title") or "").strip()
        text = (card.get("text") or "").strip()
        if title:
            parts.append(title)
        if text:
            parts.append(text)
    for table in payload.get("tables") or []:
        title = (table.get("title") or "").strip()
        markdown = (table.get("markdown") or "").strip()
        if title:
            parts.append(title)
        if markdown:
            parts.append(markdown)
    for figure in payload.get("figures") or []:
        caption = (figure.get("caption") or "").strip()
        if caption:
            parts.append(caption)
    for item in payload.get("numbers") or []:
        value = (item.get("value") or "").strip()
        context = (item.get("context") or "").strip()
        if value:
            parts.append(f"{value} {context}".strip())
    return "\n".join(parts)


def transcribed_text(payload: dict) -> str:
    return build_full_text(payload)


def normalize_tokens(text: str) -> list[str]:
    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = NIKUD_RE.sub("", cleaned)
    cleaned = cleaned.translate(QUOTE_MAP)
    cleaned = re.sub(r"([א-תA-Za-z])(\d)", r"\1 \2", cleaned)
    cleaned = re.sub(r"(\d)([א-תA-Za-z])", r"\1 \2", cleaned)
    tokens = []
    for token in TOKEN_RE.findall(cleaned):
        token = token.replace(",", ".")
        if token:
            tokens.append(token)
    return tokens


def word_diff(pdf_text: str, vision_text: str) -> dict:
    pdf_counts = Counter(normalize_tokens(pdf_text))
    vis_counts = Counter(normalize_tokens(vision_text))
    only_pdf = []
    only_vision = []
    count_gaps = []
    for token in sorted(set(pdf_counts) | set(vis_counts), key=lambda x: (len(x), x)):
        pdf_n = pdf_counts[token]
        vis_n = vis_counts[token]
        if pdf_n and not vis_n:
            only_pdf.append(token)
        elif vis_n and not pdf_n:
            only_vision.append(token)
        elif pdf_n != vis_n:
            count_gaps.append({"token": token, "pymupdf": pdf_n, "vision": vis_n})
    return {
        "only_pymupdf": only_pdf,
        "only_vision": only_vision,
        "count_gaps": count_gaps,
        "pymupdf_token_count": sum(pdf_counts.values()),
        "vision_token_count": sum(vis_counts.values()),
    }


def extract_numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text or "")


def usage_cost(usage, model: str) -> dict:
    prices = MODEL_PRICES[model]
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
        uncached * prices["input"]
        + cached * prices["cached"]
        + output_tokens * prices["output"]
    ) / 1_000_000
    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "usd": round(usd, 6),
    }


def ensure_page_assets(doc, page_number: int, dpi: int) -> dict:
    stem = page_stem(page_number)
    png_name = f"{stem}.png" if dpi == 200 else f"{stem}_{dpi}.png"
    png_path = PAGES_DIR / png_name
    page = doc[page_number - 1]
    if not png_path.exists() or dpi != 200:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(png_path)
        width, height = pix.width, pix.height
    else:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        width, height = pix.width, pix.height
        if not png_path.exists():
            pix.save(png_path)

    text_path = PYMUPDF_DIR / f"{stem}.pymupdf.txt"
    if text_path.exists():
        text_default = text_path.read_text(encoding="utf-8")
    else:
        text_default = page.get_text("text") or ""
        PYMUPDF_DIR.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text_default, encoding="utf-8")

    return {
        "page": page_number,
        "png_path": png_path,
        "width": width,
        "height": height,
        "text_default": text_default,
        "dpi": dpi,
    }


def call_vision(
    client: OpenAI,
    *,
    model: str,
    effort: str,
    detail: str,
    page_number: int,
    png_path: Path,
    pdf_text: str,
) -> tuple[dict, dict, str, str, float]:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    prompt = (
        f"{PROMPT}\nמספר העמוד לבדיקה: {page_number}\n"
        f"{PAGE_14_EXTRA if page_number == 14 else ''}\n"
        f"טקסט PyMuPDF של העמוד:\n{pdf_text}\n"
    )
    last_error = None
    raw = ""
    used_detail = detail
    usage_info = usage_cost(None, model)
    elapsed = 0.0

    for attempt in range(1, 3):
        started = time.perf_counter()
        try:
            response = client.responses.create(
                model=model,
                reasoning={"effort": effort},
                max_output_tokens=8000,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "kashrut_page_anchor",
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
                                "detail": used_detail,
                            },
                        ],
                    }
                ],
            )
            elapsed = time.perf_counter() - started
            raw = response.output_text or ""
            usage_info = usage_cost(response.usage, model)
            payload = parse_json_payload(raw)
            payload["full_text"] = build_full_text(payload)
            return payload, usage_info, raw, used_detail, elapsed
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - started
            last_error = exc
            message = str(exc).lower()
            print(
                f"  vision attempt {attempt} failed for page {page_number}: {exc}",
                flush=True,
            )
            if used_detail == "original" and "detail" in message:
                used_detail = "high"
                print("  falling back to detail=high", flush=True)
            time.sleep(2 * attempt)

    raise RuntimeError(
        f"Vision extraction failed for page {page_number}: {last_error}\nRAW:\n{raw}"
    )


def compare_page(extracted: dict, vision: dict) -> dict:
    pdf_text = extracted["text_default"]
    vis_text = transcribed_text(vision)
    pdf_numbers = extract_numbers(pdf_text)
    vis_numbers = extract_numbers(vis_text)
    pdf_set = set(n.replace(",", ".") for n in pdf_numbers)
    vis_set = set(n.replace(",", ".") for n in vis_numbers)
    diff = word_diff(pdf_text, vis_text)
    return {
        "page": extracted["page"],
        "png": str(extracted["png_path"].relative_to(ROOT)).replace("\\", "/"),
        "image_size": [extracted["width"], extracted["height"]],
        "dpi": extracted["dpi"],
        "pymupdf_chars": len(pdf_text),
        "pymupdf_letters": letter_count(pdf_text),
        "vision_chars": len(vis_text),
        "vision_letters": letter_count(vis_text),
        "shared_numbers": sorted(pdf_set & vis_set, key=lambda x: (len(x), x)),
        "only_pymupdf_numbers": sorted(pdf_set - vis_set, key=lambda x: (len(x), x)),
        "only_vision_numbers": sorted(vis_set - pdf_set, key=lambda x: (len(x), x)),
        "word_diff": diff,
        "vision_notes": vision.get("notes") or "",
        "vision_headings": vision.get("headings") or [],
        "vision_card_titles": [c.get("title") for c in (vision.get("cards") or [])],
        "vision_table_titles": [t.get("title") for t in (vision.get("tables") or [])],
        "vision_figure_count": len(vision.get("figures") or []),
        "full_text": vision.get("full_text") or "",
    }


def md_escape(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def write_run_report(run_path: Path, meta: dict, rows: list[dict]) -> Path:
    total_usd = round(sum(row["usage"]["usd"] for row in rows), 6)
    total_reason = sum(row["usage"]["reasoning_tokens"] for row in rows)
    total_time = round(sum(row["elapsed_sec"] for row in rows), 2)
    projected = round(total_usd * (140 / max(1, len(rows))), 4)
    lines = [
        f"# דוח עוגן טקסט: {meta['model']} / {meta['effort']} / {meta['dpi']} DPI",
        "",
        f"- detail: `{meta['detail']}`",
        f"- עמודים: {', '.join(str(r['page']) for r in rows)}",
        f"- עלות: **${total_usd:.4f}**",
        f"- reasoning tokens: {total_reason}",
        f"- זמן ריצה: {total_time} שניות",
        f"- השלכה ל-140 עמודים לפי ממוצע העמודים שרצו: ${projected:.4f}",
        "",
    ]
    for row in rows:
        diff = row["compare"]["word_diff"]
        lines.extend(
            [
                f"## עמוד {row['page']}",
                "",
                f"- צילום: `{row['compare']['png']}` ({row['compare']['image_size'][0]}x{row['compare']['image_size'][1]})",
                f"- אותיות PyMuPDF: {row['compare']['pymupdf_letters']}",
                f"- אותיות Vision מתומלל: {row['compare']['vision_letters']}",
                f"- עלות: ${row['usage']['usd']:.4f} (in {row['usage']['input_tokens']}, out {row['usage']['output_tokens']}, reasoning {row['usage']['reasoning_tokens']})",
                f"- זמן: {row['elapsed_sec']:.2f} שניות",
                f"- כותרות: {', '.join(row['compare']['vision_headings']) or '—'}",
                f"- כרטיסים: {', '.join(t for t in row['compare']['vision_card_titles'] if t) or '—'}",
                f"- טבלאות: {', '.join(t for t in row['compare']['vision_table_titles'] if t) or '—'}",
                f"- איורים: {row['compare']['vision_figure_count']}",
                f"- מספרים רק ב-PyMuPDF: {', '.join(row['compare']['only_pymupdf_numbers']) or '—'}",
                f"- מספרים רק ב-Vision: {', '.join(row['compare']['only_vision_numbers']) or '—'}",
                f"- מילים רק ב-PyMuPDF: {', '.join(diff['only_pymupdf'][:40]) or '—'}",
                f"- מילים רק ב-Vision: {', '.join(diff['only_vision'][:40]) or '—'}",
                "",
            ]
        )
        if diff["count_gaps"]:
            lines.append("פערי כמות:")
            lines.append("")
            for gap in diff["count_gaps"][:20]:
                lines.append(
                    f"- `{gap['token']}`: PyMuPDF {gap['pymupdf']}, Vision {gap['vision']}"
                )
            lines.append("")
    report_dir = ROOT / "documentation" / "reports" / "extraction" / "anchor" / run_path.name
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_config(args: argparse.Namespace) -> dict:
    load_dotenv(ROOT / ".env", override=True)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")

    pages = tuple(int(p) for p in args.pages.split(",")) if args.pages else SAMPLE_PAGES
    out_dir = run_dir(args.model, args.effort, args.dpi)
    pdf_path = find_pdf()
    doc = pymupdf.open(pdf_path)
    client = OpenAI()
    rows = []
    used_detail = args.detail

    print(
        f"run {args.model} effort={args.effort} dpi={args.dpi} detail={args.detail} pages={pages}",
        flush=True,
    )
    for page_number in pages:
        extracted = ensure_page_assets(doc, page_number, args.dpi)
        print(
            f"page {page_number}: png {extracted['width']}x{extracted['height']}",
            flush=True,
        )
        payload, usage, raw, used_detail, elapsed = call_vision(
            client,
            model=args.model,
            effort=args.effort,
            detail=args.detail,
            page_number=page_number,
            png_path=extracted["png_path"],
            pdf_text=extracted["text_default"],
        )
        stem = page_stem(page_number)
        (out_dir / f"{stem}.vision.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / f"{stem}.vision.raw.txt").write_text(raw, encoding="utf-8")
        comparison = compare_page(extracted, payload)
        (out_dir / f"{stem}.compare.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        row = {
            "page": page_number,
            "usage": usage,
            "elapsed_sec": round(elapsed, 2),
            "detail": used_detail,
            "compare": comparison,
        }
        rows.append(row)
        print(
            f"  usd={usage['usd']} reasoning={usage['reasoning_tokens']} "
            f"time={elapsed:.2f}s only_vision={comparison['word_diff']['only_vision'][:8]}",
            flush=True,
        )

    meta = {
        "model": args.model,
        "effort": args.effort,
        "dpi": args.dpi,
        "detail": used_detail,
        "pages": list(pages),
    }
    summary = {
        "meta": meta,
        "rows": [
            {
                "page": row["page"],
                "usage": row["usage"],
                "elapsed_sec": row["elapsed_sec"],
                "detail": row["detail"],
                "compare": row["compare"],
            }
            for row in rows
        ],
        "total_usd": round(sum(row["usage"]["usd"] for row in rows), 6),
        "total_reasoning_tokens": sum(row["usage"]["reasoning_tokens"] for row in rows),
        "total_elapsed_sec": round(sum(row["elapsed_sec"] for row in rows), 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path = write_run_report(out_dir, meta, rows)
    print(f"wrote {report_path}")
    print(f"total usd: {summary['total_usd']}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--effort", default="none")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--detail", default="original")
    parser.add_argument("--pages", default="")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if args.model not in MODEL_PRICES:
        print(f"unsupported model: {args.model}", file=sys.stderr)
        return 1
    run_config(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
