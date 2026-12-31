"""Extract all 140 guide pages with terra and a PyMuPDF spelling anchor."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf

from importlib.machinery import SourceFileLoader


ROOT = Path(__file__).resolve().parents[1]
ANCHOR = SourceFileLoader(
    "extract_anchor",
    str(ROOT / "scripts" / "02_extract_anchor.py"),
).load_module()

PDF_DIR = ROOT / "Docs"
PAGES_DIR = ROOT / "data" / "pages"
PYMUPDF_DIR = ROOT / "data" / "extract_full" / "pymupdf"
OUT_DIR = ROOT / "data" / "extract_full" / "gpt-6_1-terra_none_200"
SAMPLE_DIR = ROOT / "data" / "extract_anchor" / "gpt-6_1-terra_none_200"
PROGRESS_PATH = OUT_DIR / "progress.json"

MODEL = "gpt-6.1-terra"
EFFORT = "none"
DPI = 200
DETAIL = "original"
COST_CAP_USD = 2.0
DEFAULT_WORKERS = 3
PAGE_COUNT_FALLBACK = 140


def page_stem(page_number: int) -> str:
    return f"page_{page_number:03d}"


def find_pdf() -> Path:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {PDF_DIR}")
    return pdfs[0]


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    return {
        "model": MODEL,
        "effort": EFFORT,
        "dpi": DPI,
        "detail": DETAIL,
        "cost_cap_usd": COST_CAP_USD,
        "pages": {},
        "total_usd": 0.0,
        "failed": [],
    }


def save_progress(progress: dict) -> None:
    tmp = PROGRESS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_PATH)


def spent_usd(progress: dict) -> float:
    return round(
        sum(float(row.get("usd") or 0) for row in progress.get("pages", {}).values()),
        6,
    )


def page_done(page_number: int) -> bool:
    return (OUT_DIR / f"{page_stem(page_number)}.vision.json").exists()


def reuse_sample_page(page_number: int) -> bool:
    stem = page_stem(page_number)
    src = SAMPLE_DIR / f"{stem}.vision.json"
    if not src.exists():
        return False
    for suffix in (".vision.json", ".vision.raw.txt", ".compare.json"):
        sample_file = SAMPLE_DIR / f"{stem}{suffix}"
        if sample_file.exists():
            shutil.copy2(sample_file, OUT_DIR / f"{stem}{suffix}")
    return True


def ensure_assets(doc, page_number: int) -> dict:
    stem = page_stem(page_number)
    png_path = PAGES_DIR / f"{stem}.png"
    text_path = PYMUPDF_DIR / f"{stem}.pymupdf.txt"
    page = doc[page_number - 1]
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    PYMUPDF_DIR.mkdir(parents=True, exist_ok=True)

    if png_path.exists():
        pix = page.get_pixmap(dpi=DPI, alpha=False)
        width, height = pix.width, pix.height
    else:
        pix = page.get_pixmap(dpi=DPI, alpha=False)
        pix.save(png_path)
        width, height = pix.width, pix.height

    if text_path.exists():
        text_default = text_path.read_text(encoding="utf-8")
    else:
        text_default = page.get_text("text") or ""
        text_path.write_text(text_default, encoding="utf-8")

    return {
        "page": page_number,
        "png_path": png_path,
        "width": width,
        "height": height,
        "text_default": text_default,
        "dpi": DPI,
    }


def extract_one(client: OpenAI, assets: dict) -> dict:
    payload, usage, raw, used_detail, elapsed = ANCHOR.call_vision(
        client,
        model=MODEL,
        effort=EFFORT,
        detail=DETAIL,
        page_number=assets["page"],
        png_path=assets["png_path"],
        pdf_text=assets["text_default"],
    )
    comparison = ANCHOR.compare_page(assets, payload)
    stem = page_stem(assets["page"])
    (OUT_DIR / f"{stem}.vision.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / f"{stem}.vision.raw.txt").write_text(raw, encoding="utf-8")
    (OUT_DIR / f"{stem}.compare.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "page": assets["page"],
        "status": "ok",
        "reused_sample": False,
        "usage": usage,
        "elapsed_sec": round(elapsed, 2),
        "detail": used_detail,
        "only_vision": comparison["word_diff"]["only_vision"][:12],
        "only_pymupdf_numbers": comparison["only_pymupdf_numbers"],
        "only_vision_numbers": comparison["only_vision_numbers"],
        "usd": usage["usd"],
    }


def write_summary(progress: dict, page_count: int) -> Path:
    rows = []
    for page_number in range(1, page_count + 1):
        stem = page_stem(page_number)
        compare_path = OUT_DIR / f"{stem}.compare.json"
        page_meta = progress.get("pages", {}).get(str(page_number), {})
        if not compare_path.exists():
            continue
        compare = json.loads(compare_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "page": page_number,
                "reused_sample": bool(page_meta.get("reused_sample")),
                "usd": page_meta.get("usd", 0),
                "elapsed_sec": page_meta.get("elapsed_sec"),
                "pymupdf_letters": compare.get("pymupdf_letters"),
                "vision_letters": compare.get("vision_letters"),
                "only_pymupdf_numbers": compare.get("only_pymupdf_numbers") or [],
                "only_vision_numbers": compare.get("only_vision_numbers") or [],
                "only_vision_words": (compare.get("word_diff") or {}).get("only_vision") or [],
                "only_pymupdf_words": (compare.get("word_diff") or {}).get("only_pymupdf") or [],
                "table_titles": compare.get("vision_table_titles") or [],
                "headings": compare.get("vision_headings") or [],
            }
        )

    summary = {
        "meta": {
            "model": MODEL,
            "effort": EFFORT,
            "dpi": DPI,
            "detail": DETAIL,
            "page_count": page_count,
            "completed": len(rows),
            "cost_cap_usd": COST_CAP_USD,
        },
        "total_usd": spent_usd(progress),
        "failed": progress.get("failed") or [],
        "rows": rows,
    }
    path = OUT_DIR / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pages", default="")
    parser.add_argument("--cost-cap", type=float, default=COST_CAP_USD)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    load_dotenv(ROOT / ".env", override=True)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = find_pdf()
    doc = pymupdf.open(pdf_path)
    page_count = doc.page_count or PAGE_COUNT_FALLBACK
    if args.pages:
        pages = [int(p) for p in args.pages.split(",") if p.strip()]
    else:
        pages = list(range(1, page_count + 1))
        if args.limit:
            pages = pages[: args.limit]

    progress = load_progress()
    progress["cost_cap_usd"] = args.cost_cap
    lock = threading.Lock()
    client = OpenAI()

    print(
        f"full extract model={MODEL} dpi={DPI} pages={len(pages)} "
        f"workers={args.workers} cap=${args.cost_cap:.2f}",
        flush=True,
    )

    pending = []
    for page_number in pages:
        assets = ensure_assets(doc, page_number)
        if page_done(page_number):
            print(f"page {page_number}: already extracted", flush=True)
            continue
        if reuse_sample_page(page_number):
            sample_usage = {"usd": 0.0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
            sample_summary = SAMPLE_DIR / "summary.json"
            if sample_summary.exists():
                sample = json.loads(sample_summary.read_text(encoding="utf-8"))
                for row in sample.get("rows") or []:
                    if row.get("page") == page_number:
                        sample_usage = row.get("usage") or sample_usage
                        break
            progress["pages"][str(page_number)] = {
                "status": "ok",
                "reused_sample": True,
                "usd": 0.0,
                "sample_usd": sample_usage.get("usd", 0),
                "elapsed_sec": 0,
            }
            save_progress(progress)
            print(f"page {page_number}: reused sample terra output", flush=True)
            continue
        pending.append(assets)

    print(f"pending API pages: {len(pending)}", flush=True)

    def worker(assets: dict) -> dict:
        with lock:
            current = spent_usd(progress)
            if current >= args.cost_cap:
                raise RuntimeError(
                    f"cost cap reached before page {assets['page']}: ${current:.4f}"
                )
        return extract_one(client, assets)

    failed = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(worker, assets): assets["page"] for assets in pending}
        for future in as_completed(futures):
            page_number = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001
                failed.append({"page": page_number, "error": str(exc)})
                with lock:
                    progress.setdefault("failed", []).append(
                        {"page": page_number, "error": str(exc)}
                    )
                    save_progress(progress)
                print(f"page {page_number}: FAILED {exc}", flush=True)
                continue
            with lock:
                progress["pages"][str(page_number)] = row
                progress["total_usd"] = spent_usd(progress)
                save_progress(progress)
            print(
                f"page {page_number}: usd={row['usd']} total=${progress['total_usd']:.4f} "
                f"time={row['elapsed_sec']}s",
                flush=True,
            )
            if progress["total_usd"] >= args.cost_cap:
                print("cost cap reached, stopping new work", flush=True)
                break

    progress["failed"] = failed
    progress["total_usd"] = spent_usd(progress)
    save_progress(progress)
    summary_path = write_summary(progress, page_count)
    completed = sum(1 for page_number in range(1, page_count + 1) if page_done(page_number))
    print(f"completed {completed}/{page_count}")
    print(f"new usd this run: {progress['total_usd']}")
    print(f"wrote {summary_path}")
    return 1 if failed or completed < len(pages) else 0


if __name__ == "__main__":
    raise SystemExit(main())
