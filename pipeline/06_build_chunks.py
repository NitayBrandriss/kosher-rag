"""Build retrieval chunks from the full terra extraction."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTRACT_DIR = ROOT / "data" / "extract_full" / "gpt-6_1-terra_none_200"
PAGES_DIR = ROOT / "data" / "pages"
OUT_DIR = ROOT / "data" / "chunks"
OUT_PATH = OUT_DIR / "chunks.jsonl"
SUMMARY_PATH = OUT_DIR / "summary.json"
REPORT_PATH = ROOT / "documentation" / "reports" / "chunks.md"

BLANK_PAGES = {2, 136, 138}
COVER_PAGES = {1, 3, 140}
FRONT_MATTER_PAGES = {4, 6, 7, 8, 9, 137, 139}
TOC_PAGES = {5}
INDEX_PAGES = {132, 133}
PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
SEPARATOR_RE = re.compile(r"^\|?\s*:?-{3,}")
RUNNING_HEADERS = {"מדריך השגחת כשרות בצה״ל", 'מדריך השגחת כשרות בצה"ל'}
GENERIC_TITLES = {
    "הוראות אפיון",
    "הנחיות לשבת",
    "הנחיות ליו״ט",
    "הנחיות לשבת ויו״ט",
    "הוראות בדיקה/ברירה",
    "הוראות תפעול",
    "כללי",
    "מה שחשוב לדעת",
}


def load_page(page_number: int) -> dict:
    path = EXTRACT_DIR / f"page_{page_number:03d}.vision.json"
    return json.loads(path.read_text(encoding="utf-8"))


def png_rel(page_number: int) -> str:
    return str((PAGES_DIR / f"page_{page_number:03d}.png").relative_to(ROOT)).replace("\\", "/")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def raw_text(text: str) -> str:
    cleaned = BR_RE.sub("\n", text or "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def useful_headings(headings: list[str]) -> list[str]:
    return [h for h in headings if h not in RUNNING_HEADERS]


def main_heading(headings: list[str]) -> str:
    cleaned = useful_headings(headings)
    for heading in cleaned:
        if heading not in GENERIC_TITLES:
            return heading
    return cleaned[0] if cleaned else ""


def display_card_title(title: str, headings: list[str]) -> str:
    heading = main_heading(headings)
    if not title:
        return heading
    if title in GENERIC_TITLES or PAGE_NUMBER_RE.match(title) or title.startswith("הוראות ") or title.startswith("הנחיות "):
        if heading and heading not in title:
            return f"{heading} — {title}"
    return title


def page_kind(page: int) -> str:
    if page in COVER_PAGES:
        return "cover"
    if page in FRONT_MATTER_PAGES:
        return "front_matter"
    if page in TOC_PAGES:
        return "toc"
    if page in INDEX_PAGES:
        return "index"
    return "content"


def split_markdown_row(line: str) -> list[str]:
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    return [raw_text(cell) for cell in raw.split("|")]


def parse_markdown_table(markdown: str) -> tuple[list[str], list[list[str]]]:
    lines = [line.strip() for line in (markdown or "").splitlines() if line.strip()]
    rows = [split_markdown_row(line) for line in lines if not SEPARATOR_RE.match(line)]
    if not rows:
        return [], []
    return rows[0], rows[1:]


def figure_lookup(figures: list[dict]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for fig in figures:
        caption = squash(fig.get("caption") or "")
        description = squash(fig.get("description") or "")
        if caption and description:
            lookup[caption] = description
    return lookup


def extra_from_figures(text: str, figures: list[dict], lookup: dict[str, str]) -> str:
    extras: list[str] = []
    haystack = squash(text)
    for caption, description in lookup.items():
        if caption and caption in haystack:
            extras.append(description)
    if not extras:
        extras.extend(
            squash(fig.get("description") or "")
            for fig in figures
            if squash(fig.get("description") or "") and not squash(fig.get("caption") or "")
        )
    return " ".join(part for part in extras if part)


class ChunkBuilder:
    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self.page_counts: dict[int, int] = {}

    def add(
        self,
        *,
        page: int,
        kind: str,
        title: str,
        text: str,
        search_extra: str = "",
        headings: list[str] | None = None,
    ) -> None:
        body = raw_text(text)
        heading = squash(title)
        if not body and not heading:
            return
        if not body:
            body = heading
        self.page_counts[page] = self.page_counts.get(page, 0) + 1
        seq = self.page_counts[page]
        first_line = body.splitlines()[0] if body else ""
        answer = body if not heading or first_line == heading else f"{heading}\n{body}"
        heading_blob = " ".join(useful_headings([squash(h) for h in (headings or []) if squash(h)]))
        search = " ".join(
            part
            for part in (heading_blob, heading, squash(body), squash(search_extra))
            if part
        )
        self.chunks.append(
            {
                "id": f"p{page:03d}_{kind}_{seq:02d}",
                "page": page,
                "kind": kind,
                "page_kind": page_kind(page),
                "halachic": page_kind(page) == "content",
                "title": heading,
                "text": answer,
                "search_text": search,
                "png": png_rel(page),
            }
        )


def chunk_page(payload: dict, builder: ChunkBuilder) -> None:
    page = int(payload["page"])
    headings = [squash(h) for h in (payload.get("headings") or []) if squash(h)]
    page_heading = " / ".join(useful_headings(headings)) or " / ".join(headings)
    figures = payload.get("figures") or []
    lookup = figure_lookup(figures)
    cards = payload.get("cards") or []
    tables = payload.get("tables") or []
    kind_prefix = page_kind(page)

    if page in COVER_PAGES:
        builder.add(
            page=page,
            kind="cover",
            title=page_heading or "כריכה",
            text=payload.get("full_text") or page_heading,
            headings=headings,
        )
        return

    for card in cards:
        title = squash(card.get("title") or "")
        text = card.get("text") or ""
        if PAGE_NUMBER_RE.match(raw_text(text)) and title and kind_prefix in {"toc", "index"}:
            builder.add(
                page=page,
                kind=kind_prefix,
                title=title,
                text=f"עמוד {raw_text(text)}",
                headings=headings,
            )
            continue
        if PAGE_NUMBER_RE.match(raw_text(text)) and not title:
            continue
        display_title = display_card_title(title, headings)
        if not title:
            snippet = squash(text)[:48]
            if snippet:
                display_title = f"{display_title} — {snippet}" if display_title else snippet
        extra = extra_from_figures(f"{title}\n{text}", figures, lookup)
        if title and title in lookup:
            extra = " ".join(part for part in (lookup[title], extra) if part)
        builder.add(
            page=page,
            kind="card" if kind_prefix == "content" else kind_prefix,
            title=display_title,
            text=text,
            search_extra=extra,
            headings=headings,
        )

    for table in tables:
        table_title = squash(table.get("title") or "") or page_heading or "טבלה"
        headers, rows = parse_markdown_table(table.get("markdown") or "")
        usable_rows = [row for row in rows if any(cell.strip() for cell in row)]
        if not usable_rows:
            continue
        header_line = " | ".join(h for h in headers if h)
        for row in usable_rows:
            pairs = []
            for index, cell in enumerate(row):
                header = headers[index] if index < len(headers) else f"עמודה {index + 1}"
                if not cell:
                    continue
                pairs.append(f"{header}: {cell}" if header else cell)
            row_text = "\n".join(pairs) if pairs else " | ".join(row)
            row_label = row[0] if row and row[0] else table_title
            if len(row_label) > 48:
                row_label = table_title
            if kind_prefix == "index":
                page_ref = row[1] if len(row) > 1 else ""
                builder.add(
                    page=page,
                    kind="index",
                    title=row_label,
                    text=f"עמוד {page_ref}" if page_ref else row_text,
                    headings=headings,
                )
                continue
            builder.add(
                page=page,
                kind="table_row",
                title=f"{table_title} — {row_label}" if row_label != table_title else table_title,
                text=f"{header_line}\n{row_text}".strip(),
                headings=headings,
            )
            if len(headers) >= 5:
                for index, cell in enumerate(row):
                    header = headers[index] if index < len(headers) else ""
                    if not cell or index == 0 or not header:
                        continue
                    builder.add(
                        page=page,
                        kind="table_cell",
                        title=f"{table_title} — {header}",
                        text=f"{row[0]}\n{header}: {cell}",
                        headings=headings,
                    )

    captioned = [fig for fig in figures if squash(fig.get("caption") or "")]
    if captioned and not cards and not tables:
        for fig in captioned:
            builder.add(
                page=page,
                kind="figure",
                title=squash(fig.get("caption") or page_heading),
                text=fig.get("caption") or "",
                search_extra=fig.get("description") or "",
                headings=headings,
            )

    if builder.page_counts.get(page, 0) == 0:
        builder.add(
            page=page,
            kind="page" if kind_prefix == "content" else kind_prefix,
            title=page_heading,
            text=payload.get("full_text") or "",
            headings=headings,
        )


def write_report(chunks: list[dict], skipped: list[int]) -> dict:
    by_kind: dict[str, int] = {}
    by_page_kind: dict[str, int] = {}
    pages = set()
    for chunk in chunks:
        by_kind[chunk["kind"]] = by_kind.get(chunk["kind"], 0) + 1
        by_page_kind[chunk["page_kind"]] = by_page_kind.get(chunk["page_kind"], 0) + 1
        pages.add(chunk["page"])
    summary = {
        "chunk_count": len(chunks),
        "pages_with_chunks": len(pages),
        "skipped_pages": skipped,
        "by_kind": by_kind,
        "by_page_kind": by_page_kind,
        "path": str(OUT_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# דוח צ'אנקים",
        "",
        f"- סה״כ צ'אנקים: {summary['chunk_count']}",
        f"- עמודים עם צ'אנקים: {summary['pages_with_chunks']}",
        f"- עמודים שדולגו: {', '.join(str(p) for p in skipped)}",
        "",
        "## לפי סוג",
        "",
    ]
    for kind, count in sorted(by_kind.items()):
        lines.append(f"- `{kind}`: {count}")
    lines.extend(["", "## לפי סוג עמוד", ""])
    for kind, count in sorted(by_page_kind.items()):
        lines.append(f"- `{kind}`: {count}")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builder = ChunkBuilder()
    skipped: list[int] = []
    for page_number in range(1, 141):
        if page_number in BLANK_PAGES:
            skipped.append(page_number)
            continue
        chunk_page(load_page(page_number), builder)

    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for chunk in builder.chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    summary = write_report(builder.chunks, skipped)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
