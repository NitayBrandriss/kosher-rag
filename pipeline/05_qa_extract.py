"""QA the full terra extraction, with extra checks on table pages."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "extract_full" / "gpt-6_1-terra_none_200"
REPORT_PATH = ROOT / "documentation" / "reports" / "extraction" / "qa.md"
TABLE_PAGES = (43, 104, 131, 134, 135)
MANUAL_PAGES = (135,)


def find_pdf() -> Path:
    pdfs = sorted((ROOT / "Docs").glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("No PDF found")
    return pdfs[0]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    text = text or ""
    text = text.replace("״", '"').replace("“", '"').replace("”", '"')
    text = text.replace("׳", "'").replace("’", "'")
    return re.sub(r"\s+", " ", text)


def table_checks() -> list[str]:
    lines = ["## בדיקת טבלאות", ""]
    expected = {
        43: ["אגרול", "ופל בלגי", "פנקייק", "סופגניות", "שפצלה"],
        104: ["הגעלה", "עירוי", "ליבון קל"],
        134: [
            "בית החייל",
            "כפר נופש",
            "חיבוק חם",
            "רבנות צבאית",
            "רבנות מקומית",
            "עפ\"י מדיניות הכשרות בצה\"ל",
            "מהדרין",
        ],
        135: ["חו\"ל", "משלחת", "מטבח"],
    }
    for page in TABLE_PAGES:
        path = OUT_DIR / f"page_{page:03d}.vision.json"
        if not path.exists():
            lines.append(f"- עמוד {page}: חסר חילוץ")
            continue
        payload = load_json(path)
        text = normalize(payload.get("full_text") or "")
        missing = [item for item in expected.get(page, []) if normalize(item) not in text]
        tables = payload.get("tables") or []
        lines.append(
            f"- עמוד {page}: טבלאות Vision {len(tables)}; "
            f"חסרים במלל: {', '.join(missing) if missing else 'אין'}"
        )
        if page == 134:
            refresh = ""
            for table in tables:
                if "רענון" in (table.get("title") or "") or "חיבוק" in (table.get("markdown") or ""):
                    refresh = table.get("markdown") or ""
            lines.append("  - שיוך רענון מבצעי לפי Vision:")
            for needle in (
                "חיבוק חם",
                "כפר נופש",
                "רבנות צבאית",
                "רבנות מקומית",
                "עפ\"י מדיניות הכשרות בצה\"ל",
            ):
                lines.append(f"    - `{needle}` מופיע: {'כן' if needle in refresh or needle in text else 'לא'}")
        if page in MANUAL_PAGES:
            lines.append("  - עמוד זה דורש קריאה ידנית מול הצילום לפני אינדוקס.")
    lines.append("")
    return lines


def geometry_compare() -> list[str]:
    lines = ["## השוואה מול find_tables", ""]
    doc = pymupdf.open(find_pdf())
    for page_number in (43, 104, 134):
        page = doc[page_number - 1]
        kwargs = {"use_layout": False} if page_number == 134 else {}
        finder = page.find_tables(**kwargs)
        vision = load_json(OUT_DIR / f"page_{page_number:03d}.vision.json")
        lines.append(
            f"- עמוד {page_number}: PyMuPDF מצא {len(finder.tables)} טבלאות, "
            f"Vision החזיר {len(vision.get('tables') or [])}."
        )
        for index, table in enumerate(finder.tables, start=1):
            md = table.to_markdown()
            lines.append(
                f"  - טבלת גיאומטריה {index}: {table.row_count}×{table.col_count}, "
                f"{len(md)} תווים"
            )
    lines.append("")
    return lines


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    summary_path = OUT_DIR / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = load_json(summary_path)
    rows = summary.get("rows") or []
    missing = [
        page
        for page in range(1, 141)
        if not (OUT_DIR / f"page_{page:03d}.vision.json").exists()
    ]
    suspicious = []
    number_gaps = []
    for row in rows:
        only_vision = row.get("only_vision_words") or []
        if len(only_vision) >= 8:
            suspicious.append((row["page"], only_vision[:12]))
        if row.get("only_pymupdf_numbers") or row.get("only_vision_numbers"):
            number_gaps.append(row)

    lines = [
        "# QA לחילוץ המלא",
        "",
        f"- עמודים שהושלמו: {summary.get('meta', {}).get('completed')}/140",
        f"- עלות חדשה בריצה המלאה: ${summary.get('total_usd', 0):.4f}",
        f"- עמודים חסרים: {', '.join(str(p) for p in missing) if missing else 'אין'}",
        f"- כשלים: {len(summary.get('failed') or [])}",
        "",
        "## עמודים עם הרבה מילים שמופיעות רק ב-Vision",
        "",
    ]
    if suspicious:
        for page, words in suspicious:
            lines.append(f"- עמוד {page}: {', '.join(words)}")
    else:
        lines.append("- אין עמוד עם 8 מילים או יותר שמופיעות רק ב-Vision.")
    lines.extend(["", "## פערי מספרים", ""])
    if number_gaps:
        for row in number_gaps:
            lines.append(
                f"- עמוד {row['page']}: רק PyMuPDF {row.get('only_pymupdf_numbers') or '—'}; "
                f"רק Vision {row.get('only_vision_numbers') or '—'}"
            )
    else:
        lines.append("- אין פערי מספרי סט.")
    lines.append("")
    lines.extend(table_checks())
    if not missing:
        lines.extend(geometry_compare())
    lines.extend(
        [
            "## המשך",
            "",
            "- עמוד 135 נשאר לבדיקה ידנית מול הצילום.",
            "- אינדוקס יתחיל רק אחרי סגירת פערי הטבלאות והעמודים החשודים.",
            "",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT_PATH}")
    print(f"missing={missing}")
    print(f"suspicious={len(suspicious)} number_gaps={len(number_gaps)}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
