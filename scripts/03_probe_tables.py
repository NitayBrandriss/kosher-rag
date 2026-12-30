"""Probe PyMuPDF table geometry on the sample table pages."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = next((ROOT / "Docs").glob("*.pdf"))
OUT_DIR = ROOT / "data" / "extract_tables"
PAGES = (43, 134)

STRATEGIES = (
    {"name": "default", "kwargs": {}},
    {"name": "refine", "kwargs": {"refine": True}},
    {"name": "lines_strict", "kwargs": {"strategy": "lines_strict"}},
    {"name": "lines_strict_refine", "kwargs": {"strategy": "lines_strict", "refine": True}},
    {"name": "text", "kwargs": {"strategy": "text"}},
    {"name": "no_layout", "kwargs": {"use_layout": False}},
    {"name": "no_layout_refine", "kwargs": {"use_layout": False, "refine": True}},
)


def cell_payload(cell) -> dict | None:
    if cell is None:
        return None
    return {
        "bbox": [round(float(v), 2) for v in cell],
        "width": round(float(cell[2] - cell[0]), 2),
        "height": round(float(cell[3] - cell[1]), 2),
    }


def placement_payload(table) -> list[list[dict]] | None:
    placements = getattr(table, "placements", None)
    if not placements:
        return None
    rows = []
    for row in placements:
        rows.append(
            [
                {
                    "text": getattr(cell, "text", None),
                    "colspan": getattr(cell, "colspan", None),
                    "rowspan": getattr(cell, "rowspan", None),
                    "tag": getattr(cell, "tag", None),
                    "bbox": None
                    if getattr(cell, "bbox", None) is None
                    else [round(float(v), 2) for v in cell.bbox],
                }
                for cell in row
            ]
        )
    return rows


def table_payload(table) -> dict:
    extract = table.extract()
    html = None
    html_error = None
    try:
        html = table.to_html()
    except Exception as exc:  # pragma: no cover
        html_error = f"{type(exc).__name__}: {exc}"

    markdown = None
    markdown_error = None
    try:
        markdown = table.to_markdown()
    except Exception as exc:  # pragma: no cover
        markdown_error = f"{type(exc).__name__}: {exc}"

    none_cells = 0
    cell_rows = []
    for row in table.rows:
        payload_row = []
        for cell in row.cells:
            if cell is None:
                none_cells += 1
            payload_row.append(cell_payload(cell))
        cell_rows.append(payload_row)

    return {
        "bbox": [round(float(v), 2) for v in table.bbox],
        "row_count": table.row_count,
        "col_count": table.col_count,
        "none_cells": none_cells,
        "header_names": list(table.header.names) if table.header else [],
        "header_external": bool(table.header.external) if table.header else None,
        "extract": extract,
        "html": html,
        "html_error": html_error,
        "markdown": markdown,
        "markdown_error": markdown_error,
        "cells": cell_rows,
        "placements": placement_payload(table),
    }


def probe_page(page, strategy: dict) -> dict:
    result = {
        "strategy": strategy["name"],
        "kwargs": strategy["kwargs"],
        "error": None,
        "table_count": 0,
        "tables": [],
    }
    try:
        finder = page.find_tables(**strategy["kwargs"])
        tables = list(finder.tables)
        result["table_count"] = len(tables)
        result["tables"] = [table_payload(table) for table in tables]
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF_PATH)
    summary = {
        "pdf": PDF_PATH.name,
        "pymupdf": pymupdf.VersionBind,
        "pages": {},
    }

    for page_number in PAGES:
        page = doc[page_number - 1]
        page_dir = OUT_DIR / f"page_{page_number:03d}"
        page_dir.mkdir(parents=True, exist_ok=True)
        page_summary = {
            "drawings": len(page.get_drawings()),
            "strategies": [],
        }
        for strategy in STRATEGIES:
            probed = probe_page(page, strategy)
            page_summary["strategies"].append(
                {
                    "strategy": probed["strategy"],
                    "error": probed["error"],
                    "table_count": probed["table_count"],
                    "tables": [
                        {
                            "row_count": table["row_count"],
                            "col_count": table["col_count"],
                            "none_cells": table["none_cells"],
                            "header_names": table["header_names"],
                            "html_error": table["html_error"],
                        }
                        for table in probed["tables"]
                    ],
                }
            )
            (page_dir / f"{strategy['name']}.json").write_text(
                json.dumps(probed, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            html_parts = []
            for index, table in enumerate(probed["tables"], start=1):
                html_parts.append(f"<!-- table {index} -->")
                html_parts.append(table["html"] or f"HTML error: {table['html_error']}")
            (page_dir / f"{strategy['name']}.html").write_text(
                "\n\n".join(html_parts),
                encoding="utf-8",
            )
        summary["pages"][str(page_number)] = page_summary

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
