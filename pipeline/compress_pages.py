"""Write compressed web images from the source page PNGs."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "pages"
OUT_DIR = ROOT / "frontend" / "public" / "pages"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for png_path in sorted(SRC_DIR.glob("page_*.png")):
        if png_path.name.endswith("_300.png"):
            continue
        image = Image.open(png_path).convert("RGB")
        out_path = OUT_DIR / f"{png_path.stem}.webp"
        image.save(out_path, "WEBP", quality=72, method=6)
        written += 1
    print(f"wrote {written} web images to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
