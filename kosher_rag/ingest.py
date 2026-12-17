"""PDF text ingest (v1: text only — images inside PDFs are ignored).

Working step: walk `data/pdfs/`, extract text per page with pypdf.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from kosher_rag.config import PDF_DIR


@dataclass(frozen=True)
class DocumentPage:
    """One page of extracted text from a PDF."""

    source: str  # file name or relative path
    page_number: int  # 1-based for humans
    text: str


@dataclass(frozen=True)
class IngestedDocument:
    """All pages from one PDF."""

    source: str
    pages: list[DocumentPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


def list_pdfs(pdf_dir: Path | None = None) -> list[Path]:
    """Return sorted PDF paths under pdf_dir (default: data/pdfs/)."""
    directory = pdf_dir or PDF_DIR
    if not directory.exists():
        return []
    return sorted(p for p in directory.glob("*.pdf") if p.is_file())


def extract_text_from_pdf(path: Path) -> IngestedDocument:
    """Extract text from every page. Image-only pages will be empty strings.

    Note for later (stretch): OCR / vision would be needed for scanned PDFs
    or figures that carry meaning.
    """
    reader = PdfReader(str(path))
    pages: list[DocumentPage] = []
    for i, page in enumerate(reader.pages):
        # pypdf extracts embedded text only — no OCR, no image captions
        raw = page.extract_text() or ""
        pages.append(
            DocumentPage(
                source=path.name,
                page_number=i + 1,
                text=raw.strip(),
            )
        )
    return IngestedDocument(source=path.name, pages=pages)


def load_pdfs(pdf_dir: Path | None = None) -> list[IngestedDocument]:
    """Load all PDFs from the folder. Safe to call without an OpenAI key."""
    directory = pdf_dir or PDF_DIR
    paths = list_pdfs(directory)
    if not paths:
        print(f"No PDFs found in {directory.resolve()}")
        print("Drop .pdf files there, then re-run.")
        return []

    docs: list[IngestedDocument] = []
    for path in paths:
        doc = extract_text_from_pdf(path)
        nonempty = sum(1 for p in doc.pages if p.text.strip())
        print(
            f"  loaded {path.name}: {len(doc.pages)} page(s), "
            f"{nonempty} with text"
        )
        docs.append(doc)
    return docs
