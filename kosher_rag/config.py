"""Load settings from environment / .env.

Defaults match the project decision: OpenAI chat + embeddings, swappable later
by changing env vars (or extending this module).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Repo root = parent of the kosher_rag package
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
# Chroma persistence lives under data/ (gitignored) so indexes stay local
CHROMA_DIR = DATA_DIR / "chroma"

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class Settings:
    """App settings. Keep provider/model here so we can swap later."""

    openai_api_key: str | None
    chat_model: str
    embedding_model: str
    pdf_dir: Path
    chroma_dir: Path

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())


def load_settings(*, require_openai: bool = False) -> Settings:
    """Load `.env` if present, then read env vars.

    If require_openai is True and the key is missing, raise a clear error
    (so embed/answer fail loudly instead of with a cryptic API exception).
    """
    load_dotenv(ROOT_DIR / ".env")

    key = os.getenv("OPENAI_API_KEY") or None
    settings = Settings(
        openai_api_key=key,
        chat_model=os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        pdf_dir=Path(os.getenv("PDF_DIR", str(PDF_DIR))),
        chroma_dir=Path(os.getenv("CHROMA_DIR", str(CHROMA_DIR))),
    )

    if require_openai and not settings.has_openai_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Copy .env.example to .env and set your key "
            "(needed for embed / answer steps)."
        )

    return settings
