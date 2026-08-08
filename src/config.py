"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    openrouter_model: str
    qdrant_mode: str
    qdrant_host: str
    qdrant_port: int
    qdrant_path: Path
    qdrant_collection: str
    pdf_dir: Path
    embedding_model: str
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 10
    context_sources: int = 3


def get_settings() -> Settings:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    pdf_dir = Path(os.getenv("PDF_DIR", "data/pdfs"))
    if not pdf_dir.is_absolute():
        pdf_dir = PROJECT_ROOT / pdf_dir

    qdrant_path = Path(os.getenv("QDRANT_PATH", "qdrant_data"))
    if not qdrant_path.is_absolute():
        qdrant_path = PROJECT_ROOT / qdrant_path

    return Settings(
        openrouter_api_key=api_key,
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-20b:free"),
        qdrant_mode=os.getenv("QDRANT_MODE", "local").lower(),
        qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
        qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
        qdrant_path=qdrant_path,
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "pdf_documents"),
        pdf_dir=pdf_dir,
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )
