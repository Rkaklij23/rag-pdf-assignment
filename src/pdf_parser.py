"""PDF parsing with page-level metadata for citations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz


@dataclass(frozen=True)
class DocumentChunk:
    document_name: str
    page_number: int
    text: str
    chunk_index: int


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def parse_pdf(
    pdf_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    document_name = pdf_path.name
    chunks: list[DocumentChunk] = []

    with fitz.open(pdf_path) as doc:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            page_text = page.get_text("text").strip()
            if not page_text:
                continue

            page_number = page_index + 1
            for chunk_index, chunk_text in enumerate(
                _split_text(page_text, chunk_size, chunk_overlap)
            ):
                chunks.append(
                    DocumentChunk(
                        document_name=document_name,
                        page_number=page_number,
                        text=chunk_text,
                        chunk_index=chunk_index,
                    )
                )

    return chunks


def parse_all_pdfs(
    pdf_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    all_chunks: list[DocumentChunk] = []
    for pdf_path in pdf_files:
        all_chunks.extend(parse_pdf(pdf_path, chunk_size, chunk_overlap))

    if not all_chunks:
        raise ValueError("PDF files were found but no text could be extracted.")

    return all_chunks
