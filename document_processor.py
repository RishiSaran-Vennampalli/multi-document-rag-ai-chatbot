"""
Document processing utilities for the multi-document RAG chatbot.

Supported formats:
- PDF: extracts text page by page and preserves 1-based page numbers.
- DOCX: extracts paragraphs and tables. Page numbers are None because DOCX
  pagination depends on the rendering environment.
- TXT: extracts plain text with common encoding fallbacks.

Main entry point:
    result = process_document("uploads/example.pdf")

Each chunk contains text, page_number, chunk_index, and metadata.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


class DocumentProcessingError(Exception):
    """Raised when a document cannot be extracted or chunked."""


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf(file_path: str) -> list[dict[str, Any]]:
    sections = []
    try:
        with pymupdf.open(file_path) as pdf:
            if pdf.is_encrypted:
                raise DocumentProcessingError(
                    "This PDF is password-protected. Upload an unlocked PDF."
                )
            for page_index, page in enumerate(pdf):
                page_text = _normalize_text(page.get_text("text"))
                if page_text:
                    sections.append(
                        {"text": page_text, "page_number": page_index + 1}
                    )
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(f"Could not read PDF: {exc}") from exc

    if not sections:
        raise DocumentProcessingError(
            "No extractable text was found in this PDF. It may be scanned; "
            "OCR support is not included yet."
        )
    return sections


def _extract_docx(file_path: str) -> list[dict[str, Any]]:
    try:
        document = Document(file_path)
        parts = []

        # Traverse the document body to retain paragraph/table order.
        for block in document.element.body:
            tag = block.tag.rsplit("}", 1)[-1]

            if tag == "p":
                paragraph_text = "".join(
                    node.text or ""
                    for node in block.iter()
                    if node.tag.rsplit("}", 1)[-1] == "t"
                )
                if paragraph_text.strip():
                    parts.append(paragraph_text)

            elif tag == "tbl":
                for row in block.iter():
                    if row.tag.rsplit("}", 1)[-1] != "tr":
                        continue
                    cells = []
                    for cell in row.iter():
                        if cell.tag.rsplit("}", 1)[-1] == "tc":
                            cell_text = "".join(
                                node.text or ""
                                for node in cell.iter()
                                if node.tag.rsplit("}", 1)[-1] == "t"
                            ).strip()
                            if cell_text:
                                cells.append(cell_text)
                    if cells:
                        parts.append(" | ".join(cells))

        full_text = _normalize_text("\n".join(parts))
    except Exception as exc:
        raise DocumentProcessingError(f"Could not read DOCX: {exc}") from exc

    if not full_text:
        raise DocumentProcessingError("No extractable text was found in this DOCX.")

    return [{"text": full_text, "page_number": None}]


def _extract_txt(file_path: str) -> list[dict[str, Any]]:
    encodings = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    full_text = None
    last_decode_error = None

    try:
        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as file:
                    full_text = file.read()
                break
            except UnicodeDecodeError as exc:
                last_decode_error = exc
    except OSError as exc:
        raise DocumentProcessingError(f"Could not read TXT file: {exc}") from exc

    if full_text is None:
        raise DocumentProcessingError(
            f"Could not decode TXT file: {last_decode_error}"
        ) from last_decode_error

    full_text = _normalize_text(full_text)
    if not full_text:
        raise DocumentProcessingError("The TXT file is empty.")
    return [{"text": full_text, "page_number": None}]


def extract_document(file_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Extract text sections and basic metadata from a supported document."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise DocumentProcessingError(f"File does not exist: {path}")
    if path.stat().st_size == 0:
        raise DocumentProcessingError("The uploaded file is empty.")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentProcessingError(
            f"Unsupported file type '{extension}'. Supported types: {allowed}"
        )

    if extension == ".pdf":
        sections = _extract_pdf(str(path))
        page_count = len(sections)
        file_type = "pdf"
    elif extension == ".docx":
        sections = _extract_docx(str(path))
        page_count = None
        file_type = "docx"
    else:
        sections = _extract_txt(str(path))
        page_count = None
        file_type = "txt"

    return {
        "filename": path.name,
        "file_type": file_type,
        "page_count": page_count,
        "sections": sections,
    }


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural text boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text = _normalize_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        hard_end = min(start + chunk_size, text_length)
        end = hard_end

        if hard_end < text_length:
            minimum_end = start + chunk_size // 2
            candidates = [
                text.rfind("\n\n", minimum_end, hard_end),
                text.rfind(". ", minimum_end, hard_end),
                text.rfind("! ", minimum_end, hard_end),
                text.rfind("? ", minimum_end, hard_end),
                text.rfind(" ", minimum_end, hard_end),
            ]
            boundary = max(candidates)
            if boundary > start:
                separator = text[boundary:boundary + 2]
                end = boundary + (2 if separator in ("\n\n", ". ", "! ", "? ") else 1)

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(start + 1, end - chunk_overlap)

    return chunks


def process_document(
    file_path: str | os.PathLike[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """
    Extract and chunk a PDF, DOCX, or TXT document.

    Returns filename, file_type, page_count, chunk_count, and a list of chunks.
    """
    extracted = extract_document(file_path)
    output_chunks = []

    for section in extracted["sections"]:
        pieces = chunk_text(
            section["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in pieces:
            chunk_index = len(output_chunks)
            page_number = section["page_number"]
            output_chunks.append(
                {
                    "text": piece,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "metadata": {
                        "filename": extracted["filename"],
                        "file_type": extracted["file_type"],
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                    },
                }
            )

    if not output_chunks:
        raise DocumentProcessingError("Document processing produced no text chunks.")

    return {
        "filename": extracted["filename"],
        "file_type": extracted["file_type"],
        "page_count": extracted["page_count"],
        "chunk_count": len(output_chunks),
        "chunks": output_chunks,
    }
