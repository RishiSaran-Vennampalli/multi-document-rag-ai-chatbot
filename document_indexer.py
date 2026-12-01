"""
Per-document FAISS indexing for the multi-document RAG chatbot.

This module:
1. Processes a PDF, DOCX, or TXT file with document_processor.py.
2. Generates Gemini document embeddings in paced batches with quota-aware retries.
3. Saves one FAISS index per document.
4. Persists chunk text and metadata through chat_storage.py.

The caller (main.py) should create the document record first, then call
build_document_index(document_id, file_path).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from chat_storage import (
    get_document,
    get_document_chunks,
    save_document_chunks,
    update_document_status,
)
from document_processor import process_document


load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"

# Smaller batches and a pause between requests help stay below free-tier
# per-minute limits. You can override these values when calling the function.
DEFAULT_BATCH_SIZE = 10
MAX_EMBEDDING_ATTEMPTS = 5
SECONDS_BETWEEN_BATCHES = 2
INITIAL_RETRY_DELAY_SECONDS = 30
MAX_RETRY_DELAY_SECONDS = 120

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIRECTORY = BASE_DIR / "document_indexes"


def _get_client() -> genai.Client:
    """Create a Gemini client from the project's environment configuration."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY was not found in the .env file.")
    return genai.Client(api_key=api_key)


def _retry_delay_from_error(error: Exception, attempt: int) -> float:
    """
    Return Gemini's suggested retry delay when it is present.
    Otherwise use exponential backoff: 30, 60, 120, ... seconds.
    """
    message = str(error)

    # Gemini commonly returns: "Please retry in 29.2s."
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", message, re.IGNORECASE)
    if match:
        suggested = float(match.group(1))
        return min(max(suggested + 2.0, 1.0), MAX_RETRY_DELAY_SECONDS)

    return min(
        INITIAL_RETRY_DELAY_SECONDS * (2 ** attempt),
        MAX_RETRY_DELAY_SECONDS,
    )


def _embed_batch(
    client: genai.Client,
    texts: list[str],
) -> list[list[float]]:
    """Embed one batch, retrying quota and transient failures with backoff."""
    last_error: Exception | None = None

    for attempt in range(MAX_EMBEDDING_ATTEMPTS):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                ),
            )

            embeddings = [
                embedding.values for embedding in (response.embeddings or [])
            ]

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Gemini embedding count did not match the submitted batch."
                )

            if not embeddings or any(not vector for vector in embeddings):
                raise RuntimeError("Gemini returned an empty embedding vector.")

            return embeddings

        except Exception as exc:
            last_error = exc
            if attempt < MAX_EMBEDDING_ATTEMPTS - 1:
                delay = _retry_delay_from_error(exc, attempt)
                print(
                    f"Gemini embedding attempt {attempt + 1} failed. "
                    f"Retrying in {delay:.1f} seconds. Error: {exc}"
                )
                time.sleep(delay)

    raise RuntimeError(
        f"Gemini embedding generation failed after "
        f"{MAX_EMBEDDING_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def build_document_index(
    document_id: int,
    file_path: str | os.PathLike[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """
    Process a registered document and build its dedicated FAISS index.

    Completed batches are retained in memory during this indexing run.
    If a later batch hits a quota error, only that batch is retried.

    Returns a summary containing document_id, filename, file_type,
    page_count, chunk_count, embedding_model, and index_path.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    document = get_document(document_id)
    if document is None:
        raise ValueError(f"Document {document_id} does not exist.")

    source_path = Path(file_path).resolve()
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"Document file not found: {source_path}")

    update_document_status(document_id, "processing", error_message=None)

    try:
        processed = process_document(source_path)
        chunks = processed["chunks"]

        if not chunks:
            raise ValueError("Document processing produced no chunks.")

        client = _get_client()
        vectors: list[list[float]] = []
        total_batches = (len(chunks) + batch_size - 1) // batch_size

        for batch_number, start in enumerate(
            range(0, len(chunks), batch_size),
            start=1,
        ):
            batch = chunks[start:start + batch_size]
            batch_texts = [chunk["text"] for chunk in batch]

            # A failed batch is retried internally; already completed batches
            # remain in vectors and are not submitted to Gemini again.
            batch_vectors = _embed_batch(client, batch_texts)
            vectors.extend(batch_vectors)

            print(
                f"Document {document_id}: embedded "
                f"{len(vectors)}/{len(chunks)} chunks "
                f"(batch {batch_number}/{total_batches})"
            )

            # Pace requests. Do not sleep after the final batch.
            if batch_number < total_batches:
                time.sleep(SECONDS_BETWEEN_BATCHES)

        embeddings = np.asarray(vectors, dtype=np.float32)

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise RuntimeError("Generated embeddings have an invalid shape.")

        if not np.isfinite(embeddings).all():
            raise RuntimeError("Generated embeddings contain invalid values.")

        INDEX_DIRECTORY.mkdir(parents=True, exist_ok=True)
        index_path = (
            INDEX_DIRECTORY / f"document_{document_id}.faiss"
        ).resolve()
        temporary_index_path = index_path.with_suffix(".faiss.tmp")

        document_index = faiss.IndexFlatL2(embeddings.shape[1])
        document_index.add(embeddings)
        faiss.write_index(document_index, str(temporary_index_path))
        os.replace(temporary_index_path, index_path)

        # Persist chunk text and page metadata in SQLite. Embedding vectors
        # are stored in the matching FAISS file.
        save_document_chunks(document_id, chunks)

        update_document_status(
            document_id,
            "processed",
            page_count=processed["page_count"],
            chunk_count=len(chunks),
            index_path=str(index_path),
            embedding_model=EMBEDDING_MODEL,
            error_message=None,
        )

        return {
            "document_id": document_id,
            "filename": processed["filename"],
            "file_type": processed["file_type"],
            "page_count": processed["page_count"],
            "chunk_count": len(chunks),
            "embedding_model": EMBEDDING_MODEL,
            "index_path": str(index_path),
        }

    except Exception as exc:
        update_document_status(
            document_id,
            "failed",
            error_message=str(exc)[:1000],
        )
        raise


def load_document_index(
    document_id: int,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    """
    Load one document's FAISS index and its matching SQLite chunks.

    The FAISS row position corresponds to the order of chunks returned by
    get_document_chunks(), which is sorted by chunk_index.
    """
    document = get_document(document_id)
    if document is None:
        raise ValueError(f"Document {document_id} does not exist.")

    if document["status"] != "processed":
        raise ValueError(
            f"Document {document_id} is not processed "
            f"(current status: {document['status']})."
        )

    index_path = document.get("index_path")
    if not index_path or not Path(index_path).is_file():
        raise FileNotFoundError(
            f"FAISS index file is missing for document {document_id}."
        )

    index = faiss.read_index(index_path)
    chunks = get_document_chunks(document_id)

    if index.ntotal != len(chunks):
        raise RuntimeError(
            f"Index/chunk mismatch for document {document_id}: "
            f"{index.ntotal} vectors and {len(chunks)} chunks."
        )

    return index, chunks
