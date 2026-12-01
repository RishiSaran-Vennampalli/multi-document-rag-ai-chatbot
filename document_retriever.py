"""
Multi-document semantic retrieval for the RAG chatbot.

Supports:
- selection_mode="selected": explicit document_ids or conversation-linked docs.
- selection_mode="all": every processed document in the local database.

Retrieval is balanced across selected documents: when multiple documents are
available, the final context reserves at least one result per searchable
document (when top_k permits), then fills remaining slots by relevance.
"""
from __future__ import annotations

import os
from typing import Any, Iterable

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from chat_storage import get_conversation_documents, get_documents
from document_indexer import load_document_index

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_TOP_K = 5


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY was not found in the .env file.")
    return genai.Client(api_key=api_key)


def _embed_query(client: genai.Client, question: str) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("Gemini returned an empty query embedding.")
    return np.asarray([response.embeddings[0].values], dtype=np.float32)


def _resolve_documents(
    selection_mode: str,
    document_ids: Iterable[int] | None,
    conversation_id: int | None,
) -> list[dict[str, Any]]:
    if selection_mode not in {"selected", "all"}:
        raise ValueError("selection_mode must be 'selected' or 'all'.")

    if selection_mode == "all":
        documents = get_documents()
    elif document_ids is not None:
        requested_ids = {int(value) for value in document_ids}
        documents = [
            document for document in get_documents()
            if int(document["id"]) in requested_ids
        ]
        found_ids = {int(document["id"]) for document in documents}
        missing_ids = requested_ids - found_ids
        if missing_ids:
            raise ValueError(
                "Document(s) not found: "
                + ", ".join(str(value) for value in sorted(missing_ids))
            )
    elif conversation_id is not None:
        documents = get_conversation_documents(conversation_id)
    else:
        raise ValueError(
            "For selected mode, provide document_ids or conversation_id."
        )

    return [d for d in documents if d.get("status") == "processed"]


def _balanced_selection(
    candidates_by_document: list[list[dict[str, Any]]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Reserve one result per document, then fill by global relevance."""
    nonempty = [items for items in candidates_by_document if items]
    if not nonempty:
        return []

    # If top_k is smaller than the number of searchable documents, retain
    # the globally best top_k; otherwise guarantee one result per document.
    if len(nonempty) > top_k:
        all_candidates = [item for items in nonempty for item in items]
        all_candidates.sort(key=lambda item: item["distance"])
        return all_candidates[:top_k]

    selected = [items[0] for items in nonempty]
    selected_ids = {
        (item["document_id"], item["chunk_index"]) for item in selected
    }

    remaining = [
        item
        for items in nonempty
        for item in items
        if (item["document_id"], item["chunk_index"]) not in selected_ids
    ]
    remaining.sort(key=lambda item: item["distance"])

    selected.extend(remaining[: max(0, top_k - len(selected))])
    selected.sort(key=lambda item: item["distance"])
    return selected


def retrieve_from_documents(
    question: str,
    *,
    selection_mode: str = "selected",
    document_ids: Iterable[int] | None = None,
    conversation_id: int | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    documents = _resolve_documents(selection_mode, document_ids, conversation_id)
    if not documents:
        return {"context": "", "sources": [], "searched_documents": []}

    client = _get_client()
    query_vector = _embed_query(client, question.strip())
    candidates_by_document: list[list[dict[str, Any]]] = []
    searched_documents: list[dict[str, Any]] = []

    for document in documents:
        document_id = int(document["id"])
        try:
            index, chunks = load_document_index(document_id)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            searched_documents.append({
                "document_id": document_id,
                "filename": document["filename"],
                "status": "skipped",
                "reason": str(exc),
            })
            continue

        if index.ntotal == 0 or not chunks:
            searched_documents.append({
                "document_id": document_id,
                "filename": document["filename"],
                "status": "empty",
            })
            continue

        if index.d != query_vector.shape[1]:
            searched_documents.append({
                "document_id": document_id,
                "filename": document["filename"],
                "status": "skipped",
                "reason": "Embedding dimension does not match this index.",
            })
            continue

        distances, positions = index.search(query_vector, min(top_k, index.ntotal))
        searched_documents.append({
            "document_id": document_id,
            "filename": document["filename"],
            "status": "searched",
        })

        document_candidates: list[dict[str, Any]] = []
        for distance, position in zip(distances[0], positions[0]):
            if position < 0 or position >= len(chunks):
                continue
            chunk = chunks[int(position)]
            page_number = chunk.get("page_number", chunk.get("page"))
            document_candidates.append({
                "text": chunk["text"],
                "document_id": document_id,
                "filename": document["filename"],
                "file_type": document["file_type"],
                "page_number": page_number,
                "chunk_index": chunk.get("chunk_index", int(position)),
                "distance": float(distance),
            })

        document_candidates.sort(key=lambda item: item["distance"])
        if document_candidates:
            candidates_by_document.append(document_candidates)

    selected = _balanced_selection(candidates_by_document, top_k)
    context_parts = []
    sources = []

    for item in selected:
        label = f"Document: {item['filename']}"
        if item["page_number"] is not None:
            label += f" | Page: {item['page_number']}"
        context_parts.append(f"[{label}]\n{item['text']}")
        sources.append({
            "document_id": item["document_id"],
            "filename": item["filename"],
            "file_type": item["file_type"],
            "page_number": item["page_number"],
            "chunk_index": item["chunk_index"],
            "distance": item["distance"],
        })

    return {
        "context": "\n\n".join(context_parts),
        "sources": sources,
        "searched_documents": searched_documents,
    }
