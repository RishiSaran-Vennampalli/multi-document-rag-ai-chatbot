"""
Hybrid RAG engine with multi-document retrieval and full-document extraction.
Keeps the existing FastAPI public function signatures compatible.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from document_retriever import retrieve_from_documents
from document_extractor import extract_questions, is_question_extraction_request

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=API_KEY)
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"



# Retry transient Gemini failures without changing the RAG/retrieval flow.
MAX_GEMINI_ATTEMPTS = 4
INITIAL_RETRY_SECONDS = 2.0
MAX_RETRY_SECONDS = 60.0


def _retry_delay_from_error(exc: Exception, attempt: int) -> float:
    message = str(exc)
    patterns = (
        r"retry in\\s+([0-9]+(?:\\.[0-9]+)?)s",
        r"retryDelay['\\\"]?\\s*:\\s*['\\\"]([0-9]+(?:\\.[0-9]+)?)s",
    )
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            return min(float(match.group(1)) + 1.0, MAX_RETRY_SECONDS)
    return min(INITIAL_RETRY_SECONDS * (2 ** (attempt - 1)), MAX_RETRY_SECONDS)


def _is_retryable_gemini_error(exc: Exception) -> bool:
    message = str(exc).upper()
    return any(marker in message for marker in (
        "429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE",
        "500", "INTERNAL", "502", "504", "DEADLINE_EXCEEDED",
    ))


def _generate_content_with_retry(*, model: str, contents: str):
    for attempt in range(1, MAX_GEMINI_ATTEMPTS + 1):
        try:
            return client.models.generate_content(model=model, contents=contents)
        except Exception as exc:
            if attempt >= MAX_GEMINI_ATTEMPTS or not _is_retryable_gemini_error(exc):
                raise
            delay = _retry_delay_from_error(exc, attempt)
            print(
                f"Gemini generation temporarily unavailable "
                f"(attempt {attempt}/{MAX_GEMINI_ATTEMPTS}). "
                f"Retrying in {delay:.1f}s."
            )
            time.sleep(delay)


def _open_stream_with_retry(*, model: str, contents: str):
    """Open a stream and prefetch its first chunk so opening-time 429/503
    errors can be retried before the caller sends response metadata."""
    for attempt in range(1, MAX_GEMINI_ATTEMPTS + 1):
        try:
            iterator = iter(client.models.generate_content_stream(
                model=model,
                contents=contents,
            ))
            first_chunk = next(iterator, None)
            return iterator, first_chunk
        except Exception as exc:
            if attempt >= MAX_GEMINI_ATTEMPTS or not _is_retryable_gemini_error(exc):
                raise
            delay = _retry_delay_from_error(exc, attempt)
            print(
                f"Gemini streaming temporarily unavailable "
                f"(attempt {attempt}/{MAX_GEMINI_ATTEMPTS}). "
                f"Retrying in {delay:.1f}s."
            )
            time.sleep(delay)


BASE_DIR = Path(__file__).resolve().parent
LEGACY_INDEX_PATH = BASE_DIR / "faiss_index.bin"
LEGACY_CHUNKS_PATH = BASE_DIR / "embedded_chunks.json"

index = None
chunks: list[dict[str, Any]] = []

if LEGACY_INDEX_PATH.is_file() and LEGACY_CHUNKS_PATH.is_file():
    try:
        index = faiss.read_index(str(LEGACY_INDEX_PATH))
        with LEGACY_CHUNKS_PATH.open("r", encoding="utf-8") as file:
            chunks = json.load(file)
    except Exception as exc:
        print("Legacy RAG index could not be loaded:", repr(exc))
        index = None
        chunks = []


def format_history(history):
    if not history:
        return ""
    formatted = []
    for message in history[-10:]:
        role = message.get("role", "")
        content = message.get("content", "")
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "assistant":
            role = "Assistant"
        elif role == "user":
            role = "User"
        else:
            continue
        formatted.append(f"{role}: {content[:3000]}")
    return "\n".join(formatted)


def detect_intent(question, history=None):
    conversation = format_history(history)
    prompt = f"""
Classify the latest message as GENERAL, DOCUMENT, or BOTH.
GENERAL means unrelated to uploaded documents.
DOCUMENT means it asks about uploaded document content.
BOTH means it needs document facts plus general explanation.
Use history to interpret follow-ups.

Conversation history:
{conversation}

Latest message:
{question}

Return exactly one word: GENERAL, DOCUMENT, or BOTH.
"""
    response = _generate_content_with_retry(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    intent = (response.text or "").strip().upper()
    if "BOTH" in intent:
        return "BOTH"
    if "DOCUMENT" in intent:
        return "DOCUMENT"
    return "GENERAL"


def _legacy_retrieve_context(question: str, top_k: int = 3):
    if index is None or index.ntotal == 0:
        return "", []
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    if not response.embeddings:
        return "", []
    query_embedding = np.asarray(
        [response.embeddings[0].values], dtype=np.float32
    )
    if query_embedding.shape[1] != index.d:
        raise RuntimeError("Legacy query embedding dimension does not match FAISS index.")
    distances, positions = index.search(query_embedding, min(top_k, index.ntotal))
    context_parts, sources = [], []
    for rank, position in enumerate(positions[0]):
        if position < 0 or position >= len(chunks):
            continue
        chunk = chunks[int(position)]
        page_number = chunk.get("page_number", chunk.get("page"))
        label = "Legacy uploaded document"
        if page_number is not None:
            label += f" | Page: {page_number}"
        context_parts.append(f"[{label}]\n{chunk['text']}")
        sources.append({
            "filename": "Legacy uploaded PDF",
            "file_type": "pdf",
            "page_number": page_number,
            "distance": float(distances[0][rank]),
        })
    return "\n\n".join(context_parts), sources


def retrieve_context(
    question: str,
    *,
    selection_mode: str = "all",
    document_ids=None,
    conversation_id: int | None = None,
):
    result = retrieve_from_documents(
        question,
        selection_mode=selection_mode,
        document_ids=document_ids,
        conversation_id=conversation_id,
    )
    if result["context"]:
        return result["context"], result["sources"]

    # Never leak the legacy PDF into explicitly selected-document mode.
    if selection_mode == "selected":
        return "", []

    return _legacy_retrieve_context(question)


def _build_prompt(question: str, intent: str, conversation: str, context: str) -> str:
    if intent == "GENERAL":
        return f"""
You are a friendly, intelligent AI assistant. Answer naturally and helpfully.
Use conversation history to understand follow-up questions.

Conversation history:
{conversation}

Latest user message:
{question}
"""
    if intent == "DOCUMENT":
        return f"""
You are a helpful document-grounded AI assistant.
Answer using only the provided document context. Do not invent document information.
If unavailable, say: "I couldn't find this information in the selected documents."
Cite source filename and PDF page when provided. Never invent page numbers.

Conversation history:
{conversation}

DOCUMENT CONTEXT:
{context}

Latest user question:
{question}
"""
    return f"""
You are a helpful hybrid AI assistant.
Use document context for document-specific facts and general knowledge to explain them.
Clearly distinguish document facts from general explanation. Never invent citations.
Cite filenames and PDF pages when provided.

Conversation history:
{conversation}

DOCUMENT CONTEXT:
{context if context else "No relevant document context was retrieved."}

Latest user question:
{question}
"""


def _run_question_extraction(question, selection_mode, document_ids):
    return extract_questions(
        client,
        question,
        selection_mode=selection_mode,
        document_ids=document_ids,
    )


def chat_with_assistant(
    question: str,
    history=None,
    mode="auto",
    *,
    selection_mode: str = "all",
    document_ids=None,
    conversation_id: int | None = None,
):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    question = question.strip()

    # Explicit exhaustive extraction bypasses semantic top-k retrieval and scans
    # all stored chunks for the requested processed-document scope.
    if is_question_extraction_request(question, history):
        result = _run_question_extraction(question, selection_mode, document_ids)
        result["question"] = question
        return result

    if mode == "auto":
        intent = detect_intent(question, history)
    elif mode in ["GENERAL", "DOCUMENT", "BOTH"]:
        intent = mode
    else:
        raise ValueError("Invalid chat mode.")

    conversation = format_history(history)
    context, sources = "", []
    if intent in ["DOCUMENT", "BOTH"]:
        context, sources = retrieve_context(
            question,
            selection_mode=selection_mode,
            document_ids=document_ids,
            conversation_id=conversation_id,
        )
        if not context and intent == "DOCUMENT":
            return {
                "question": question,
                "answer": "I couldn't find relevant information in the selected documents.",
                "sources": [],
                "mode": intent,
            }

    prompt = _build_prompt(question, intent, conversation, context)
    response = _generate_content_with_retry(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return {
        "question": question,
        "answer": response.text,
        "sources": sources,
        "mode": intent,
    }


def stream_chat_with_assistant(
    question: str,
    history=None,
    mode="auto",
    *,
    selection_mode: str = "all",
    document_ids=None,
    conversation_id: int | None = None,
) -> Iterator[dict[str, Any]]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    question = question.strip()

    if is_question_extraction_request(question, history):
        result = _run_question_extraction(question, selection_mode, document_ids)
        yield {
            "type": "metadata",
            "mode": result["mode"],
            "sources": result["sources"],
        }
        yield {"type": "text", "content": result["answer"]}
        return

    if mode == "auto":
        intent = detect_intent(question, history)
    elif mode in ["GENERAL", "DOCUMENT", "BOTH"]:
        intent = mode
    else:
        raise ValueError("Invalid chat mode.")

    conversation = format_history(history)
    context, sources = "", []
    if intent in ["DOCUMENT", "BOTH"]:
        context, sources = retrieve_context(
            question,
            selection_mode=selection_mode,
            document_ids=document_ids,
            conversation_id=conversation_id,
        )
        if not context and intent == "DOCUMENT":
            yield {"type": "metadata", "mode": intent, "sources": []}
            yield {
                "type": "text",
                "content": "I couldn't find relevant information in the selected documents.",
            }
            return

    prompt = _build_prompt(question, intent, conversation, context)
    stream_iterator, first_chunk = _open_stream_with_retry(
        model=GENERATION_MODEL,
        contents=prompt,
    )
    yield {"type": "metadata", "mode": intent, "sources": sources}
    if first_chunk is not None and first_chunk.text:
        yield {"type": "text", "content": first_chunk.text}
    for response_chunk in stream_iterator:
        if response_chunk.text:
            yield {"type": "text", "content": response_chunk.text}


def ask_question(question: str):
    return chat_with_assistant(question=question, history=[], mode="DOCUMENT")


def set_document(new_index, new_chunks):
    global index, chunks
    index = new_index
    chunks = new_chunks
    print("Legacy document loaded successfully!")
    print("Total indexed chunks:", index.ntotal if index is not None else 0)
