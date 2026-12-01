"""Full-document question extraction for the multi-document RAG chatbot.

Reads every stored chunk in order from SQLite; it does not regenerate embeddings.
Uses overlapping chunk windows so questions split across chunk boundaries can
be reconstructed. Results are merged by question number and retain PDF pages.
"""
from __future__ import annotations

import json
import re
from typing import Any

from google import genai
from google.genai import types

from chat_storage import get_document_chunks, get_documents

GENERATION_MODEL = "gemini-3.5-flash-lite"
CHUNKS_PER_BATCH = 18
CHUNK_OVERLAP = 2


def is_question_extraction_request(question: str, history=None) -> bool:
    """Detect explicit requests to list/extract/count question-bank questions."""
    text = (question or "").lower()
    history_text = " ".join(
        str(item.get("content", "")) for item in (history or [])[-4:]
        if isinstance(item, dict)
    ).lower()
    combined = f"{history_text}\n{text}"

    explicit_action = any(term in combined for term in (
        "extract", "retrieve", "list", "show", "give", "need", "all questions",
        "questions from", "question bank", "only questions", "total how many",
        "how many questions", "question numbers", "from q1", "from 1-",
        "from 1 to", "q1 to", "1-50", "1 to 50",
    ))
    asks_about_questions = any(term in combined for term in (
        "question", "questions", "q1", "q 1", "q50", "q 50"
    ))
    return explicit_action and asks_about_questions


def _resolve_document_records(selection_mode: str, document_ids=None) -> list[dict[str, Any]]:
    documents = get_documents()
    ready = [d for d in documents if d.get("status") == "processed"]

    if selection_mode == "all":
        return ready
    if selection_mode != "selected":
        raise ValueError("selection_mode must be 'selected' or 'all'.")

    if document_ids is None:
        raise ValueError("Select at least one document for question extraction.")

    requested = {int(value) for value in document_ids}
    selected = [d for d in ready if int(d["id"]) in requested]
    found = {int(d["id"]) for d in selected}
    missing = requested - found
    if missing:
        raise ValueError(
            "These selected documents are missing or not processed: "
            + ", ".join(str(value) for value in sorted(missing))
        )
    return selected


def _parse_json_array(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return []
    if isinstance(data, dict):
        data = data.get("questions", [])
    return data if isinstance(data, list) else []


def _make_windows(chunks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not chunks:
        return []
    windows = []
    step = max(1, CHUNKS_PER_BATCH - CHUNK_OVERLAP)
    for start in range(0, len(chunks), step):
        window = chunks[start:start + CHUNKS_PER_BATCH]
        if window:
            windows.append(window)
        if start + CHUNKS_PER_BATCH >= len(chunks):
            break
    return windows


def _extract_from_window(
    client: genai.Client,
    filename: str,
    window: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    parts = []
    for chunk in window:
        page = chunk.get("page_number")
        page_label = f"PDF page {page}" if page is not None else "page unavailable"
        parts.append(
            f"[Chunk {chunk.get('chunk_index')} | {page_label}]\n{chunk.get('text', '')}"
        )

    prompt = f"""
You are extracting an exam question bank from a source document.
Extract every complete or partially visible numbered question in the supplied text.
Do not answer the questions. Do not invent, paraphrase, or create missing questions.
Preserve the original wording as closely as possible. Join wrapped lines belonging
to the same question. Include sub-parts (a), (b), etc. when they belong to a question.
If a question continues into another chunk, return the best available combined text.
Ignore headings, explanations, and examples unless they are themselves numbered questions.

Return ONLY valid JSON in this exact shape:
[
  {{"number": 1, "text": "Question wording", "page": 1}}
]
Use an integer for number. Use null for page if unavailable. If no numbered questions
are present, return [].

Source filename: {filename}

DOCUMENT TEXT:
{chr(10).join(parts)}
"""
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    return _parse_json_array(response.text or "")


def extract_questions(
    client: genai.Client,
    question: str,
    *,
    selection_mode: str = "all",
    document_ids=None,
) -> dict[str, Any]:
    """Extract and merge numbered questions from all chunks of selected documents."""
    documents = _resolve_document_records(selection_mode, document_ids)
    if not documents:
        return {
            "answer": "There are no processed documents in the requested document scope.",
            "sources": [],
            "mode": "DOCUMENT_EXTRACTION",
        }

    range_match = re.search(
        r"(?:q(?:uestion)?\s*)?(\d+)\s*(?:-|to|through)\s*(?:q(?:uestion)?\s*)?(\d+)",
        question or "", re.IGNORECASE
    )
    requested_start, requested_end = (1, None)
    if range_match:
        requested_start, requested_end = map(int, range_match.groups())

    merged: dict[tuple[int, int], dict[str, Any]] = {}
    searched_pages: dict[int, set[int]] = {}

    for document in documents:
        document_id = int(document["id"])
        chunks = get_document_chunks(document_id)
        if not chunks:
            continue

        searched_pages[document_id] = {
            int(c["page_number"]) for c in chunks if c.get("page_number") is not None
        }

        for window in _make_windows(chunks):
            extracted = _extract_from_window(client, document["filename"], window)
            for item in extracted:
                try:
                    number = int(item.get("number"))
                except (TypeError, ValueError):
                    continue
                text = re.sub(r"\s+", " ", str(item.get("text", ""))).strip()
                if not text:
                    continue
                page = item.get("page")
                try:
                    page = int(page) if page is not None else None
                except (TypeError, ValueError):
                    page = None

                key = (document_id, number)
                candidate = {
                    "number": number,
                    "text": text,
                    "page": page,
                    "filename": document["filename"],
                    "file_type": document.get("file_type", "unknown"),
                    "document_id": document_id,
                }
                existing = merged.get(key)
                # Overlapping windows may return the same question. Keep the
                # more complete wording, and prefer a page number when known.
                if existing is None or len(text) > len(existing["text"]):
                    merged[key] = candidate
                elif existing.get("page") is None and page is not None:
                    existing["page"] = page

    results = []
    for item in merged.values():
        if item["number"] < requested_start:
            continue
        if requested_end is not None and item["number"] > requested_end:
            continue
        results.append(item)

    results.sort(key=lambda item: (item["document_id"], item["number"]))

    if not results:
        answer = (
            "I scanned the stored chunks in the requested processed documents, "
            "but couldn't identify numbered questions matching that request. "
            "Try specifying a question range such as Q1–Q50."
        )
        return {"answer": answer, "sources": [], "mode": "DOCUMENT_EXTRACTION"}

    lines = []
    current_document = None
    for item in results:
        if item["document_id"] != current_document:
            current_document = item["document_id"]
            lines.append(f"\n### {item['filename']}")
        citation = f" (Page {item['page']})" if item["page"] is not None else ""
        lines.append(f"**Q{item['number']}.** {item['text']}{citation}")

    expected_count = (
        requested_end - requested_start + 1
        if requested_end is not None else None
    )
    if expected_count is not None:
        present = {
            item["number"] for item in results
            if item["document_id"] == results[0]["document_id"]
        }
        missing = [n for n in range(requested_start, requested_end + 1) if n not in present]
        if missing:
            lines.append(
                "\n**Question numbers not found in the extracted text:** "
                + ", ".join(f"Q{number}" for number in missing)
                + ". These are reported as missing rather than invented."
            )

    sources = []
    seen = set()
    for item in results:
        key = (item["document_id"], item["page"])
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "document_id": item["document_id"],
            "filename": item["filename"],
            "file_type": item.get("file_type", "unknown"),
            "page_number": item["page"],
            "chunk_index": None,
        })

    return {
        "answer": "\n\n".join(lines).strip(),
        "sources": sources,
        "mode": "DOCUMENT_EXTRACTION",
    }
