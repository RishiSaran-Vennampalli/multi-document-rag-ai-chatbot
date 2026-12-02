"""
FastAPI backend for the Hybrid Multi-Document RAG Assistant.

Supports:
- General, document-grounded, and hybrid chat
- Streaming chat
- PDF, DOCX, and TXT uploads
- Per-document processing and FAISS indexes
- Document library listing and deletion
- Attaching/detaching documents to conversations
- Selected-document or all-document retrieval
- Persistent conversation history

Run from the project root:
    uvicorn main:app --reload
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from chat_storage import (
    attach_document_to_conversation,
    create_conversation,
    create_document,
    delete_conversation,
    delete_document,
    detach_document_from_conversation,
    get_conversation_documents,
    get_conversations,
    get_document,
    get_documents,
    get_messages,
    initialize_database,
    rename_conversation,
    save_message,
    update_document_status,
)
from document_indexer import build_document_index
from storage_config import UPLOAD_DIRECTORY, INDEX_DIRECTORY
from rag_engine import (
    chat_with_assistant,
    stream_chat_with_assistant,
)


load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("Gemini API key not found! Add GEMINI_API_KEY to your .env file.")

BASE_DIR = Path(__file__).resolve().parent

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

app = FastAPI(
    title="Hybrid Multi-Document RAG Assistant",
    description=(
        "AI assistant with general chat, multi-document RAG, "
        "source citations, streaming, and persistent conversation history."
    ),
    version="4.0.0",
)

FRONTEND_URL = os.getenv("FRONTEND_URL", "").rstrip("/")

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if FRONTEND_URL:
    ALLOWED_ORIGINS.append(FRONTEND_URL)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

initialize_database()


# ---------------------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[dict[str, Any]] = Field(default_factory=list)
    conversation_id: int | None = None

    # "all" searches every processed document.
    # "selected" searches explicit document_ids or documents linked
    # to conversation_id when document_ids is omitted.
    selection_mode: str = Field(default="all", pattern="^(all|selected)$")
    document_ids: list[int] | None = None


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class AttachDocumentRequest(BaseModel):
    document_id: int = Field(gt=0)


# ---------------------------------------------------------------------
# CONVERSATION HELPERS
# ---------------------------------------------------------------------

def make_conversation_title(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", question).strip()
    normalized = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()

    if not normalized:
        return "New Chat"

    greeting_phrases = {
        "hi", "hello", "hey", "hiya",
        "hi how are you", "hello how are you", "hey how are you",
        "how are you", "good morning", "good afternoon", "good evening",
    }
    thanks_phrases = {
        "thanks", "thank you", "thank you so much", "thanks a lot",
    }
    goodbye_phrases = {
        "bye", "goodbye", "see you", "see you later",
    }

    if normalized in greeting_phrases:
        return "Greeting"
    if normalized in thanks_phrases:
        return "Thank You"
    if normalized in goodbye_phrases:
        return "Goodbye"

    words = cleaned.split()
    title = " ".join(words[:5]).rstrip(".,!?;:")
    if len(words) > 5:
        title += "…"

    if title:
        title = title[0].upper() + title[1:]

    return title[:100] or "New Chat"


def get_or_create_chat_id(question: str, conversation_id: int | None) -> int:
    title = make_conversation_title(question)

    if conversation_id is None:
        return create_conversation(title=title)

    existing = next(
        (item for item in get_conversations() if item["id"] == conversation_id),
        None,
    )
    if existing is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    if existing["title"].strip().lower() == "new chat":
        rename_conversation(conversation_id, title)

    return conversation_id


# ---------------------------------------------------------------------
# FILE HELPERS
# ---------------------------------------------------------------------

def _safe_filename(filename: str) -> str:
    """Return a safe basename without directory traversal components."""
    basename = Path(filename.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", basename).strip(" .")
    return cleaned or "uploaded_document"


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _remove_document_files(document: dict[str, Any]) -> None:
    """Delete only files located inside this project's managed directories."""
    storage_path = document.get("storage_path")
    index_path = document.get("index_path")

    if storage_path:
        candidate = Path(storage_path)
        if _is_within(candidate, UPLOAD_DIRECTORY) and candidate.is_file():
            candidate.unlink(missing_ok=True)

    if index_path:
        candidate = Path(index_path)
        if _is_within(candidate, INDEX_DIRECTORY) and candidate.is_file():
            candidate.unlink(missing_ok=True)


# ---------------------------------------------------------------------
# BASIC AND HEALTH ENDPOINTS
# ---------------------------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Hybrid Multi-Document RAG Assistant API is running!",
        "version": app.version,
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


# ---------------------------------------------------------------------
# DOCUMENT MANAGEMENT
# ---------------------------------------------------------------------

@app.post("/upload")  # Backward-compatible route used by the existing frontend
@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    original_filename = _safe_filename(file.filename)
    extension = Path(original_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF, DOCX, or TXT file.",
        )

    try:
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)

        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File is too large. Maximum upload size is 20 MB.",
            )

        checksum = hashlib.sha256(file_bytes).hexdigest()
        UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

        # Create the DB record first to obtain a stable document ID.
        document_id = create_document(
            filename=original_filename,
            file_type=extension.lstrip("."),
            file_size=len(file_bytes),
            mime_type=file.content_type,
            storage_path=None,
            checksum=checksum,
        )

        stored_filename = f"document_{document_id}{extension}"
        stored_path = (UPLOAD_DIRECTORY / stored_filename).resolve()

        try:
            stored_path.write_bytes(file_bytes)

            # Save the actual managed path in the document record.
            from chat_storage import get_connection
            with get_connection() as connection:
                connection.execute(
                    """
                    UPDATE documents
                    SET storage_path = ?
                    WHERE id = ?
                    """,
                    (str(stored_path), document_id),
                )

            result = build_document_index(document_id, stored_path)

            return {
                "message": "Document uploaded and indexed successfully.",
                **result,
                "status": "processed",
            }

        except Exception as processing_error:
            update_document_status(
                document_id,
                "failed",
                error_message=str(processing_error)[:1000],
            )
            raise HTTPException(
                status_code=500,
                detail=(
                    "The file was uploaded, but document processing failed. "
                    f"Document ID: {document_id}. Error: {processing_error}"
                ),
            ) from processing_error

    except HTTPException:
        raise
    except Exception as error:
        print("Document upload error:", repr(error))
        raise HTTPException(
            status_code=500,
            detail="Document upload failed. Please try again.",
        ) from error
    finally:
        await file.close()


@app.get("/documents")
def list_documents():
    return {"documents": get_documents()}


@app.get("/documents/{document_id}")
def document_details(document_id: int):
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": document}


@app.delete("/documents/{document_id}")
def remove_document(document_id: int):
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Remove managed files first. If a filesystem error occurs, retain the
    # database record so the remaining file paths can still be inspected.
    try:
        _remove_document_files(document)
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not remove document files: {error}",
        ) from error

    deleted = delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {
        "message": "Document and its stored chunks were deleted.",
        "document_id": document_id,
    }


# ---------------------------------------------------------------------
# CONVERSATION-DOCUMENT MANAGEMENT
# ---------------------------------------------------------------------

@app.get("/conversations/{conversation_id}/documents")
def list_conversation_documents(conversation_id: int):
    exists = any(
        item["id"] == conversation_id
        for item in get_conversations()
    )
    if not exists:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    return {
        "conversation_id": conversation_id,
        "documents": get_conversation_documents(conversation_id),
    }


@app.post("/conversations/{conversation_id}/documents")
def attach_conversation_document(
    conversation_id: int,
    request: AttachDocumentRequest,
):
    try:
        attach_document_to_conversation(
            conversation_id,
            request.document_id,
        )
        return {
            "message": "Document attached to conversation.",
            "conversation_id": conversation_id,
            "document_id": request.document_id,
        }
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.delete("/conversations/{conversation_id}/documents/{document_id}")
def detach_conversation_document(conversation_id: int, document_id: int):
    removed = detach_document_from_conversation(conversation_id, document_id)
    if not removed:
        raise HTTPException(
            status_code=404,
            detail="Document attachment not found.",
        )
    return {
        "message": "Document detached from conversation.",
        "conversation_id": conversation_id,
        "document_id": document_id,
    }


# ---------------------------------------------------------------------
# CHAT ENDPOINTS
# ---------------------------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        conversation_id = get_or_create_chat_id(
            request.question,
            request.conversation_id,
        )
        save_message(conversation_id, "user", request.question)

        result = chat_with_assistant(
            question=request.question,
            history=request.history,
            mode="auto",
            selection_mode=request.selection_mode,
            document_ids=request.document_ids,
            conversation_id=conversation_id,
        )

        save_message(conversation_id, "assistant", result["answer"])
        result["conversation_id"] = conversation_id
        return result

    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        print("Chat error:", repr(error))
        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer. Please try again.",
        ) from error


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    conversation_id = get_or_create_chat_id(
        request.question,
        request.conversation_id,
    )

    def generate():
        full_answer = ""
        try:
            save_message(conversation_id, "user", request.question)

            for item in stream_chat_with_assistant(
                question=request.question,
                history=request.history,
                mode="auto",
                selection_mode=request.selection_mode,
                document_ids=request.document_ids,
                conversation_id=conversation_id,
            ):
                if item["type"] == "metadata":
                    item["conversation_id"] = conversation_id
                elif item["type"] == "text":
                    full_answer += item["content"]

                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

            if full_answer:
                save_message(conversation_id, "assistant", full_answer)

            yield "data: [DONE]\n\n"

        except Exception as error:
            print("Streaming error:", repr(error))
            error_data = {
                "type": "error",
                "content": "Unable to generate a response. Please try again.",
            }
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------
# CONVERSATION HISTORY ENDPOINTS
# ---------------------------------------------------------------------

@app.post("/conversations")
def new_conversation():
    conversation_id = create_conversation()
    return {"id": conversation_id, "title": "New Chat"}


@app.get("/conversations")
def list_conversations():
    return {"conversations": get_conversations()}


@app.get("/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: int):
    exists = any(
        conversation["id"] == conversation_id
        for conversation in get_conversations()
    )
    if not exists:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    return {
        "conversation_id": conversation_id,
        "messages": get_messages(conversation_id),
    }


@app.patch("/conversations/{conversation_id}/rename")
def update_conversation_title(
    conversation_id: int,
    request: RenameRequest,
):
    try:
        updated = rename_conversation(conversation_id, request.title)
        if not updated:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        return {
            "message": "Conversation renamed successfully.",
            "id": conversation_id,
            "title": request.title.strip(),
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.delete("/conversations/{conversation_id}")
def remove_conversation(conversation_id: int):
    deleted = delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"message": "Conversation deleted successfully."}
