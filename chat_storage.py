import json
import os
import sqlite3
from datetime import datetime, timezone


# ==================================
# DATABASE CONFIGURATION
# ==================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chat_history.db")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


# ==================================
# INITIALIZE DATABASE
# ==================================

def initialize_database():
    """Create chat and document tables without deleting existing data."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
        """)

        # One record per uploaded file. user_id is reserved for the
        # authentication phase; it remains nullable in this portfolio build.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                mime_type TEXT,
                file_size INTEGER NOT NULL DEFAULT 0,
                storage_path TEXT,
                index_path TEXT,
                status TEXT NOT NULL DEFAULT 'uploaded',
                page_count INTEGER,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                embedding_model TEXT,
                checksum TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Text and page metadata are stored in SQLite. Embedding vectors
        # themselves remain in the document's FAISS index.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                page_number INTEGER,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE,
                UNIQUE (document_id, chunk_index)
            )
        """)

        # A conversation can reference multiple documents, and a document
        # can be reused by multiple conversations.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_documents (
                conversation_id INTEGER NOT NULL,
                document_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (conversation_id, document_id),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE,
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_user
            ON documents(user_id)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_status
            ON documents(status)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document
            ON document_chunks(document_id, chunk_index)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_documents_document
            ON conversation_documents(document_id)
        """)

    print("Chat and document database initialized!")


# ==================================
# CONVERSATIONS
# ==================================

def create_conversation(title="New Chat"):
    now = utc_now()
    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO conversations (title, created_at, updated_at)
            VALUES (?, ?, ?)
        """, (title, now, now))
        return cursor.lastrowid


def save_message(conversation_id, role, content):
    now = utc_now()
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (conversation_id, role, content, now))

        connection.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (now, conversation_id))


def get_conversations():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM conversations
            ORDER BY updated_at DESC
        """).fetchall()
        return [dict(row) for row in rows]


def get_messages(conversation_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()
        return [dict(row) for row in rows]


def rename_conversation(conversation_id, new_title):
    new_title = new_title.strip()
    if not new_title:
        raise ValueError("Conversation title cannot be empty.")
    if len(new_title) > 100:
        raise ValueError("Title cannot exceed 100 characters.")

    now = utc_now()
    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ?
        """, (new_title, now, conversation_id))
        return cursor.rowcount > 0


def delete_conversation(conversation_id):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (conversation_id,))
        return cursor.rowcount > 0


# ==================================
# DOCUMENTS
# ==================================

def create_document(
    filename,
    file_type,
    file_size=0,
    mime_type=None,
    user_id=None,
    storage_path=None,
    checksum=None,
):
    """Create a document record and return its database ID."""
    now = utc_now()
    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO documents (
                user_id, filename, file_type, mime_type, file_size,
                storage_path, checksum, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?)
        """, (
            user_id, filename, file_type.lower(), mime_type, file_size,
            storage_path, checksum, now, now,
        ))
        return cursor.lastrowid


def get_documents(user_id=None):
    """List documents, newest first. With user_id, restrict to that owner."""
    with get_connection() as connection:
        if user_id is None:
            rows = connection.execute("""
                SELECT * FROM documents ORDER BY created_at DESC, id DESC
            """).fetchall()
        else:
            rows = connection.execute("""
                SELECT * FROM documents
                WHERE user_id = ?
                ORDER BY created_at DESC, id DESC
            """, (user_id,)).fetchall()
        return [dict(row) for row in rows]


def get_document(document_id, user_id=None):
    with get_connection() as connection:
        if user_id is None:
            row = connection.execute("""
                SELECT * FROM documents WHERE id = ?
            """, (document_id,)).fetchone()
        else:
            row = connection.execute("""
                SELECT * FROM documents
                WHERE id = ? AND user_id = ?
            """, (document_id, user_id)).fetchone()
        return dict(row) if row else None


def update_document_status(
    document_id,
    status,
    page_count=None,
    chunk_count=None,
    index_path=None,
    embedding_model=None,
    error_message=None,
):
    allowed_statuses = {"uploaded", "processing", "processed", "failed"}
    if status not in allowed_statuses:
        raise ValueError(f"Invalid document status: {status}")

    now = utc_now()
    with get_connection() as connection:
        cursor = connection.execute("""
            UPDATE documents
            SET status = ?,
                page_count = COALESCE(?, page_count),
                chunk_count = COALESCE(?, chunk_count),
                index_path = COALESCE(?, index_path),
                embedding_model = COALESCE(?, embedding_model),
                error_message = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            status, page_count, chunk_count, index_path,
            embedding_model, error_message, now, document_id,
        ))
        return cursor.rowcount > 0


def save_document_chunks(document_id, chunks):
    """Replace all stored text chunks for a document in one transaction."""
    now = utc_now()
    with get_connection() as connection:
        exists = connection.execute(
            "SELECT 1 FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if not exists:
            raise ValueError("Document not found.")

        connection.execute(
            "DELETE FROM document_chunks WHERE document_id = ?",
            (document_id,),
        )

        rows = []
        for position, chunk in enumerate(chunks):
            metadata = chunk.get("metadata")
            rows.append((
                document_id,
                chunk.get("chunk_index", position),
                chunk["text"],
                chunk.get("page") or chunk.get("page_number"),
                json.dumps(metadata, ensure_ascii=False) if metadata is not None else None,
                now,
            ))

        connection.executemany("""
            INSERT INTO document_chunks (
                document_id, chunk_index, text, page_number,
                metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, rows)

        connection.execute("""
            UPDATE documents
            SET chunk_count = ?, updated_at = ?
            WHERE id = ?
        """, (len(rows), now, document_id))


def get_document_chunks(document_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM document_chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
        """, (document_id,)).fetchall()

        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = (
                json.loads(item.pop("metadata_json"))
                if item.get("metadata_json")
                else None
            )
            result.append(item)
        return result


def delete_document(document_id, user_id=None):
    """Delete the DB record; ON DELETE CASCADE removes chunks and chat links.

    The caller is responsible for deleting the corresponding physical file
    and FAISS index after checking the stored paths.
    """
    with get_connection() as connection:
        if user_id is None:
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
        else:
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ? AND user_id = ?",
                (document_id, user_id),
            )
        return cursor.rowcount > 0


# ==================================
# CONVERSATION-DOCUMENT LINKS
# ==================================

def attach_document_to_conversation(conversation_id, document_id):
    now = utc_now()
    with get_connection() as connection:
        conversation_exists = connection.execute(
            "SELECT 1 FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        document_exists = connection.execute(
            "SELECT 1 FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()

        if not conversation_exists:
            raise ValueError("Conversation not found.")
        if not document_exists:
            raise ValueError("Document not found.")

        connection.execute("""
            INSERT OR IGNORE INTO conversation_documents (
                conversation_id, document_id, created_at
            )
            VALUES (?, ?, ?)
        """, (conversation_id, document_id, now))


def detach_document_from_conversation(conversation_id, document_id):
    with get_connection() as connection:
        cursor = connection.execute("""
            DELETE FROM conversation_documents
            WHERE conversation_id = ? AND document_id = ?
        """, (conversation_id, document_id))
        return cursor.rowcount > 0


def get_conversation_documents(conversation_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT d.*
            FROM documents AS d
            INNER JOIN conversation_documents AS cd
                ON cd.document_id = d.id
            WHERE cd.conversation_id = ?
            ORDER BY cd.created_at ASC
        """, (conversation_id,)).fetchall()
        return [dict(row) for row in rows]
