
import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from the project .env file.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Local default: project root.
# Production: configure RAG_DATA_DIR to a persistent disk location.
DATA_DIR = Path(
    os.getenv("RAG_DATA_DIR", str(BASE_DIR))
).expanduser().resolve()

UPLOAD_DIRECTORY = DATA_DIR / "uploads"
INDEX_DIRECTORY = DATA_DIR / "document_indexes"
DB_PATH = DATA_DIR / "chat_history.db"

# Ensure storage directories exist.
UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
INDEX_DIRECTORY.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
