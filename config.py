"""
Centralized configuration for the Agentic Insurance Policy & Claims Assistant.
Keeps model names, paths, limits, and demo disclaimers separate from application logic.
"""

import os
from dotenv import load_dotenv

load_dotenv(override=True)

# Application metadata & disclaimers
APP_TITLE = "Agentic Insurance Policy & Claims Assistant"
DEMO_DISCLAIMER = (
    "Demonstration System Only: Uses sample insurance documents and dummy policy data. "
    "Not an actual HDFC ERGO system. The AI never approves or rejects claims; "
    "all claim decisions remain under human supervision."
)

# Directories and database paths
DATA_DIR = "data"
CHATS_DIR = os.path.join(DATA_DIR, "chats")
INDEXES_BASE_DIR = os.path.join(DATA_DIR, "indexes")
SAMPLE_DOCS_DIR = "sample_docs"
DB_PATH = os.path.join(DATA_DIR, "insurance_assistant.db")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHATS_DIR, exist_ok=True)
os.makedirs(INDEXES_BASE_DIR, exist_ok=True)
os.makedirs(SAMPLE_DOCS_DIR, exist_ok=True)

# Gemini models
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3-flash-preview"
FAST_CHAT_MODEL = "gemini-flash-lite-latest"
FALLBACK_CHAT_MODELS = [
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]
TEMPERATURE = 0.2
REQUEST_TIMEOUT_SECONDS = 25

# RAG chunking & retrieval defaults (preserved from original project)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K_CHUNKS = 4

# Agent loop limits
MAX_AGENT_TOOL_STEPS = 5

# Security & upload limits
MAX_UPLOAD_SIZE_MB = 20
MAX_QUERY_LENGTH = 2000
ALLOWED_EXTENSIONS = (".pdf", ".docx", ".doc")

# Valid human review statuses
REVIEW_STATUSES = [
    "Pending Review",
    "Reviewed",
    "More Information Required",
    "Escalated",
]


def get_gemini_api_key(explicit_key: str | None = None) -> str:
    """
    Returns the Gemini API key from an explicit argument or environment variables.
    Never logs or prints the key.
    """
    load_dotenv(override=True)
    key = (
        explicit_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()
    if key:
        os.environ["GEMINI_API_KEY"] = key
        os.environ["GOOGLE_API_KEY"] = key
    return key
