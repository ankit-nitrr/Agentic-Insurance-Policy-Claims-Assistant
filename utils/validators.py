"""
Input validation and security helpers.
Validates user inputs, uploaded files, policy IDs, and sanitizes error messages
so API keys or sensitive internals are never leaked.
"""

import re
from typing import Tuple

from config import ALLOWED_EXTENSIONS, MAX_QUERY_LENGTH, MAX_UPLOAD_SIZE_MB

# Policy ID format: e.g. POL-1001, POL-2025-01, etc.
POLICY_ID_PATTERN = re.compile(r"^[A-Z]{2,6}-\d{3,10}(?:-[A-Z0-9]{1,6})?$")
SAFE_CHAT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_policy_id(policy_id: str) -> Tuple[bool, str]:
    """Validates and normalizes a dummy policy ID."""
    if not policy_id or not isinstance(policy_id, str):
        return False, "Policy ID is required."
    cleaned = policy_id.strip().upper()
    if not POLICY_ID_PATTERN.match(cleaned):
        return (
            False,
            f"Invalid Policy ID format '{policy_id}'. Expected format like 'POL-1001'.",
        )
    return True, cleaned


def validate_user_query(query: str) -> Tuple[bool, str]:
    """Validates that a user chat/agent query is non-empty and within length limits."""
    if not query or not isinstance(query, str):
        return False, "Please enter a non-empty question or request."
    cleaned = query.strip()
    if not cleaned:
        return False, "Please enter a non-empty question or request."
    if len(cleaned) > MAX_QUERY_LENGTH:
        return (
            False,
            f"Input is too long ({len(cleaned)} chars). Maximum allowed is {MAX_QUERY_LENGTH} characters.",
        )
    return True, cleaned


def sanitize_chat_id(chat_id: str) -> str:
    """Ensures chat_id cannot be used for path traversal."""
    if not chat_id or not SAFE_CHAT_ID_PATTERN.match(chat_id):
        raise ValueError("Invalid chat identifier.")
    return chat_id


def validate_uploaded_file(uploaded_file) -> Tuple[bool, str]:
    """Validates uploaded file extension and size before processing."""
    if uploaded_file is None:
        return False, "No file provided."

    filename = getattr(uploaded_file, "name", "")
    lower_name = filename.lower()
    if not lower_name.endswith(ALLOWED_EXTENSIONS):
        return (
            False,
            f"Unsupported file type for '{filename}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}.",
        )

    size_bytes = getattr(uploaded_file, "size", None)
    if size_bytes is not None:
        max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if size_bytes == 0:
            return False, f"Uploaded file '{filename}' is empty."
        if size_bytes > max_bytes:
            return (
                False,
                f"File '{filename}' exceeds the {MAX_UPLOAD_SIZE_MB} MB size limit.",
            )

    return True, "OK"


def format_safe_error(err: Exception) -> str:
    """
    Formats an exception into a user-friendly message without exposing API keys.
    """
    msg = str(err)
    # Redact anything resembling a Google API key (AIza...)
    msg = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "[REDACTED_API_KEY]", msg)

    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return (
            "Invalid Gemini API Key. Google Gemini keys must start with 'AIzaSy...'. "
            "Please check your .env file."
        )
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
        return "Gemini API rate limit or quota reached. Please wait a moment and try again."
    return msg
