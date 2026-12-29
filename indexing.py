"""
Document text extraction, chunking, Gemini embeddings, and FAISS vector store persistence.
Preserves the original RAG indexing pipeline while adding page/section metadata
and input/file validation.
"""

import os
from typing import Any, Dict, List, Optional, Union
from dotenv import load_dotenv
from pypdf import PdfReader
import docx

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEXES_BASE_DIR,
    get_gemini_api_key,
)
from utils.validators import sanitize_chat_id, validate_uploaded_file

load_dotenv(override=True)


def get_embedding_model(api_key: Optional[str] = None) -> GoogleGenerativeAIEmbeddings:
    """Initializes and returns the Google Gemini embeddings model."""
    key = get_gemini_api_key(api_key)
    if not key:
        raise ValueError(
            "Gemini API Key not found. Please set GEMINI_API_KEY in your .env file."
        )
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=key,
    )


def extract_segments_from_file(uploaded_file) -> List[Dict[str, Any]]:
    """
    Extracts text segments with page/section metadata from PDF or DOCX files.
    Returns a list of dicts: {"text": str, "metadata": {"source": str, "page": int | None, "section": str | None}}.
    """
    is_valid, reason = validate_uploaded_file(uploaded_file)
    if not is_valid:
        raise ValueError(reason)

    filename = uploaded_file.name
    lower_name = filename.lower()
    segments: List[Dict[str, Any]] = []

    uploaded_file.seek(0)

    try:
        if lower_name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            for i, page in enumerate(reader.pages, start=1):
                content = (page.extract_text() or "").strip()
                if content:
                    segments.append(
                        {
                            "text": content,
                            "metadata": {"source": filename, "page": i, "section": None},
                        }
                    )

        elif lower_name.endswith(".docx"):
            doc = docx.Document(uploaded_file)
            current_section = "General"
            buffer: List[str] = []

            for para in doc.paragraphs:
                txt = para.text.strip()
                if not txt:
                    continue
                style_name = (para.style.name if para.style else "") or ""
                if style_name.lower().startswith("heading"):
                    if buffer:
                        segments.append(
                            {
                                "text": "\n\n".join(buffer),
                                "metadata": {
                                    "source": filename,
                                    "page": None,
                                    "section": current_section,
                                },
                            }
                        )
                        buffer = []
                    current_section = txt[:80]
                buffer.append(txt)

            if buffer:
                segments.append(
                    {
                        "text": "\n\n".join(buffer),
                        "metadata": {
                            "source": filename,
                            "page": None,
                            "section": current_section,
                        },
                    }
                )

        elif lower_name.endswith(".doc"):
            raw_bytes = uploaded_file.read()
            decoded = raw_bytes.decode("utf-8", errors="ignore").strip()
            # Guard against binary .doc files yielding mostly control characters
            printable_ratio = (
                sum(ch.isprintable() or ch.isspace() for ch in decoded) / len(decoded)
                if decoded
                else 0
            )
            if decoded and printable_ratio > 0.85:
                segments.append(
                    {
                        "text": decoded,
                        "metadata": {"source": filename, "page": None, "section": "Document"},
                    }
                )
            else:
                raise ValueError(
                    f"Legacy binary .doc format is not reliably readable for '{filename}'. "
                    "Please convert it to .docx or .pdf."
                )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse '{filename}': {exc}") from exc

    if not segments:
        raise ValueError(f"Could not extract readable text from '{filename}'.")

    return segments


def extract_text_from_file(uploaded_file) -> str:
    """
    Backward-compatible helper that extracts raw text from an uploaded PDF or DOCX file.
    """
    segments = extract_segments_from_file(uploaded_file)
    return "\n\n".join(seg["text"] for seg in segments)


def create_vector_store(
    text: Union[str, List[Dict[str, Any]]],
    doc_name: str,
    api_key: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> FAISS:
    """
    Chunks text (or structured page/section segments), computes Gemini embeddings,
    and builds a FAISS vector store with source metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    if isinstance(text, list):
        texts = [seg["text"] for seg in text]
        metadatas = [seg["metadata"] for seg in text]
        chunks = splitter.create_documents(texts=texts, metadatas=metadatas)
    else:
        chunks = splitter.create_documents(
            texts=[text],
            metadatas=[{"source": doc_name, "page": None, "section": None}],
        )

    if not chunks:
        raise ValueError("Text splitting resulted in zero chunks.")

    embeddings = get_embedding_model(api_key=api_key)
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, chat_id: str) -> str:
    """Saves the FAISS vector index to the local filesystem for persistent chat recovery."""
    safe_id = sanitize_chat_id(chat_id)
    target_dir = os.path.join(INDEXES_BASE_DIR, safe_id)
    os.makedirs(target_dir, exist_ok=True)
    vector_store.save_local(target_dir)
    return target_dir


def load_vector_store(chat_id: str, api_key: Optional[str] = None) -> Optional[FAISS]:
    """Loads a previously persisted FAISS index for a specific chat."""
    try:
        safe_id = sanitize_chat_id(chat_id)
    except ValueError:
        return None

    target_dir = os.path.join(INDEXES_BASE_DIR, safe_id)
    if not os.path.exists(target_dir):
        return None

    try:
        embeddings = get_embedding_model(api_key=api_key)
        return FAISS.load_local(
            target_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        return None
