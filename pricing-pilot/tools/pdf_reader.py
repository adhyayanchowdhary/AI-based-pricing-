"""
tools/pdf_reader.py

Utility for extracting text from an optional uploaded PDF (e.g., a company
brief, product spec, or annual report excerpt). The extracted text is
passed directly into the Research Agent's prompt as additional context.

This is intentionally a one-shot text extraction, not a retrieval system:
no chunking, no embeddings, no vector store. Per project scope, we do not
build RAG.
"""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


def extract_pdf_text(pdf_file: Union[BytesIO, bytes], max_characters: int = 8000) -> str:
    """Extract and return plain text from an uploaded PDF file.

    Args:
        pdf_file: A file-like object (e.g., Streamlit's UploadedFile) or raw bytes.
        max_characters: Truncate extracted text to this many characters so the
            Research Agent prompt stays a reasonable size.

    Returns:
        Extracted text, truncated to max_characters. Returns an empty string
        if no text could be extracted (e.g., a scanned/image-only PDF).

    Raises:
        ValueError: if the file cannot be parsed as a PDF at all, or is
            password-protected and cannot be opened.
    """
    try:
        stream = BytesIO(pdf_file) if isinstance(pdf_file, bytes) else pdf_file
        reader = PdfReader(stream)
    except PdfReadError as exc:
        raise ValueError(f"Could not read the uploaded file as a PDF: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - surface any parser failure as a clear, actionable error
        raise ValueError(f"Unexpected error opening the PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("The uploaded PDF is password-protected and could not be opened.") from exc

    extracted_pages: list[str] = []
    for page_index, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - one bad page shouldn't fail the whole extraction
            logger.warning("Failed to extract text from PDF page %d: %s", page_index, exc)
            page_text = ""
        if page_text:
            extracted_pages.append(page_text)

    full_text = "\n\n".join(extracted_pages).strip()

    if not full_text:
        return ""

    if len(full_text) > max_characters:
        return full_text[:max_characters].rstrip() + "\n\n[...truncated...]"

    return full_text
