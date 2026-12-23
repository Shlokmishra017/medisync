"""In-memory PDF and TXT medical document ingestion."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


class DocumentParseError(Exception):
    """Raised when an uploaded or pasted document cannot be parsed."""


@dataclass
class ParsedDocument:
    """In-memory representation of a parsed medical document."""

    filename: str
    file_type: str
    text: str
    page_count: int
    char_count: int
    word_count: int


def parse_pdf_bytes(file_bytes: bytes, filename: str = "document.pdf") -> ParsedDocument:
    """Extract text from a multi-page PDF kept strictly in memory."""
    if not file_bytes:
        raise DocumentParseError("The uploaded PDF file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise DocumentParseError("The PDF file exceeds the 15 MB size limit.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise DocumentParseError(
            "Unable to read the PDF file. It may be corrupted or encrypted."
        ) from exc
    except Exception as exc:
        raise DocumentParseError(
            "An unexpected error occurred while opening the PDF file."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                raise DocumentParseError(
                    "The PDF file is password-protected. Please upload an unlocked copy."
                )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                "The PDF file is password-protected and could not be unlocked."
            ) from exc

    if not reader.pages:
        raise DocumentParseError("The PDF file contains no pages.")

    page_texts: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            content = page.extract_text() or ""
        except Exception:
            content = ""
        content = content.strip()
        if content:
            page_texts.append(f"--- Page {index} ---\n{content}")

    full_text = "\n\n".join(page_texts).strip()
    if not full_text:
        raise DocumentParseError(
            "No selectable text was found in this PDF. It may be a scanned image."
        )

    return ParsedDocument(
        filename=filename,
        file_type="pdf",
        text=full_text,
        page_count=len(reader.pages),
        char_count=len(full_text),
        word_count=len(full_text.split()),
    )


def parse_text_bytes(file_bytes: bytes, filename: str = "document.txt") -> ParsedDocument:
    """Decode a plain text (.txt) document kept strictly in memory."""
    if not file_bytes:
        raise DocumentParseError("The uploaded text file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise DocumentParseError("The text file exceeds the 15 MB size limit.")

    decoded: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentParseError(
            "Unable to decode the text file. Please save it using UTF-8 encoding."
        )

    cleaned = decoded.strip()
    if not cleaned:
        raise DocumentParseError("The uploaded text file contains only whitespace.")

    return ParsedDocument(
        filename=filename,
        file_type="txt",
        text=cleaned,
        page_count=1,
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
    )


def parse_raw_text(text: str, filename: str = "pasted_notes.txt") -> ParsedDocument:
    """Validate and wrap directly pasted medical document text."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise DocumentParseError("Please enter or paste medical document text first.")

    return ParsedDocument(
        filename=filename,
        file_type="text_input",
        text=cleaned,
        page_count=1,
        char_count=len(cleaned),
        word_count=len(cleaned.split()),
    )


def parse_uploaded_file(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Dispatch parsing based on file extension."""
    lower_name = (filename or "").lower()
    if lower_name.endswith(".pdf"):
        return parse_pdf_bytes(file_bytes, filename=filename)
    if lower_name.endswith(".txt"):
        return parse_text_bytes(file_bytes, filename=filename)
    raise DocumentParseError(
        "Unsupported file format. Please upload a .pdf or .txt file."
    )
