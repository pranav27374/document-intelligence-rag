"""Safe text extraction for common office document formats."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Text files must use UTF-8 encoding.") from exc


def extract_text(filename: str, data: bytes) -> str:
    """Extract text from a supported file payload; never writes uploads to disk."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or '(no extension)'}")
    if not data:
        raise ValueError("The uploaded file is empty.")

    if extension in {".txt", ".md"}:
        text = _decode_text(data)
    elif extension == ".pdf":
        try:
            reader = PdfReader(BytesIO(data))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError("Unable to read this PDF. Check that it is valid and not password-protected.") from exc
    else:
        try:
            document = Document(BytesIO(data))
            paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
            table_rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for table in document.tables
                for row in table.rows
            ]
            text = "\n\n".join(paragraphs + table_rows)
        except Exception as exc:
            raise ValueError("Unable to read this DOCX. Check that it is a valid Word document.") from exc

    normalized = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not normalized:
        raise ValueError("No extractable text was found in this file.")
    return normalized


async def read_upload(upload: UploadFile, max_bytes: int) -> tuple[str, bytes]:
    filename = Path(upload.filename or "document").name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    try:
        extract_text(filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return filename, data
