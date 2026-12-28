"""Extract local text from user-provided PDF, DOCX and TXT bytes.

No OCR, no network calls, no persistence. Review extracted text in the UI.
"""
from __future__ import annotations

import io
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_EXTRACTED_CHARS = 100000


def extract_document(filename: str, data: bytes) -> str:
    if not data:
        raise ValueError("File is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Use a file no larger than 5 MB, or paste relevant text.")
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        try:
            if data.startswith((b"\xff\xfe", b"\xfe\xff")):
                text = data.decode("utf-16")
            else:
                text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Save TXT files as UTF-8 or UTF-16.") from exc
    elif suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Use an unencrypted PDF or paste the text.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError("Use a PDF with at most 30 pages, or paste relevant sections.")
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                values = [cell.text.strip() for cell in row.cells]
                if any(values):
                    parts.append(" | ".join(values))
        text = "\n".join(parts)
    else:
        raise ValueError("Choose a PDF, DOCX or TXT file.")
    text = text.strip()
    if not text:
        raise ValueError(
            "No readable text was found. Scanned PDFs require OCR; "
            "copy and paste the document text instead."
        )
    if len(text) > MAX_EXTRACTED_CHARS:
        raise ValueError("Document is too long. Paste the relevant sections instead.")
    return text
