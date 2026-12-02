import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from fastapi import status
from pypdf import PdfReader

from app.core.exceptions import AppError
from app.utils.text import normalize_text

MAX_UPLOAD_BYTES = 10 * 1024 * 1024 # 10 MB

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")

_EXTENSION_TO_SOURCE_TYPE: dict[str, str] = {
    ".txt": "text",
    ".md": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
}


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """A logical section of a parsed document (e.g., a PDF page or a Markdown heading)."""
    
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    
    
@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Result of parsing an uploaded file into structured sections."""
    
    source_type: str
    sections: list[ParsedSection]
    
    @property
    def full_text(self) -> str:
        return "\n\n".join(section.text for section in self.sections)
    

def _parse_txt(raw_bytes: bytes) -> list[ParsedSection]:
    text = normalize_text(raw_bytes.decode("utf-8-sig", errors="replace"))
    if not text:
        return []
    return [ParsedSection(text=text, metadata={})]


def _parse_markdown(raw_bytes: bytes) -> list[ParsedSection]:
    raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
    sections: list[ParsedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []
    
    def _flush() -> None:
        cleaned = normalize_text("\n".join(buffer))
        if cleaned:
            meta = {"section": current_heading} if current_heading else {}
            sections.append(ParsedSection(text=cleaned, metadata=meta))
            
    for line in raw_text.splitlines():
        match = _MD_HEADING_RE.match(line.strip())
        if match:
            _flush()
            current_heading = match.group(2).strip()
            buffer = [line.strip()]
        else:
            buffer.append(line)
    
    _flush()
    return sections


def _parse_pdf(raw_bytes: bytes) -> list[ParsedSection]:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="DOCUMENT_PARSE_ERROR",
            message=f"Could not read PDF file: {exc}",
        ) from exc
        
    if reader.is_encrypted:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="DOCUMENT_ENCRYPTED",
            message="Password-protected PDF files are not supported.",
        )
        
    sections: list[ParsedSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            sections.append(ParsedSection(text=text, metadata={"page": page_num}))
    return sections


def _parse_docx(raw_bytes: bytes) -> list[ParsedSection]:
    try:
        doc = DocxDocument(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="DOCUMENT_PARSE_ERROR",
            message=f"Could not read DOCX file: {exc}",
        ) from exc
        
    sections: list[ParsedSection] = []
    current_heading: str | None = None
    buffer: list[str] = []
    
    def _flush() -> None:
        cleaned = normalize_text("\n".join(buffer))
        if cleaned:
            meta = {"section": current_heading} if current_heading else {}
            sections.append(ParsedSection(text=cleaned, metadata=meta))
            
    for para in doc.paragraphs:
        para_text = para.text.strip()
        if not para_text:
            continue
        
        style_name = (para.style.name or "") if para.style is not None else ""
        if style_name.startswith("Heading"):
            _flush()
            current_heading = para_text
            buffer = [para_text]
        else:
            buffer.append(para_text)
            
    _flush()
    return sections

_PARSERS: dict[str, Callable[[bytes], list[ParsedSection]]] = {
    ".txt": _parse_txt,
    ".md": _parse_markdown,
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
}


def parse_document(filename: str, raw_bytes: bytes) -> ParsedDocument:
    """Validate an parse raw file bytes into structured section with metadata."""
    
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise AppError(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            code="FILE_TOO_LARGE",
            message=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
        
    ext = Path(filename).suffix.lower()
    if ext not in _PARSERS:
        supported = ", ".join(sorted(_PARSERS.keys()))
        raise AppError(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            code="UNSUPPORTED_FILE_TYPE",
            message=f"Unsupported file type '{ext or 'unknown'}'. Supported: {supported}.",
        )
        
    sections = _PARSERS[ext](raw_bytes)
    if not sections:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="DOCUMENT_EMPTY_CONTENT",
            message=(
                "No extractable text found in document "
                "(scanned PDF without OCR is not supported)."
            ),
        )
        
    return ParsedDocument(
        source_type=_EXTENSION_TO_SOURCE_TYPE[ext],
        sections=sections,
    )