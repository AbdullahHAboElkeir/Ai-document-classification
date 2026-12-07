"""
text_extractor.py — Production document text extraction layer for Deployment.

Supported formats:
  - .pdf   (uses PyMuPDF `fitz` if installed, otherwise `pypdf`)
  - .docx  (uses `python-docx`; extracts headers, paragraphs, AND tables in reading order)
  - .txt   (UTF-8 / UTF-8-SIG / CP1252 / Latin-1 fallback)

Accepts:
  - Local file path (`str` or `Path`)
  - Raw `bytes` / `bytearray` (pass `filename="doc.pdf"`)
  - File-like objects (Streamlit `UploadedFile`, FastAPI `UploadFile.file`, `io.BytesIO`)

Output integrates directly with `inference.DocumentRouter.predict(raw_text)`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Union

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _read_source_bytes(
    source: Union[str, Path, bytes, bytearray, BinaryIO],
    filename: Optional[str] = None,
) -> tuple[bytes, str]:
    """Normalize path / bytes / file-like input into (raw_bytes, resolved_filename)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return path.read_bytes(), filename or path.name

    if isinstance(source, (bytes, bytearray)):
        if not filename:
            raise ValueError("`filename` (e.g., 'doc.pdf') is required when passing raw bytes.")
        return bytes(source), filename

    # File-like object (Streamlit UploadedFile, FastAPI UploadFile.file, BytesIO)
    resolved_name = filename or getattr(source, "name", None) or getattr(source, "filename", None)
    if not resolved_name:
        raise ValueError("`filename` could not be inferred from file object; pass `filename` explicitly.")

    if hasattr(source, "getvalue"):
        data = source.getvalue()
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if pos is not None and hasattr(source, "seek"):
            try:
                source.seek(pos)
            except Exception:
                pass

    return bytes(data), str(resolved_name)


def _extract_txt(data: bytes) -> tuple[str, str, Optional[int]]:
    """Decode plain-text bytes with graceful encoding fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            return text.strip(), f"txt-{encoding}", None
        except UnicodeDecodeError:
            continue
    text = data.decode("utf-8", errors="replace")
    return text.strip(), "txt-utf8-replace", None


def _extract_docx(data: bytes) -> tuple[str, str, Optional[int]]:
    """
    Extract text from a .docx file in natural reading order:
    includes section headers, body paragraphs, and table cells.
    """
    try:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise ImportError(
            "Missing dependency for .docx files. Install it with: pip install python-docx"
        ) from exc

    doc = Document(io.BytesIO(data))
    parts: List[str] = []

    # 1. Section headers (often hold document titles, company names, and reference codes)
    seen_headers = set()
    for section in doc.sections:
        header_lines = [p.text.strip() for p in section.header.paragraphs if p.text and p.text.strip()]
        header_block = "\n".join(header_lines)
        if header_block and header_block not in seen_headers:
            seen_headers.add(header_block)
            parts.append(header_block)

    # 2. Body elements (paragraphs & tables) strictly in reading order
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = para.text.strip()
            if txt:
                parts.append(txt)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            for row in table.rows:
                # Deduplicate horizontally merged cells while preserving order
                row_cells: List[str] = []
                prev_cell_text = None
                for cell in row.cells:
                    cell_txt = " ".join(
                        p.text.strip() for p in cell.paragraphs if p.text and p.text.strip()
                    )
                    if cell_txt and cell_txt != prev_cell_text:
                        row_cells.append(cell_txt)
                        prev_cell_text = cell_txt
                if row_cells:
                    parts.append(" | ".join(row_cells))

    return "\n".join(parts).strip(), "python-docx", None


def _extract_pdf(data: bytes) -> tuple[str, str, Optional[int]]:
    """
    Extract selectable text from a .pdf file.
    Prefers PyMuPDF (`fitz`) if installed, otherwise falls back to `pypdf`.
    """
    # Backend 1: PyMuPDF (fast & accurate layout extraction)
    try:
        import fitz  # type: ignore

        pages_text: List[str] = []
        with fitz.open(stream=data, filetype="pdf") as pdf:
            page_count = len(pdf)
            for page in pdf:
                txt = (page.get_text("text") or "").strip()
                if txt:
                    pages_text.append(txt)
        return "\n\n".join(pages_text).strip(), "pymupdf", page_count
    except ImportError:
        pass

    # Backend 2: pypdf (lightweight pure-Python default)
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "Missing dependency for .pdf files. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(io.BytesIO(data))
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF file is password-protected and cannot be read.") from exc

    page_count = len(reader.pages)
    pages_text = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(txt)

    return "\n\n".join(pages_text).strip(), "pypdf", page_count


def extract_document(
    source: Union[str, Path, bytes, bytearray, BinaryIO],
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract raw text + metadata from a .pdf, .docx, or .txt document.

    Returns:
        {
            "ok": bool,
            "text": str,
            "filename": str,
            "extension": str,
            "char_count": int,
            "page_count": int | None,
            "method": str | None,
            "warning": str | None,
            "error": str | None,
        }
    """
    try:
        raw_bytes, resolved_name = _read_source_bytes(source, filename=filename)
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "filename": filename or str(source),
            "extension": "",
            "char_count": 0,
            "page_count": None,
            "method": None,
            "warning": None,
            "error": str(exc),
        }

    ext = Path(resolved_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "ok": False,
            "text": "",
            "filename": resolved_name,
            "extension": ext,
            "char_count": 0,
            "page_count": None,
            "method": None,
            "warning": None,
            "error": (
                f"Unsupported file format '{ext or 'unknown'}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            ),
        }

    if len(raw_bytes) == 0:
        return {
            "ok": True,
            "text": "",
            "filename": resolved_name,
            "extension": ext,
            "char_count": 0,
            "page_count": 0 if ext == ".pdf" else None,
            "method": None,
            "warning": "Uploaded file is empty (0 bytes). Will route to Human Review.",
            "error": None,
        }

    try:
        if ext == ".txt":
            text, method, page_count = _extract_txt(raw_bytes)
        elif ext == ".docx":
            text, method, page_count = _extract_docx(raw_bytes)
        else:
            text, method, page_count = _extract_pdf(raw_bytes)
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "filename": resolved_name,
            "extension": ext,
            "char_count": 0,
            "page_count": None,
            "method": None,
            "warning": None,
            "error": f"Failed to extract text from '{resolved_name}': {exc}",
        }

    warning = None
    if not text:
        if ext == ".pdf":
            warning = (
                "No selectable text found in PDF (likely a scanned/image-only PDF). "
                "OCR is not enabled; document will be sent to Human Review."
            )
        else:
            warning = "No text extracted from document. Will route to Human Review."

    return {
        "ok": True,
        "text": text,
        "filename": resolved_name,
        "extension": ext,
        "char_count": len(text),
        "page_count": page_count,
        "method": method,
        "warning": warning,
        "error": None,
    }


def extract_text(
    source: Union[str, Path, bytes, bytearray, BinaryIO],
    filename: Optional[str] = None,
) -> str:
    """Convenience wrapper returning extracted raw text directly (raises ValueError on error)."""
    result = extract_document(source, filename=filename)
    if not result["ok"]:
        raise ValueError(result["error"])
    return result["text"]


# ==============================================================================
# QUICK CLI TEST (RUN IN POWERSHELL: `python text_extractor.py path/to/file.pdf`)
# ==============================================================================
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python text_extractor.py <path_to_pdf_docx_or_txt>")
        sys.exit(0)

    target = sys.argv[1]
    res = extract_document(target)
    print(f"File       : {res['filename']} ({res['extension']})")
    print(f"OK         : {res['ok']} | Method: {res['method']} | Pages: {res['page_count']}")
    print(f"Char count : {res['char_count']:,}")
    if res["warning"]:
        print(f"Warning    : {res['warning']}")
    if res["error"]:
        print(f"Error      : {res['error']}")
    if res["text"]:
        print("\n--- Preview (first 300 chars) ---")
        print(res["text"][:300])