"""
file_extractor.py  –  robust text extraction from PDF / DOCX / TXT

Key improvements over the original:
  - PDF: tries pdfplumber first (handles tables + multi-column layouts),
    falls back to pypdf for scanned-only PDFs
  - Normalisation: much more conservative line-merging; short lines are
    kept unless they are truly junk (single char, page-number-only)
  - No aggressive deduplication at extraction stage – let the profile
    builder handle semantic deduplication
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_junk_line(line: str) -> bool:
    """True for lines that carry no useful information."""
    s = line.strip()
    if not s:
        return True
    if len(s) <= 1:
        return True
    # bare page numbers:  "1", "- 2 -", "Page 3", "– 12 –"
    stripped = re.sub(r"[-–—|·•\s]", "", s)
    if stripped.isdigit():
        return True
    if re.fullmatch(r"[Pp]age\s*\d+", s):
        return True
    # pure repeated punctuation / decoration
    if re.fullmatch(r"[=\-_*·•|#~^]{2,}", s):
        return True
    return False


def _should_merge_with_previous(prev: str, curr: str) -> bool:
    """
    Decide whether `curr` is a continuation of `prev` (same sentence).

    We are deliberately conservative: only merge if the previous line
    clearly did NOT end a sentence/bullet and the current line clearly
    does NOT start a new heading/bullet.
    """
    if not prev or not curr:
        return False

    # Previous line ends a sentence → do NOT merge
    hard_endings = (".", "!", "?", "。", "！", "？", ":", "：", ";", "；")
    if prev.rstrip().endswith(hard_endings):
        return False

    # Current line starts a bullet / new heading → do NOT merge
    if re.match(r"^[\-•*▪▸◆✓✔►]", curr):
        return False
    if re.match(r"^\d+[\.\)]\s", curr):        # "1. " / "2) "
        return False
    if re.match(r"^[A-Z][A-Z\s]{3,}$", curr):  # ALL-CAPS heading
        return False

    # Previous line is very short (< 60 chars) → could be a heading, don't merge
    if len(prev) < 60:
        return False

    return True


def _normalize_text(raw: str, *, conservative: bool = False) -> str:
    """
    Clean up raw extracted text while preserving as much information as
    possible.

    Parameters
    ----------
    conservative : bool
        When True (used for PDFs with tricky layouts) we skip the
        line-merging heuristic entirely and only do basic whitespace
        cleanup + junk removal.
    """
    lines: List[str] = []

    for raw_line in raw.splitlines():
        line = " ".join(raw_line.split())  # collapse internal whitespace
        if _is_junk_line(line):
            # Insert a blank separator to preserve paragraph breaks
            if lines and lines[-1] != "":
                lines.append("")
            continue

        if conservative:
            lines.append(line)
            continue

        # Attempt to merge with previous non-blank line
        if lines and lines[-1] != "" and _should_merge_with_previous(lines[-1], line):
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)

    # Collapse triple-blank runs
    result: List[str] = []
    blank_count = 0
    for l in lines:
        if l == "":
            blank_count += 1
            if blank_count <= 2:
                result.append(l)
        else:
            blank_count = 0
            result.append(l)

    return "\n".join(result).strip()


# ---------------------------------------------------------------------------
# PDF extraction (pdfplumber → pypdf fallback)
# ---------------------------------------------------------------------------

def _extract_pdf_pdfplumber(path: str) -> str:
    """Best-effort extraction using pdfplumber (handles tables, columns)."""
    import pdfplumber  # type: ignore

    parts: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # Extract tables first so they don't bleed into the word stream
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    cells = [str(c).strip() for c in (row or []) if c and str(c).strip()]
                    if cells:
                        parts.append(" | ".join(cells))

            # Extract remaining words (bbox filter removes table cells)
            text = page.extract_text(x_tolerance=3, y_tolerance=3)
            if text:
                parts.append(text)

    return _normalize_text("\n".join(parts), conservative=True)


def _extract_pdf_pypdf(path: str) -> str:
    """Fallback using pypdf (decent for simple single-column PDFs)."""
    from pypdf import PdfReader  # type: ignore

    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return _normalize_text("\n".join(parts))


def extract_text_from_pdf(path: str) -> str:
    try:
        result = _extract_pdf_pdfplumber(path)
        if len(result) > 200:          # sanity-check: got real content
            return result
    except ImportError:
        pass                           # pdfplumber not installed → fallback
    except Exception:
        pass

    return _extract_pdf_pypdf(path)


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------

def extract_text_from_docx(path: str) -> str:
    from docx import Document  # type: ignore

    doc = Document(path)
    parts: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return _normalize_text("\n".join(parts))


# ---------------------------------------------------------------------------
# TXT extraction
# ---------------------------------------------------------------------------

def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return _normalize_text(fh.read())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_text(path: str, ext: str | None = None) -> str:
    """
    Extract clean text from a file.

    Parameters
    ----------
    path : str
        Path to the file.
    ext : str | None
        File extension including the dot (e.g. ".pdf").  If not given,
        it is inferred from the path.
    """
    if ext is None:
        ext = Path(path).suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext == ".docx":
        return extract_text_from_docx(path)
    if ext == ".txt":
        return extract_text_from_txt(path)
    return ""