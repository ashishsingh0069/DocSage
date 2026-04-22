"""
Phase 1 — PDF Ingestion & Normalization
Handles: extraction, cleaning, overlapping chunking
"""

import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Optional

import pdfplumber
import fitz  # PyMuPDF

# ── Chunk config ────────────────────────────────────────────────────────────
CHUNK_SIZE = 300       # tokens (approx words for simplicity)
CHUNK_OVERLAP = 50     # token overlap between consecutive chunks


# ── Low-level extraction ─────────────────────────────────────────────────────

def extract_with_pdfplumber(pdf_path: str) -> List[Dict[str, Any]]:
    """Extract text page-by-page using pdfplumber (good for tables/columns)."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            pages.append({"page": page_num, "text": text, "source": "pdfplumber"})
    return pages


def extract_with_pymupdf(pdf_path: str) -> List[Dict[str, Any]]:
    """Extract text page-by-page using PyMuPDF (faster, better for scanned)."""
    pages = []
    doc = fitz.open(pdf_path)
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        pages.append({"page": page_num, "text": text, "source": "pymupdf"})
    doc.close()
    return pages


def extract_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Hybrid extraction: try pdfplumber first; if a page is empty,
    fall back to PyMuPDF for that page.
    """
    plumber_pages = extract_with_pdfplumber(pdf_path)
    mupdf_pages = extract_with_pymupdf(pdf_path)

    merged = []
    for pb, mu in zip(plumber_pages, mupdf_pages):
        if pb["text"].strip():
            merged.append(pb)
        else:
            mu["source"] = "pymupdf-fallback"
            merged.append(mu)
    return merged


# ── Text normalisation ───────────────────────────────────────────────────────

_HEADER_FOOTER_RE = re.compile(
    r"^(?:page\s+\d+|\d+\s*$|[-–—]+\s*\d+\s*[-–—]+)$",
    re.IGNORECASE | re.MULTILINE,
)

def normalize_text(text: str) -> str:
    """
    Clean raw PDF text:
    - Fix Unicode / encoding artifacts
    - Strip page-number headers/footers
    - Collapse excessive whitespace & hyphens at line boundaries
    """
    # 1. Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # 2. Remove common PDF artifacts (ligatures rendered as boxes, etc.)
    text = text.replace("\x00", "").replace("\ufffd", "")

    # 3. Strip likely headers/footers
    text = _HEADER_FOOTER_RE.sub("", text)

    # 4. Fix soft-hyphens at line breaks (de-hyphenation)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # 5. Collapse multiple blank lines → single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 6. Collapse inline whitespace
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# ── Token-aware chunking ─────────────────────────────────────────────────────

def _approximate_token_count(text: str) -> int:
    """Fast approximation: split on whitespace. ~1 word ≈ 1.3 tokens."""
    return len(text.split())


def chunk_text(
    text: str,
    page_num: int,
    doc_name: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Split normalized text into overlapping chunks.
    Returns a list of chunk dicts with metadata.
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        chunks.append({
            "chunk_id": f"{doc_name}::p{page_num}::c{chunk_index}",
            "doc_name": doc_name,
            "page": page_num,
            "chunk_index": chunk_index,
            "text": chunk_text_str,
            "token_count": len(chunk_words),
        })

        chunk_index += 1
        # Slide forward, leaving an overlap window
        start += chunk_size - chunk_overlap

    return chunks


# ── Public API ───────────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Full pipeline: extract → normalize → chunk.
    Returns a flat list of chunk dicts ready for embedding.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_name = path.stem
    pages = extract_pages(pdf_path)

    all_chunks: List[Dict[str, Any]] = []
    for page_data in pages:
        clean_text = normalize_text(page_data["text"])
        if not clean_text:
            continue
        chunks = chunk_text(
            text=clean_text,
            page_num=page_data["page"],
            doc_name=doc_name,
        )
        all_chunks.extend(chunks)

    return all_chunks


def ingest_multiple_pdfs(pdf_paths: List[str]) -> List[Dict[str, Any]]:
    """Ingest a list of PDF files and return combined chunks."""
    all_chunks = []
    for pdf_path in pdf_paths:
        chunks = ingest_pdf(pdf_path)
        all_chunks.extend(chunks)
    return all_chunks
