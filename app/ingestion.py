"""Multi-format ingestion, OCR extraction, and hierarchical chunking for News & Media Verification."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageEnhance, ImageOps

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    LONG_PDF_PAGE_THRESHOLD,
)
from app.schemas import DocumentMetadata, FileType

_ocr_engine: Any = None


def get_ocr_engine():
    """Lazily initialize RapidOCR ONNX engine (thread-safe singleton for CPU OCR)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _clean_text(text: str) -> str:
    """Normalize whitespace and repair PDF line-wrap hyphenation."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentence-like segments while preserving abbreviations reasonably."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Hierarchical paragraph- and sentence-aware recursive chunker.

    Uses ~750-character windows (~135-160 tokens) with ~120-character word-aligned overlap
    so journalistic claims retain source attribution and context without diluting cosine vectors.
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    atomic_units: list[str] = []

    for para in paragraphs:
        if len(para) <= chunk_size:
            atomic_units.append(para)
        else:
            sentences = _split_sentences(para)
            for sent in sentences:
                if len(sent) <= chunk_size:
                    atomic_units.append(sent)
                else:
                    # Hard-wrap extra-long sentences on word boundaries
                    words = sent.split(" ")
                    buf = []
                    for w in words:
                        candidate = " ".join(buf + [w])
                        if len(candidate) > chunk_size and buf:
                            atomic_units.append(" ".join(buf))
                            buf = [w]
                        else:
                            buf.append(w)
                    if buf:
                        atomic_units.append(" ".join(buf))

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in atomic_units:
        sep = "\n\n" if ("\n" in unit or current_len > 0) else ""
        added_len = len(unit) + (2 if current_units else 0)

        if current_units and (current_len + added_len > chunk_size):
            chunk_str = "\n\n".join(current_units).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Build word-aligned overlap tail from previous chunk
            overlap_text = chunk_str[-chunk_overlap:] if chunk_overlap > 0 else ""
            if overlap_text and len(chunk_str) > chunk_overlap:
                space_idx = overlap_text.find(" ")
                if space_idx != -1:
                    overlap_text = overlap_text[space_idx + 1 :].strip()

            current_units = [overlap_text] if overlap_text else []
            current_len = len(overlap_text)

        current_units.append(unit)
        current_len += len(unit) + (2 if len(current_units) > 1 else 0)

    if current_units:
        final_chunk = "\n\n".join(current_units).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks


def _run_rapidocr_on_pil(img: Image.Image) -> str:
    """Preprocess image (upscale + contrast boost) and run RapidOCR in reading order."""
    import numpy as np

    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    if w < 1400:
        scale = min(2.0, 1400.0 / max(w, 1))
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    rgb = ImageEnhance.Contrast(rgb).enhance(1.18)
    rgb = ImageEnhance.Sharpness(rgb).enhance(1.15)
    arr = np.array(rgb)

    ocr = get_ocr_engine()
    result, _ = ocr(arr)
    if not result:
        return ""

    # Sort OCR boxes roughly top-to-bottom (24px row bucket), then left-to-right
    def _sort_key(item: Any) -> tuple[int, float]:
        box = item[0]
        y_top = min(pt[1] for pt in box)
        x_left = min(pt[0] for pt in box)
        return (int(y_top // 24), x_left)

    sorted_items = sorted(result, key=_sort_key)
    lines: list[str] = []
    current_row_bucket: Optional[int] = None
    row_tokens: list[str] = []

    for item in sorted_items:
        box, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text or conf < 0.35:
            continue
        row_bucket = int(min(pt[1] for pt in box) // 24)
        if current_row_bucket is None or abs(row_bucket - current_row_bucket) <= 1:
            row_tokens.append(text)
            current_row_bucket = row_bucket if current_row_bucket is None else current_row_bucket
        else:
            lines.append(" ".join(row_tokens))
            row_tokens = [text]
            current_row_bucket = row_bucket

    if row_tokens:
        lines.append(" ".join(row_tokens))

    return _clean_text("\n".join(lines))


def parse_pdf(file_path: Path, source_url: Optional[str] = None) -> tuple[DocumentMetadata, list[dict[str, Any]]]:
    """
    Parse a PDF into Long PDF (>=12 pages) or Short PDF (<12 pages) with OCR fallback on scanned pages.
    """
    doc = fitz.open(str(file_path))
    page_count = len(doc)
    file_type: FileType = "long_pdf" if page_count >= LONG_PDF_PAGE_THRESHOLD else "short_pdf"

    ocr_used = False
    chunk_records: list[dict[str, Any]] = []
    total_chars = 0

    raw_bytes = file_path.read_bytes()
    doc_id = hashlib.sha256(f"{file_path.name}:{len(raw_bytes)}".encode("utf-8")).hexdigest()[:12]

    for page_idx in range(page_count):
        page = doc[page_idx]
        page_num = page_idx + 1
        text = _clean_text(page.get_text("text") or "")

        # Fallback to RapidOCR if page looks scanned (little native text)
        if len(text) < 60:
            pix = page.get_pixmap(dpi=180)
            mode = "RGB" if pix.n < 4 else "RGBA"
            pil_img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
            ocr_text = _run_rapidocr_on_pil(pil_img)
            if len(ocr_text) > len(text):
                text = ocr_text
                ocr_used = True

        if not text:
            continue

        total_chars += len(text)
        page_chunks = chunk_text(text)
        for c_idx, body in enumerate(page_chunks):
            chunk_id = f"{doc_id}_p{page_num}_c{c_idx + 1}"
            chunk_records.append(
                {
                    "chunk_id": chunk_id,
                    "text": body,
                    "metadata": {
                        "doc_id": doc_id,
                        "filename": file_path.name,
                        "file_type": file_type,
                        "page_or_section": f"Page {page_num}/{page_count}",
                        "page_count": page_count,
                        "ocr_used": ocr_used,
                        "source_url": source_url or "",
                    },
                }
            )

    doc.close()

    meta = DocumentMetadata(
        doc_id=doc_id,
        filename=file_path.name,
        file_type=file_type,
        page_count=page_count,
        char_count=total_chars,
        chunk_count=len(chunk_records),
        ocr_used=ocr_used,
        source_url=source_url,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    return meta, chunk_records


def parse_txt(file_path: Path, source_url: Optional[str] = None) -> tuple[DocumentMetadata, list[dict[str, Any]]]:
    """Parse plain-text transcripts, bulletins, or press releases into indexed chunks."""
    raw_bytes = file_path.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("latin-1", errors="replace")

    # Extract optional metadata URL from top lines if present
    detected_url = source_url
    url_match = re.search(r"^(?:Source\s*URL|URL|Source):\s*(https?://\S+)", raw_text, re.MULTILINE | re.IGNORECASE)
    if url_match and not detected_url:
        detected_url = url_match.group(1).strip()

    cleaned = _clean_text(raw_text)
    doc_id = hashlib.sha256(f"{file_path.name}:{len(raw_bytes)}".encode("utf-8")).hexdigest()[:12]
    chunks = chunk_text(cleaned)

    chunk_records: list[dict[str, Any]] = []
    for c_idx, body in enumerate(chunks):
        chunk_id = f"{doc_id}_s1_c{c_idx + 1}"
        chunk_records.append(
            {
                "chunk_id": chunk_id,
                "text": body,
                "metadata": {
                    "doc_id": doc_id,
                    "filename": file_path.name,
                    "file_type": "txt",
                    "page_or_section": f"Segment {c_idx + 1}/{len(chunks)}",
                    "page_count": 1,
                    "ocr_used": False,
                    "source_url": detected_url or "",
                },
            }
        )

    meta = DocumentMetadata(
        doc_id=doc_id,
        filename=file_path.name,
        file_type="txt",
        page_count=1,
        char_count=len(cleaned),
        chunk_count=len(chunk_records),
        ocr_used=False,
        source_url=detected_url,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    return meta, chunk_records


def parse_image(
    file_path: Path,
    source_url: Optional[str] = None,
    vision_summary: Optional[str] = None,
) -> tuple[DocumentMetadata, list[dict[str, Any]]]:
    """Parse infographic, chart, or scanned bulletin images using RapidOCR + optional Vision summary."""
    raw_bytes = file_path.read_bytes()
    doc_id = hashlib.sha256(f"{file_path.name}:{len(raw_bytes)}".encode("utf-8")).hexdigest()[:12]

    with Image.open(file_path) as img:
        ocr_text = _run_rapidocr_on_pil(img)

    sections: list[str] = []
    if ocr_text:
        sections.append(f"OCR Extracted Text from {file_path.name}:\n{ocr_text}")
    if vision_summary:
        sections.append(f"Vision Model Infographic Analysis:\n{vision_summary.strip()}")

    combined = _clean_text("\n\n".join(sections))
    if not combined:
        combined = f"Image file {file_path.name} contained minimal detectable OCR text."

    chunks = chunk_text(combined)
    chunk_records: list[dict[str, Any]] = []
    for c_idx, body in enumerate(chunks):
        chunk_id = f"{doc_id}_img_c{c_idx + 1}"
        chunk_records.append(
            {
                "chunk_id": chunk_id,
                "text": body,
                "metadata": {
                    "doc_id": doc_id,
                    "filename": file_path.name,
                    "file_type": "image",
                    "page_or_section": f"OCR Region {c_idx + 1}/{len(chunks)}",
                    "page_count": 1,
                    "ocr_used": True,
                    "source_url": source_url or "",
                },
            }
        )

    meta = DocumentMetadata(
        doc_id=doc_id,
        filename=file_path.name,
        file_type="image",
        page_count=1,
        char_count=len(combined),
        chunk_count=len(chunk_records),
        ocr_used=True,
        source_url=source_url,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    return meta, chunk_records


def parse_document(
    file_path: Path,
    source_url: Optional[str] = None,
    vision_summary: Optional[str] = None,
) -> tuple[DocumentMetadata, list[dict[str, Any]]]:
    """Dispatch document parsing based on file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path, source_url=source_url)
    if ext in {".txt", ".md"}:
        return parse_txt(file_path, source_url=source_url)
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return parse_image(file_path, source_url=source_url, vision_summary=vision_summary)
    raise ValueError(f"Unsupported file format '{ext}'. Allowed: .pdf, .txt, .png, .jpg, .jpeg")
