"""PDF ingestion: turn each PDF page into (display image, OCR result).

Two paths, chosen per page:
- Born-digital pages (embedded text layer) -> extract exact text and word
  boxes directly; no OCR, confidence 100.
- Scanned/image-only pages -> render at OCR-friendly resolution and return
  no result, signalling the caller to run the OCR pipeline.
"""

import cv2
import fitz  # PyMuPDF
import numpy as np

from .ocr import PageOcrResult, Word

# A page needs at least this many embedded words to trust its text layer;
# fewer usually means only a watermark or page number on a scanned page.
MIN_TEXT_LAYER_WORDS = 5

DISPLAY_TARGET_PX = 2000   # long side of the stored display image
OCR_TARGET_PX = 2800       # higher resolution when the page will be OCR'd


def open_pdf(raw: bytes) -> fitz.Document:
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise ValueError("PDF is password-protected")
    return doc


def page_count(raw: bytes) -> int:
    doc = open_pdf(raw)
    try:
        return doc.page_count
    finally:
        doc.close()


def _render(page: fitz.Page, target_px: int) -> np.ndarray:
    """Rasterize a page to a BGR image with its long side ~target_px."""
    long_side = max(page.rect.width, page.rect.height) or 1
    zoom = min(6.0, max(1.0, target_px / long_side))
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _result_from_text_layer(page: fitz.Page) -> "PageOcrResult | None":
    raw_words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
    if len(raw_words) < MIN_TEXT_LAYER_WORDS:
        return None
    pw, ph = page.rect.width, page.rect.height
    if not pw or not ph:
        return None

    raw_words.sort(key=lambda w: (w[5], w[6], w[7]))
    words: "list[Word]" = []
    lines: "list[list[str]]" = []
    current_line_key = None
    for x0, y0, x1, y1, text, block, line, _word_no in raw_words:
        text = text.strip()
        if not text:
            continue
        if (block, line) != current_line_key:
            current_line_key = (block, line)
            lines.append([])
        lines[-1].append(text)
        words.append(
            Word(
                text=text,
                confidence=100.0,  # exact text layer, not recognized
                x=x0 / pw,
                y=y0 / ph,
                w=(x1 - x0) / pw,
                h=(y1 - y0) / ph,
                line_id=len(lines) - 1,
                seq=len(words),
            )
        )
    if len(words) < MIN_TEXT_LAYER_WORDS:
        return None
    full_text = "\n".join(" ".join(line) for line in lines)
    return PageOcrResult(text=full_text, words=words, mean_confidence=100.0)


def extract_page(raw: bytes, index: int) -> "tuple[np.ndarray, PageOcrResult | None]":
    """Returns (display image BGR, result). result=None means: run OCR on
    the returned image (rendered at higher resolution for that purpose)."""
    doc = open_pdf(raw)
    try:
        page = doc[index]
        result = _result_from_text_layer(page)
        image = _render(page, DISPLAY_TARGET_PX if result else OCR_TARGET_PX)
        return image, result
    finally:
        doc.close()
