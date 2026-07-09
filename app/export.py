"""Export a book as a searchable PDF (page image + invisible text layer).

Uses Tesseract's built-in PDF renderer per page (image with an invisible,
selectable/searchable text layer) and merges pages with pypdf.
"""

import io
from pathlib import Path

import pytesseract
from PIL import Image
from pypdf import PdfReader, PdfWriter


def build_searchable_pdf(pages: "list[dict]", lang: str, out_path: Path) -> Path:
    """pages: rows from db with image_path set, ordered by page_number."""
    writer = PdfWriter()
    for page in pages:
        image = Image.open(page["image_path"])
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(
            image, lang=lang, extension="pdf"
        )
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for p in reader.pages:
            writer.add_page(p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        writer.write(f)
    return out_path
