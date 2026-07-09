"""BookBites — turn photos of book pages into a searchable ebook.

Run:  uvicorn app.main:app --reload
"""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import export as export_mod
from . import pdf_ingest
from .db import Database
from .ocr import get_engine
from .preprocess import assess_quality, binarize_for_ocr, preprocess_page

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
EXPORTS_DIR = DATA_DIR / "exports"

app = FastAPI(title="BookBites")
db = Database(DATA_DIR / "bookocr.sqlite3")
ocr_engine = get_engine("tesseract")
# OCR is CPU-bound; a small pool keeps the API responsive during bulk uploads.
executor = ThreadPoolExecutor(max_workers=2)


# -- processing pipeline ------------------------------------------------------

def _ocr_with_retry(image, lang: str):
    """Binarized pass first; if confidence is poor (glossy paper, scans with
    grayscale artwork), retry on plain grayscale and keep the better result."""
    result = ocr_engine.recognize(binarize_for_ocr(image), lang=lang)
    if result.mean_confidence < 60:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        retry = ocr_engine.recognize(gray, lang=lang)
        if retry.mean_confidence > result.mean_confidence:
            result = retry
    return result


def _save_page(page_id: int, book_id: int, image, result, blur_score, quality_ok):
    page_dir = IMAGES_DIR / str(book_id)
    page_dir.mkdir(parents=True, exist_ok=True)
    image_path = page_dir / f"{page_id}.png"
    cv2.imwrite(str(image_path), image)
    h, w = image.shape[:2]
    db.set_page_result(
        page_id, str(image_path), w, h, result,
        blur_score=blur_score, quality_ok=quality_ok,
    )


def process_page(page_id: int, book_id: int, lang: str, raw_bytes: bytes) -> None:
    """Photo upload: full preprocessing (crop/warp/deskew/shadows) + OCR."""
    db.set_page_processing(page_id)
    try:
        image, quality = preprocess_page(raw_bytes)
        result = _ocr_with_retry(image, lang)
        _save_page(page_id, book_id, image, result, quality.blur_score, quality.ok)
    except Exception as exc:  # per-page isolation: one bad photo can't sink the book
        db.set_page_error(page_id, str(exc))


def process_pdf_page(page_id: int, book_id: int, lang: str, raw: bytes, index: int) -> None:
    """PDF upload: use the embedded text layer when present (exact text and
    boxes, no OCR); otherwise OCR the rendered page. Rendered pages are
    already flat, so photo preprocessing (warp/deskew) is skipped."""
    db.set_page_processing(page_id)
    try:
        image, result = pdf_ingest.extract_page(raw, index)
        if result is not None:
            _save_page(page_id, book_id, image, result, blur_score=1000.0, quality_ok=True)
        else:
            quality = assess_quality(image)
            ocr_result = _ocr_with_retry(image, lang)
            _save_page(page_id, book_id, image, ocr_result, quality.blur_score, quality.ok)
    except Exception as exc:
        db.set_page_error(page_id, str(exc))


# -- books --------------------------------------------------------------------

@app.post("/api/books")
def create_book(title: str = Form(...), lang: str = Form("eng")):
    book_id = db.create_book(title.strip() or "Untitled", lang)
    return {"id": book_id}


@app.get("/api/books")
def list_books():
    return db.list_books()


@app.get("/api/books/{book_id}")
def get_book(book_id: int):
    book = db.get_book(book_id)
    if not book:
        raise HTTPException(404, "Book not found")
    book["pages"] = db.list_pages(book_id)
    return book


@app.delete("/api/books/{book_id}")
def delete_book(book_id: int):
    db.delete_book(book_id)
    shutil.rmtree(IMAGES_DIR / str(book_id), ignore_errors=True)
    return {"ok": True}


# -- pages ----------------------------------------------------------------------

@app.post("/api/books/{book_id}/pages")
async def upload_pages(book_id: int, files: "list[UploadFile]" = File(...)):
    """Accepts page photos and/or PDFs (each PDF expands to one page per
    PDF page). Files that can't be handled are reported, not fatal."""
    book = db.get_book(book_id)
    if not book:
        raise HTTPException(404, "Book not found")
    accepted, rejected = [], []
    for file in files:
        raw = await file.read()
        if not raw:
            rejected.append({"filename": file.filename, "error": "Empty file"})
            continue
        is_pdf = raw[:5] == b"%PDF-" or (file.filename or "").lower().endswith(".pdf")
        if is_pdf:
            try:
                count = pdf_ingest.page_count(raw)
            except ValueError as exc:
                rejected.append({"filename": file.filename, "error": str(exc)})
                continue
            for index in range(count):
                page_id, page_number = db.add_page(book_id)
                executor.submit(
                    process_pdf_page, page_id, book_id, book["lang"], raw, index
                )
                accepted.append({"page_number": page_number, "filename": file.filename})
        else:
            page_id, page_number = db.add_page(book_id)
            executor.submit(process_page, page_id, book_id, book["lang"], raw)
            accepted.append({"page_number": page_number, "filename": file.filename})
    return {"accepted": accepted, "rejected": rejected}


@app.delete("/api/books/{book_id}/pages/{page_number}")
def delete_page(book_id: int, page_number: int):
    if not db.get_book(book_id):
        raise HTTPException(404, "Book not found")
    image_path = db.delete_page(book_id, page_number)
    if image_path is None:
        raise HTTPException(404, "Page not found")
    Path(image_path).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/books/{book_id}/pages/{page_number}/image")
def page_image(book_id: int, page_number: int):
    page = db.get_page(book_id, page_number)
    if not page or not page["image_path"]:
        raise HTTPException(404, "Page image not available")
    return FileResponse(page["image_path"], media_type="image/png")


@app.get("/api/books/{book_id}/pages/{page_number}/text")
def page_text(book_id: int, page_number: int):
    page = db.get_page(book_id, page_number)
    if not page:
        raise HTTPException(404, "Page not found")
    return {
        "page_number": page_number,
        "status": page["status"],
        "text": page["text"],
        "mean_confidence": page["mean_confidence"],
    }


# -- search ---------------------------------------------------------------------

@app.get("/api/books/{book_id}/search")
def search(book_id: int, q: str):
    if not db.get_book(book_id):
        raise HTTPException(404, "Book not found")
    matches = db.search(book_id, q)
    return {"query": q, "total": len(matches), "matches": matches}


# -- export -----------------------------------------------------------------------

@app.get("/api/books/{book_id}/export/pdf")
def export_pdf(book_id: int):
    book = db.get_book(book_id)
    if not book:
        raise HTTPException(404, "Book not found")
    pages = [
        db.get_page(book_id, p["page_number"])
        for p in db.list_pages(book_id)
        if p["status"] == "done"
    ]
    if not pages:
        return JSONResponse({"error": "No processed pages to export"}, status_code=400)
    out = EXPORTS_DIR / f"book-{book_id}.pdf"
    export_mod.build_searchable_pdf(pages, book["lang"], out)
    safe_title = "".join(c for c in book["title"] if c.isalnum() or c in " -_") or "book"
    return FileResponse(out, media_type="application/pdf", filename=f"{safe_title}.pdf")


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
