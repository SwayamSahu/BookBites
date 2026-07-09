# BookBites

Turn photos of book pages — or a whole **PDF** — into a **searchable ebook**.
Photos are automatically cleaned up (crop, perspective correction, deskew,
shadow removal) and OCR'd with word-level bounding boxes. PDFs convert in one
click: pages with an embedded text layer are converted **exactly** (no OCR,
perfect text and coordinates), while scanned/image-only pages go through the
OCR pipeline — decided per page, so mixed PDFs get the best of both. The
result is a book you can read in the browser, where searching any word,
phrase, or sentence highlights the matches **directly on the page image**.
Export as a searchable PDF whose invisible text layer works with any PDF
reader's Ctrl+F.

100% free and open-source stack: FastAPI, OpenCV, Tesseract, SQLite FTS5,
vanilla JS frontend.

## Run

```bash
# prerequisite: tesseract (brew install tesseract). Extra languages:
# brew install tesseract-lang
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Open http://localhost:8000 — create a book, add page photos, search.

## How it works

```
photo upload
  → preprocess (app/preprocess.py): page detection, perspective warp,
    deskew, illumination normalization, blur/quality scoring
  → OCR (app/ocr.py): pluggable engine interface; Tesseract default.
    Output: plain text + per-word normalized (0–1) bounding boxes.
    Low-confidence pages are automatically retried on the grayscale image.
  → store (app/db.py): SQLite + FTS5 index; word boxes as JSON per page
  → search: FTS5 finds candidate pages, then the exact phrase is located
    in the page's word sequence → the API returns per-word boxes
  → frontend (static/): overlays highlight divs on the page image using
    the normalized boxes, so highlights survive any display size
  → export (app/export.py): searchable PDF (image + invisible text layer)
```

Pages are processed in a background worker pool; the UI polls progress and
flags blurry photos worth retaking.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/books` | create book (`title`, `lang`) |
| `POST /api/books/{id}/pages` | upload photos and/or PDFs (multipart, multiple; PDFs expand to one page per PDF page) |
| `GET /api/books/{id}` | book + per-page status/confidence |
| `GET /api/books/{id}/pages/{n}/image` | processed page image |
| `DELETE /api/books/{id}/pages/{n}` | delete a page (later pages renumber down) |
| `GET /api/books/{id}/search?q=` | phrase search → snippets + word boxes |
| `GET /api/books/{id}/export/pdf` | searchable PDF download |

## Roadmap (from the project plan)

- Surya/PaddleOCR engine for photos Tesseract struggles with (the
  `OcrEngine` interface in `app/ocr.py` is where it plugs in)
- Book-spread splitting and curved-page dewarping
- Proofreading UI for low-confidence words
- Guided camera capture with live edge detection
- EPUB export; PostgreSQL + Meilisearch when scale demands it
