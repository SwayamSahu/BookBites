"""SQLite storage: books, pages, word boxes, and an FTS5 full-text index.

FTS5 ranks candidate pages quickly; exact phrase spans are then resolved
against the stored word sequence so highlights map to bounding boxes.
Swappable for PostgreSQL + Meilisearch later without touching the API layer.
"""

import json
import sqlite3
import threading
from pathlib import Path

from .ocr import PageOcrResult, Word, normalize_token

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    lang TEXT NOT NULL DEFAULT 'eng',
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS pages (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',  -- pending|processing|done|error
    error TEXT,
    image_path TEXT,
    width INTEGER,
    height INTEGER,
    text TEXT DEFAULT '',
    mean_confidence REAL DEFAULT 0,
    blur_score REAL DEFAULT 0,
    quality_ok INTEGER DEFAULT 1,
    words_json TEXT DEFAULT '[]',
    UNIQUE(book_id, page_number)
);
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
    text, content='pages', content_rowid='id', tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS pages_fts_insert AFTER INSERT ON pages BEGIN
    INSERT INTO pages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS pages_fts_update AFTER UPDATE OF text ON pages BEGIN
    INSERT INTO pages_fts(pages_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO pages_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS pages_fts_delete AFTER DELETE ON pages BEGIN
    INSERT INTO pages_fts(pages_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


class Database:
    """Thin SQLite wrapper. A single connection is shared across API and
    OCR-worker threads, so every operation is serialized with a lock —
    SQLite connections are not safe for concurrent multi-thread use."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _read_all(self, sql: str, params: tuple = ()) -> "list[sqlite3.Row]":
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def _read_one(self, sql: str, params: tuple = ()) -> "sqlite3.Row | None":
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    # -- books --------------------------------------------------------------

    def create_book(self, title: str, lang: str = "eng") -> int:
        return self._write(
            "INSERT INTO books (title, lang) VALUES (?, ?)", (title, lang)
        ).lastrowid

    def list_books(self) -> "list[dict]":
        rows = self._read_all(
            """SELECT b.*, COUNT(p.id) AS page_count,
                      SUM(CASE WHEN p.status='done' THEN 1 ELSE 0 END) AS pages_done
               FROM books b LEFT JOIN pages p ON p.book_id = b.id
               GROUP BY b.id ORDER BY b.created_at DESC"""
        )
        return [dict(r) for r in rows]

    def get_book(self, book_id: int) -> "dict | None":
        row = self._read_one("SELECT * FROM books WHERE id = ?", (book_id,))
        return dict(row) if row else None

    def delete_book(self, book_id: int) -> None:
        self._write("DELETE FROM books WHERE id = ?", (book_id,))

    # -- pages --------------------------------------------------------------

    def add_page(self, book_id: int) -> "tuple[int, int]":
        """Returns (page_id, page_number)."""
        with self._lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(page_number), 0) + 1 AS n FROM pages WHERE book_id = ?",
                (book_id,),
            ).fetchone()
            number = row["n"]
            cur = self.conn.execute(
                "INSERT INTO pages (book_id, page_number) VALUES (?, ?)",
                (book_id, number),
            )
            self.conn.commit()
            return cur.lastrowid, number

    def set_page_processing(self, page_id: int) -> None:
        self._write("UPDATE pages SET status='processing' WHERE id = ?", (page_id,))

    def set_page_error(self, page_id: int, error: str) -> None:
        self._write(
            "UPDATE pages SET status='error', error=? WHERE id = ?", (error, page_id)
        )

    def set_page_result(
        self,
        page_id: int,
        image_path: str,
        width: int,
        height: int,
        result: PageOcrResult,
        blur_score: float,
        quality_ok: bool,
    ) -> None:
        words = [w.__dict__ for w in result.words]
        self._write(
            """UPDATE pages SET status='done', image_path=?, width=?, height=?,
               text=?, mean_confidence=?, blur_score=?, quality_ok=?, words_json=?
               WHERE id = ?""",
            (
                image_path, width, height, result.text, result.mean_confidence,
                blur_score, int(quality_ok), json.dumps(words), page_id,
            ),
        )

    def list_pages(self, book_id: int) -> "list[dict]":
        rows = self._read_all(
            """SELECT id, page_number, status, error, width, height,
                      mean_confidence, blur_score, quality_ok
               FROM pages WHERE book_id = ? ORDER BY page_number""",
            (book_id,),
        )
        return [dict(r) for r in rows]

    def get_page(self, book_id: int, page_number: int) -> "dict | None":
        row = self._read_one(
            "SELECT * FROM pages WHERE book_id = ? AND page_number = ?",
            (book_id, page_number),
        )
        return dict(row) if row else None

    def delete_page(self, book_id: int, page_number: int) -> "str | None":
        """Deletes the page and shifts later pages down so numbering stays
        contiguous (page_number is used as the public page identity).
        Returns the deleted page's image_path (caller removes the file)."""
        with self._lock:
            row = self.conn.execute(
                "SELECT id, image_path FROM pages WHERE book_id = ? AND page_number = ?",
                (book_id, page_number),
            ).fetchone()
            if row is None:
                return None
            self.conn.execute("DELETE FROM pages WHERE id = ?", (row["id"],))
            self.conn.execute(
                """UPDATE pages SET page_number = page_number - 1
                   WHERE book_id = ? AND page_number > ?""",
                (book_id, page_number),
            )
            self.conn.commit()
            return row["image_path"]

    # -- search -------------------------------------------------------------

    def search(self, book_id: int, query: str, limit: int = 200) -> "list[dict]":
        """Phrase search. Returns matches with word bounding boxes per page.

        FTS5 narrows to candidate pages; the exact (possibly multi-word)
        phrase is then located in each page's word sequence.
        """
        query_tokens = [t for t in (normalize_token(t) for t in query.split()) if t]
        if not query_tokens:
            return []

        fts_query = " ".join(f'"{t}"' for t in query_tokens)
        try:
            candidates = self._read_all(
                """SELECT p.page_number, p.words_json
                   FROM pages_fts f JOIN pages p ON p.id = f.rowid
                   WHERE p.book_id = ? AND pages_fts MATCH ?
                   ORDER BY p.page_number""",
                (book_id, fts_query),
            )
        except sqlite3.OperationalError:
            candidates = []
        if not candidates:
            # Fallback scan (handles tokens FTS split differently, e.g. don't)
            candidates = self._read_all(
                "SELECT page_number, words_json FROM pages "
                "WHERE book_id = ? AND status='done' ORDER BY page_number",
                (book_id,),
            )

        matches = []
        for row in candidates:
            words = json.loads(row["words_json"])
            tokens = [normalize_token(w["text"]) for w in words]
            n = len(query_tokens)
            for i in range(len(tokens) - n + 1):
                if tokens[i] != query_tokens[0]:
                    continue
                if tokens[i : i + n] == query_tokens:
                    span = words[i : i + n]
                    matches.append(
                        {
                            "page_number": row["page_number"],
                            "snippet": _snippet(words, i, n),
                            "boxes": [
                                {"x": w["x"], "y": w["y"], "w": w["w"], "h": w["h"]}
                                for w in span
                            ],
                        }
                    )
                    if len(matches) >= limit:
                        return matches
        return matches


def _snippet(words: "list[dict]", start: int, length: int, context: int = 6) -> str:
    lo = max(0, start - context)
    hi = min(len(words), start + length + context)
    parts = []
    for j in range(lo, hi):
        text = words[j]["text"]
        if start <= j < start + length:
            text = f"<mark>{text}</mark>"
        parts.append(text)
    prefix = "… " if lo > 0 else ""
    suffix = " …" if hi < len(words) else ""
    return prefix + " ".join(parts) + suffix
