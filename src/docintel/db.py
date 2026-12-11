"""SQLite persistence for documents, chunks, and optional dense vectors."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    embedding TEXT,
    UNIQUE(document_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def insert_document(self, filename: str, sha256: str, text: str, chunks: list, embeddings: list[list[float] | None] | None = None) -> tuple[int, bool]:
        """Insert a document and its chunks; return (id, already_existed)."""
        with self.connect() as connection:
            existing = connection.execute("SELECT id FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            if existing:
                return int(existing["id"]), True
            cursor = connection.execute(
                "INSERT INTO documents(filename, sha256, text) VALUES (?, ?, ?)",
                (filename, sha256, text),
            )
            document_id = int(cursor.lastrowid)
            for index, chunk in enumerate(chunks):
                embedding = None
                if embeddings and index < len(embeddings) and embeddings[index] is not None:
                    embedding = json.dumps(embeddings[index], separators=(",", ":"))
                chunk_cursor = connection.execute(
                    """INSERT INTO chunks(document_id, ordinal, text, start_char, end_char, embedding)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (document_id, index, chunk.text, chunk.start_char, chunk.end_char, embedding),
                )
                connection.execute(
                    "INSERT INTO chunks_fts(chunk_id, document_id, text) VALUES (?, ?, ?)",
                    (int(chunk_cursor.lastrowid), document_id, chunk.text),
                )
            return document_id, False

    def list_documents(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT d.id, d.filename, d.sha256, d.created_at, COUNT(c.id) AS chunk_count
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC"""
            ).fetchall()
            return [dict(row) for row in rows]

    def get_document(self, document_id: int) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT d.id, d.filename, d.sha256, d.created_at, COUNT(c.id) AS chunk_count
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   WHERE d.id = ? GROUP BY d.id""",
                (document_id,),
            ).fetchone()
            return dict(row) if row else None

    def delete_document(self, document_id: int) -> bool:
        with self.connect() as connection:
            ids = [row[0] for row in connection.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))]
            if not ids:
                exists = connection.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone()
                if not exists:
                    return False
            connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return True

    def search_keyword(self, query: str, limit: int, document_ids: list[int] | None = None) -> list[dict]:
        terms = [term for term in query.split() if term]
        if not terms:
            return []
        fts_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        sql = """SELECT c.id AS chunk_id, c.document_id, d.filename, c.ordinal, c.text,
                        c.start_char, c.end_char, d.sha256, bm25(chunks_fts) AS rank
                 FROM chunks_fts JOIN chunks c ON c.id = CAST(chunks_fts.chunk_id AS INTEGER)
                 JOIN documents d ON d.id = c.document_id
                 WHERE chunks_fts MATCH ?"""
        params: list = [fts_query]
        if document_ids:
            placeholders = ",".join("?" for _ in document_ids)
            sql += f" AND c.document_id IN ({placeholders})"
            params.extend(document_ids)
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        try:
            with self.connect() as connection:
                return [dict(row) for row in connection.execute(sql, params).fetchall()]
        except sqlite3.OperationalError:
            # FTS5 may be unavailable in custom SQLite builds; use a safe token fallback.
            return self._fallback_keyword_search(terms, limit, document_ids)

    def _fallback_keyword_search(self, terms: list[str], limit: int, document_ids: list[int] | None) -> list[dict]:
        sql = """SELECT c.id AS chunk_id, c.document_id, d.filename, c.ordinal, c.text,
                        c.start_char, c.end_char, d.sha256
                 FROM chunks c JOIN documents d ON d.id = c.document_id"""
        params: list = []
        if document_ids:
            sql += " WHERE c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        with self.connect() as connection:
            rows = [dict(row) for row in connection.execute(sql, params).fetchall()]
        for row in rows:
            lowered = row["text"].lower()
            row["rank"] = -sum(lowered.count(term.lower()) for term in terms)
        return sorted((row for row in rows if row["rank"] < 0), key=lambda item: item["rank"])[:limit]

    def all_chunks(self, document_ids: list[int] | None = None) -> list[dict]:
        sql = """SELECT c.id AS chunk_id, c.document_id, d.filename, c.ordinal, c.text,
                        c.start_char, c.end_char, d.sha256, c.embedding
                 FROM chunks c JOIN documents d ON d.id = c.document_id"""
        params: list = []
        if document_ids:
            sql += " WHERE c.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        sql += " ORDER BY c.id"
        with self.connect() as connection:
            return [dict(row) for row in connection.execute(sql, params).fetchall()]

    def save_embeddings(self, chunk_ids: list[int], vectors: list[list[float]]) -> None:
        with self.connect() as connection:
            connection.executemany(
                "UPDATE chunks SET embedding = ? WHERE id = ?",
                [(json.dumps(vector, separators=(",", ":")), chunk_id) for chunk_id, vector in zip(chunk_ids, vectors, strict=False)],
            )
