from pathlib import Path

from docintel.chunking import chunk_text
from docintel.db import Database


def test_keyword_search_uses_python_fallback_when_fts_is_unavailable(tmp_path: Path):
    database = Database(tmp_path / "fallback.sqlite3")
    database.initialize()
    text = "Employees receive eighteen days of annual leave."
    database.insert_document("policy.txt", "fallback-hash", text, chunk_text(text))
    with database.connect() as connection:
        connection.execute("DROP TABLE chunks_fts")

    results = database.search_keyword("annual leave", limit=5)
    assert len(results) == 1
    assert "annual leave" in results[0]["text"].lower()


def test_insert_document_persists_optional_embeddings(tmp_path: Path):
    database = Database(tmp_path / "embeddings.sqlite3")
    database.initialize()
    text = "A short document with semantic representation."
    chunks = chunk_text(text)
    document_id, already_existed = database.insert_document(
        "semantic.txt", "embedding-hash", text, chunks, embeddings=[[0.6, 0.8]]
    )
    assert already_existed is False
    rows = database.all_chunks([document_id])
    assert len(rows) == 1
    assert rows[0]["embedding"] == "[0.6,0.8]"


def test_delete_nonexistent_document_returns_false(tmp_path: Path):
    database = Database(tmp_path / "delete.sqlite3")
    database.initialize()
    assert database.delete_document(404) is False
