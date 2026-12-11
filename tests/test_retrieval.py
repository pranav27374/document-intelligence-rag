from pathlib import Path

from docintel.chunking import chunk_text
from docintel.db import Database
from docintel.retrieval import HybridRetriever


def test_keyword_retrieval_returns_matching_source(tmp_path: Path):
    database = Database(tmp_path / "test.sqlite3")
    database.initialize()
    text = "Employees receive eighteen days of annual leave. Remote work requires manager approval."
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    database.insert_document("policy.txt", "abc123", text, chunks)

    results, mode = HybridRetriever(database).retrieve("annual leave", top_k=3)
    assert mode == "keyword"
    assert results
    assert "annual leave" in results[0]["text"].lower()
    assert results[0]["filename"] == "policy.txt"


def test_document_filter_is_applied(tmp_path: Path):
    database = Database(tmp_path / "test.sqlite3")
    database.initialize()
    first = "Annual leave is eighteen days."
    second = "Annual leave is twenty days."
    database.insert_document("one.txt", "hash-one", first, chunk_text(first))
    second_id, _ = database.insert_document("two.txt", "hash-two", second, chunk_text(second))

    results = database.search_keyword("annual leave", 5, [second_id])
    assert results
    assert {item["document_id"] for item in results} == {second_id}
