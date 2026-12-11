import asyncio
from pathlib import Path

from docintel.config import Settings
from docintel.service import DocumentService


def test_add_document_and_query_without_llm(tmp_path: Path):
    settings = Settings(database_path=tmp_path / "service.sqlite3", chunk_size=300, chunk_overlap=30)
    service = DocumentService(settings)
    text = "The annual learning allowance is INR 20,000 per financial year."
    added = service.add_document("benefits.txt", text.encode())
    assert added["filename"] == "benefits.txt"
    assert added["chunk_count"] == 1
    response = asyncio.run(service.query("What is the learning allowance?", top_k=3))
    assert response["citations"]
    assert response["citations"][0]["filename"] == "benefits.txt"
    assert response["llm_used"] is False


def test_duplicate_content_is_not_indexed_twice(tmp_path: Path):
    service = DocumentService(Settings(database_path=tmp_path / "duplicate.sqlite3"))
    data = b"A stable sample document for duplicate detection."
    first = service.add_document("first.txt", data)
    second = service.add_document("renamed.txt", data)
    assert first["id"] == second["id"]
    assert second["already_existed"] is True
    assert len(service.list_documents()) == 1
