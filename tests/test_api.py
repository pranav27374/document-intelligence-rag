from fastapi.testclient import TestClient

from docintel.api import app, provider
from docintel.config import Settings, get_settings


def test_text_ingestion_query_and_delete(tmp_path):
    provider.service = None
    settings = Settings(database_path=tmp_path / "api.sqlite3", chunk_size=300, chunk_overlap=30)
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)
    try:
        created = client.post("/documents/text", json={
            "filename": "policy.txt",
            "text": "Employees may work remotely up to two days per week with manager approval.",
        })
        assert created.status_code == 201
        document_id = created.json()["id"]

        answer = client.post("/query", json={"question": "How often can employees work remotely?"})
        assert answer.status_code == 200
        assert answer.json()["citations"][0]["document_id"] == document_id

        deleted = client.delete(f"/documents/{document_id}")
        assert deleted.status_code == 200
        assert client.get(f"/documents/{document_id}").status_code == 404
    finally:
        app.dependency_overrides.clear()
        provider.service = None
