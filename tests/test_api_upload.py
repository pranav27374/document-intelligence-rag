from fastapi.testclient import TestClient

from docintel.api import app, provider
from docintel.config import Settings, get_settings


def test_upload_list_get_health_and_delete(tmp_path):
    provider.service = None
    settings = Settings(database_path=tmp_path / "upload-api.sqlite3")
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)
    try:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        uploaded = client.post(
            "/documents/upload",
            files=[("files", ("policy.txt", b"Employees receive 18 days of leave.", "text/plain"))],
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["documents"][0]["id"]

        listed = client.get("/documents")
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert listed.json()["documents"][0]["filename"] == "policy.txt"

        fetched = client.get(f"/documents/{document_id}")
        assert fetched.status_code == 200
        assert fetched.json()["id"] == document_id

        removed = client.delete(f"/documents/{document_id}")
        assert removed.status_code == 200
        assert removed.json() == {"deleted": True, "document_id": document_id}
    finally:
        app.dependency_overrides.clear()
        provider.service = None


def test_api_rejects_empty_document_filter_and_unknown_delete(tmp_path):
    provider.service = None
    settings = Settings(database_path=tmp_path / "api-validation.sqlite3")
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)
    try:
        response = client.post("/query", json={"question": "A valid question?", "document_ids": []})
        assert response.status_code == 422
        missing = client.delete("/documents/9999")
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()
        provider.service = None


def test_api_rejects_invalid_text_document_payload(tmp_path):
    provider.service = None
    settings = Settings(database_path=tmp_path / "api-invalid-text.sqlite3")
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)
    try:
        response = client.post("/documents/text", json={"filename": "policy.txt", "text": ""})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
        provider.service = None
