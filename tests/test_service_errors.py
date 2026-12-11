import asyncio

import httpx

from docintel.config import Settings
from docintel.service import DocumentService


class FakeLLM:
    enabled = True

    def __init__(self, behaviour):
        self.behaviour = behaviour

    async def answer(self, question, sources):
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        assert question == "How many days of leave?"
        assert sources and sources[0]["citation_id"] == "S1"
        return self.behaviour


def make_service(tmp_path):
    service = DocumentService(Settings(database_path=tmp_path / "service-errors.sqlite3"))
    service.add_document("leave.txt", b"The annual leave allowance is 18 days.")
    return service


def test_query_without_matching_evidence_returns_no_citations(tmp_path):
    service = make_service(tmp_path)
    result = asyncio.run(service.query("astronomy telescope galaxies", top_k=3))
    assert result["citations"] == []
    assert result["llm_used"] is False
    assert result["retrieval_mode"] == "keyword"


def test_query_uses_llm_answer_when_provider_succeeds(tmp_path):
    service = make_service(tmp_path)
    service.llm = FakeLLM("Employees receive 18 days [S1].")
    result = asyncio.run(service.query("How many days of leave?", top_k=3))
    assert result["answer"] == "Employees receive 18 days [S1]."
    assert result["llm_used"] is True
    assert result["citations"][0]["filename"] == "leave.txt"


def test_query_falls_back_safely_on_transport_error(tmp_path):
    service = make_service(tmp_path)
    service.llm = FakeLLM(httpx.ConnectError("connection refused"))
    result = asyncio.run(service.query("How many days of leave?", top_k=3))
    assert "request failed" in result["answer"]
    assert result["llm_used"] is False
    assert "connection refused" in result["llm_error"]


def test_query_reports_invalid_llm_response_without_claiming_success(tmp_path):
    service = make_service(tmp_path)
    service.llm = FakeLLM(RuntimeError("invalid provider response"))
    result = asyncio.run(service.query("How many days of leave?", top_k=3))
    assert "could not produce an answer" in result["answer"]
    assert result["llm_used"] is False
    assert result["llm_error"] == "invalid provider response"
