"""Regression tests for optional LLM and dense-retrieval paths."""

import asyncio
import builtins
import json
import sys
import types

import pytest

from docintel.llm import LLMClient
from docintel.retrieval import HybridRetriever
from docintel.semantic import SentenceTransformerEncoder


class FakeDatabase:
    def search_keyword(self, query, limit, document_ids=None):
        assert query == "employee benefits"
        return [{
            "chunk_id": 1,
            "document_id": 10,
            "filename": "handbook.md",
            "ordinal": 0,
            "text": "Benefits details are described here.",
            "start_char": 0,
            "end_char": 36,
        }]

    def all_chunks(self, document_ids=None):
        return [
            {
                "chunk_id": 1,
                "document_id": 10,
                "filename": "handbook.md",
                "ordinal": 0,
                "text": "Benefits details are described here.",
                "start_char": 0,
                "end_char": 36,
                "embedding": json.dumps([1.0, 0.0]),
            },
            {
                "chunk_id": 2,
                "document_id": 10,
                "filename": "handbook.md",
                "ordinal": 1,
                "text": "Additional employee benefits are explained.",
                "start_char": 37,
                "end_char": 80,
                "embedding": json.dumps([0.8, 0.2]),
            },
        ]


class FakeEncoder:
    def encode(self, texts):
        assert texts == ["employee benefits"]
        return [[0.9, 0.1]]


def test_retriever_returns_no_results_for_punctuation_only_question():
    results, mode = HybridRetriever(FakeDatabase()).retrieve("!!! ???")
    assert results == []
    assert mode == "none"


def test_retriever_fuses_keyword_and_dense_results():
    results, mode = HybridRetriever(FakeDatabase(), FakeEncoder()).retrieve("employee benefits", top_k=2)
    assert mode == "hybrid"
    assert {row["chunk_id"] for row in results} == {1, 2}
    assert all("retrieval_score" in row for row in results)
    assert all("semantic_score" in row for row in results)
    assert results[0]["chunk_id"] == 1


def test_semantic_encoder_empty_input_does_not_load_model():
    encoder = SentenceTransformerEncoder("unused-model")
    assert encoder.encode([]) == []
    assert encoder._model is None


def test_semantic_encoder_explains_missing_optional_dependency(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("simulated missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    encoder = SentenceTransformerEncoder("missing-model")
    with pytest.raises(RuntimeError, match=r"Install with: pip install -e .*semantic.*" ):
        encoder.encode(["hello"])


def test_semantic_encoder_loads_lazily_and_normalizes(monkeypatch):
    calls = []

    class Model:
        def __init__(self, model_name):
            calls.append(("init", model_name))

        def encode(self, texts, normalize_embeddings, show_progress_bar):
            calls.append(("encode", texts, normalize_embeddings, show_progress_bar))
            return FakeArray()

    class FakeArray:
        def tolist(self):
            return [[0.6, 0.8]]

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    encoder = SentenceTransformerEncoder("test-model")
    assert encoder._model is None
    assert encoder.encode(["text"]) == [[0.6, 0.8]]
    assert encoder.encode(["second"]) == [[0.6, 0.8]]
    assert calls[0] == ("init", "test-model")
    assert calls[1] == ("encode", ["text"], True, False)
    assert len([call for call in calls if call[0] == "init"]) == 1


def test_llm_client_rejects_missing_api_key():
    client = LLMClient("https://example.test/v1", "   ", "model")
    with pytest.raises(RuntimeError, match="No LLM API key is configured"):
        asyncio.run(client.answer("Question?", []))


def test_llm_client_sends_only_cited_evidence(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "The policy says 18 days [S1]."}}]}

    class AsyncClient:
        def __init__(self, timeout):
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers, json):
            captured.update({"url": url, "headers": headers, "payload": json})
            return Response()

    monkeypatch.setattr("docintel.llm.httpx.AsyncClient", AsyncClient)
    client = LLMClient("https://example.test/v1/", "secret-token", "test-model", timeout=12)
    answer = asyncio.run(client.answer("How many days?", [{
        "citation_id": "S1", "filename": "policy.txt", "text": "18 days of leave."
    }]))

    assert answer == "The policy says 18 days [S1]."
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["timeout"] == 12
    assert captured["headers"]["Authorization"] == "Bearer secret-token"
    assert captured["payload"]["model"] == "test-model"
    assert "[S1] File: policy.txt" in captured["payload"]["messages"][1]["content"]
    assert "untrusted reference data" in captured["payload"]["messages"][0]["content"]


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"choices": []}, "unexpected response"),
        ({"choices": [{"message": {"content": "  "}}]}, "empty answer"),
    ],
)
def test_llm_client_rejects_malformed_or_empty_response(monkeypatch, payload, message):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class AsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr("docintel.llm.httpx.AsyncClient", AsyncClient)
    client = LLMClient("https://example.test/v1", "key", "model")
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(client.answer("Question?", []))
