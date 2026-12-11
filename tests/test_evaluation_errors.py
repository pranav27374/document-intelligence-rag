import json

import pytest

from docintel.config import Settings
from docintel.evaluation import evaluate_retrieval, load_cases
from docintel.service import DocumentService


def test_evaluation_rejects_empty_dataset(tmp_path):
    service = DocumentService(Settings(database_path=tmp_path / "empty.sqlite3"))
    with pytest.raises(ValueError, match="dataset is empty"):
        evaluate_retrieval(service, [])


def test_evaluation_rejects_case_without_relevant_phrases(tmp_path):
    service = DocumentService(Settings(database_path=tmp_path / "no-phrases.sqlite3"))
    with pytest.raises(ValueError, match="must include relevant_phrases"):
        evaluate_retrieval(service, [{"id": "missing", "question": "A question", "relevant_phrases": []}])


def test_evaluation_rejects_phrase_not_in_corpus(tmp_path):
    service = DocumentService(Settings(database_path=tmp_path / "not-found.sqlite3"))
    service.add_document("policy.txt", b"A policy exists but not the requested phrase.")
    case = {"id": "absent", "question": "Question?", "relevant_phrases": ["phrase absent"]}
    with pytest.raises(ValueError, match="no relevant chunk"):
        evaluate_retrieval(service, [case])


def test_load_cases_reports_invalid_json_line(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"id": "valid"}) + "\n{bad json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON on line 2"):
        load_cases(path)
