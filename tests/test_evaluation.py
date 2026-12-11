from pathlib import Path

from docintel.config import Settings
from docintel.evaluation import evaluate_retrieval
from docintel.service import DocumentService


def test_evaluation_reports_retrieval_metrics(tmp_path: Path):
    service = DocumentService(Settings(database_path=tmp_path / "eval.sqlite3"))
    source = "The annual leave allowance is eighteen days. Remote employees can work from home twice weekly."
    service.add_document("policy.txt", source.encode())
    cases = [{
        "id": "leave",
        "question": "How much annual leave is available?",
        "relevant_phrases": ["eighteen days"],
    }]
    report = evaluate_retrieval(service, cases, top_k=3)
    assert report["metrics"]["hit_rate"] == 1.0
    assert report["metrics"]["recall_at_k"] == 1.0
    assert report["metrics"]["mrr"] > 0
