"""Lightweight retrieval evaluation against hand-labelled relevant phrases."""

from __future__ import annotations

import json
from pathlib import Path

from docintel.service import DocumentService


def evaluate_retrieval(service: DocumentService, cases: list[dict], top_k: int = 5) -> dict:
    """Compute hit rate, precision@k, recall@k, and MRR for a small labelled set.

    A result is relevant when its chunk contains one or more case-specific
    relevant_phrases. This transparent phrase-based check is useful for smoke
    evaluation; serious evaluation should use manually judged relevance labels.
    """
    if not cases:
        raise ValueError("The evaluation dataset is empty.")
    totals = {"hit_rate": 0.0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    rows = []
    for case in cases:
        phrases = [phrase.lower() for phrase in case["relevant_phrases"] if phrase.strip()]
        if not phrases:
            raise ValueError(f"Case {case.get('id', '?')} must include relevant_phrases.")
        all_chunks = service.database.all_chunks()
        relevant_ids = {
            int(chunk["chunk_id"])
            for chunk in all_chunks
            if any(phrase in chunk["text"].lower() for phrase in phrases)
        }
        if not relevant_ids:
            raise ValueError(
                f"Case {case.get('id', '?')} has no relevant chunk in the indexed corpus. "
                "Check that the matching document is uploaded and the phrases are exact."
            )
        results, mode = service.retriever.retrieve(case["question"], top_k)
        relevant_flags = [int(hit["chunk_id"]) in relevant_ids for hit in results]
        relevant_count = sum(relevant_flags)
        hit = 1.0 if relevant_count else 0.0
        precision = relevant_count / top_k
        recall = relevant_count / len(relevant_ids)
        reciprocal_rank = next((1.0 / index for index, flag in enumerate(relevant_flags, 1) if flag), 0.0)
        values = {
            "hit_rate": hit,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "mrr": reciprocal_rank,
        }
        for key, value in values.items():
            totals[key] += value
        rows.append({"id": case.get("id"), "question": case["question"], "retrieval_mode": mode, "retrieved": len(results), **values})
    count = len(cases)
    return {"cases": count, "top_k": top_k, "metrics": {key: round(value / count, 4) for key, value in totals.items()}, "results": rows}


def load_cases(path: Path | str) -> list[dict]:
    cases = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return cases
