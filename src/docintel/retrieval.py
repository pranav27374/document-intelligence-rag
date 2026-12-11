"""Hybrid retrieval using SQLite FTS5 and optional dense vector similarity."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict

from docintel.db import Database
from docintel.semantic import SentenceTransformerEncoder

TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


class HybridRetriever:
    """Retrieve evidence with reciprocal-rank fusion across lexical and dense search."""

    def __init__(self, database: Database, encoder: SentenceTransformerEncoder | None = None):
        self.database = database
        self.encoder = encoder

    def retrieve(self, question: str, top_k: int = 5, document_ids: list[int] | None = None) -> tuple[list[dict], str]:
        terms = TOKEN_RE.findall(question.lower())
        if not terms:
            return [], "none"
        keyword_hits = self.database.search_keyword(" ".join(terms), max(top_k * 4, top_k), document_ids)
        ranked: dict[int, dict] = {}
        scores: defaultdict[int, float] = defaultdict(float)
        rrf_constant = 60

        for rank, hit in enumerate(keyword_hits, start=1):
            key = int(hit["chunk_id"])
            ranked[key] = hit
            scores[key] += 1.0 / (rrf_constant + rank)

        retrieval_mode = "keyword"
        if self.encoder:
            all_chunks = self.database.all_chunks(document_ids)
            vectors_exist = all(row.get("embedding") for row in all_chunks)
            if all_chunks and vectors_exist:
                query_vector = self.encoder.encode([question])[0]
                dense = []
                for row in all_chunks:
                    try:
                        vector = json.loads(row["embedding"])
                    except (TypeError, json.JSONDecodeError):
                        continue
                    dense.append((_cosine_similarity(query_vector, vector), row))
                dense.sort(key=lambda item: item[0], reverse=True)
                for rank, (similarity, row) in enumerate(dense[: max(top_k * 4, top_k)], start=1):
                    key = int(row["chunk_id"])
                    ranked[key] = row
                    scores[key] += 1.0 / (rrf_constant + rank)
                    row["semantic_score"] = round(float(similarity), 4)
                retrieval_mode = "hybrid"

        results = []
        for key, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]:
            item = dict(ranked[key])
            item["retrieval_score"] = round(score, 6)
            results.append(item)
        return results, retrieval_mode
