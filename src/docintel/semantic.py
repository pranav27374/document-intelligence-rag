"""Optional sentence-transformers embeddings used by the dense retrieval branch."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class SentenceTransformerEncoder:
    """Lazy wrapper so the base installation does not download or require a model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Semantic retrieval requires the optional dependencies. "
                    "Install with: pip install -e '.[semantic]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
