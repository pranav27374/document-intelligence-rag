"""Application services for ingestion, indexing, retrieval, and answering."""

from __future__ import annotations

import hashlib
import logging

import httpx

from docintel.chunking import chunk_text
from docintel.config import Settings
from docintel.db import Database
from docintel.extractors import extract_text
from docintel.llm import LLMClient
from docintel.retrieval import HybridRetriever
from docintel.semantic import SentenceTransformerEncoder

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(self, settings: Settings, database: Database | None = None):
        self.settings = settings
        self.database = database or Database(settings.database_path)
        self.database.initialize()
        self.encoder = SentenceTransformerEncoder(settings.embedding_model) if settings.enable_semantic else None
        self.retriever = HybridRetriever(self.database, self.encoder)
        self.llm = LLMClient(
            settings.llm_base_url,
            settings.llm_api_key,
            settings.llm_model,
            settings.llm_timeout_seconds,
        )

    def add_document(self, filename: str, raw_bytes: bytes) -> dict:
        text = extract_text(filename, raw_bytes)
        chunks = chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError("The document did not produce any searchable text chunks.")
        digest = hashlib.sha256(raw_bytes).hexdigest()
        embeddings = self.encoder.encode([chunk.text for chunk in chunks]) if self.encoder else None
        document_id, existed = self.database.insert_document(filename, digest, text, chunks, embeddings)
        document = self.database.get_document(document_id)
        return {**document, "already_existed": existed}

    def list_documents(self) -> list[dict]:
        return self.database.list_documents()

    def get_document(self, document_id: int) -> dict | None:
        return self.database.get_document(document_id)

    def delete_document(self, document_id: int) -> bool:
        return self.database.delete_document(document_id)

    async def query(self, question: str, top_k: int, document_ids: list[int] | None = None) -> dict:
        chunks, retrieval_mode = self.retriever.retrieve(question, top_k, document_ids)
        if not chunks:
            return {
                "answer": "I could not find relevant evidence in the uploaded documents.",
                "citations": [],
                "retrieval_mode": retrieval_mode,
                "llm_used": False,
            }

        sources = []
        for index, chunk in enumerate(chunks, start=1):
            sources.append({
                "citation_id": f"S{index}",
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "chunk_id": chunk["chunk_id"],
                "chunk_index": chunk["ordinal"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "text": chunk["text"],
                "retrieval_score": chunk.get("retrieval_score"),
                "semantic_score": chunk.get("semantic_score"),
            })

        if self.llm.enabled:
            try:
                answer = await self.llm.answer(question, sources)
                llm_used = True
            except httpx.HTTPError as exc:
                logger.exception("LLM request failed; returning retrieved evidence instead.")
                answer = (
                    "The language-model request failed, so no generated answer is shown. "
                    "Review the cited evidence below or check the LLM configuration."
                )
                llm_used = False
                llm_error = str(exc)
            except RuntimeError as exc:
                logger.exception("LLM configuration or response error.")
                answer = f"The language model could not produce an answer: {exc}"
                llm_used = False
                llm_error = str(exc)
        else:
            answer = (
                "No language model is configured. The passages below are the highest-ranked "
                "evidence for your question; use the source citations to inspect the original text."
            )
            llm_used = False

        result = {
            "answer": answer,
            "citations": sources,
            "retrieval_mode": retrieval_mode,
            "llm_used": llm_used,
        }
        if "llm_error" in locals():
            result["llm_error"] = llm_error
        return result

