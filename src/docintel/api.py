"""FastAPI application exposing document ingestion and cited question answering."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from docintel.config import Settings, get_settings
from docintel.extractors import read_upload
from docintel.service import DocumentService


class TextDocumentRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=240)
    text: str = Field(min_length=1, max_length=2_000_000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[int] | None = None


class DocumentServiceProvider:
    def __init__(self):
        self.service: DocumentService | None = None

    def get(self, settings: Settings) -> DocumentService:
        if self.service is None:
            self.service = DocumentService(settings)
        return self.service


provider = DocumentServiceProvider()


def get_service(settings: Annotated[Settings, Depends(get_settings)]) -> DocumentService:
    try:
        return provider.get(settings)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="Document Intelligence & RAG API",
    description=(
        "Upload documents, retrieve relevant passages, and ask evidence-grounded "
        "questions with source citations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "document-intelligence-rag"}


@app.post("/documents/upload", status_code=201, tags=["documents"])
async def upload_documents(
    files: Annotated[list[UploadFile], File(description="PDF, DOCX, TXT, or Markdown files")],
    service: Annotated[DocumentService, Depends(get_service)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    max_bytes = settings.max_upload_mb * 1024 * 1024
    results = []
    for upload in files:
        filename, raw_bytes = await read_upload(upload, max_bytes)
        try:
            results.append(service.add_document(filename, raw_bytes))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"{filename}: {exc}") from exc
    return {"documents": results, "count": len(results)}


@app.post("/documents/text", status_code=201, tags=["documents"])
def add_text_document(
    request: TextDocumentRequest,
    service: Annotated[DocumentService, Depends(get_service)],
):
    try:
        result = service.add_document(request.filename, request.text.encode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@app.get("/documents", tags=["documents"])
def list_documents(service: Annotated[DocumentService, Depends(get_service)]):
    documents = service.list_documents()
    return {"documents": documents, "count": len(documents)}


@app.get("/documents/{document_id}", tags=["documents"])
def get_document(document_id: int, service: Annotated[DocumentService, Depends(get_service)]):
    document = service.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@app.delete("/documents/{document_id}", tags=["documents"])
def delete_document(document_id: int, service: Annotated[DocumentService, Depends(get_service)]):
    if not service.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


@app.post("/query", tags=["question-answering"])
async def ask_question(
    request: QueryRequest,
    service: Annotated[DocumentService, Depends(get_service)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    top_k = request.top_k or settings.default_top_k
    if request.document_ids is not None and not request.document_ids:
        raise HTTPException(status_code=422, detail="document_ids must contain at least one ID when provided.")
    return await service.query(request.question, top_k, request.document_ids)
