# Document Intelligence & RAG

A local-first document Q&A API. Ingest PDF, DOCX, TXT, or Markdown files, retrieve relevant passages with SQLite FTS5 and optional semantic search, and ask evidence-grounded questions with source-level citations.

**Maintainer:** Pranav Gaikwad  
**Current validation:** 44 automated tests passing; 90% statement coverage measured with `pytest-cov`.

> **Scope:** this repository is a focused, runnable implementation of a single-user/local document Q&A service. It is not presented as a production multi-tenant system. Authentication, tenant isolation, OCR for scanned PDFs, and a hosted frontend are intentionally outside the current scope.

## What it does

- Ingests PDF, DOCX, TXT, and Markdown files, plus plain text through the API.
- Extracts text in memory, hashes original file bytes, and avoids indexing identical uploads twice.
- Splits documents into overlapping, paragraph-aware chunks while preserving source character offsets.
- Stores document metadata, chunks, and a searchable index in SQLite/FTS5.
- Retrieves evidence with BM25-style full-text search. An optional sentence-transformers branch adds dense semantic retrieval; reciprocal-rank fusion combines the two rankings.
- Sends only the retrieved evidence to an optional OpenAI-compatible chat completion endpoint.
- Returns source file names, chunk IDs, and original character offsets so an answer can be inspected.
- Includes a small phrase-labelled retrieval evaluation set and metrics (hit rate, precision@k, recall@k, and MRR).

## Architecture

```mermaid
flowchart TD
    A[PDF / DOCX / TXT / MD] --> B[In-memory text extraction]
    B --> C[Normalization and chunking]
    C --> D[(SQLite documents and chunks)]
    C --> E[Optional sentence-transformer embeddings]
    D --> F[SQLite FTS5 / BM25]
    E --> G[Dense cosine retrieval]
    F --> H[Reciprocal-rank fusion]
    G --> H
    H --> I[Top-k evidence with source offsets]
    I --> J[Optional OpenAI-compatible LLM]
    I --> K[Evidence-only fallback]
    J --> L[Answer with citations]
    K --> L
```

### Engineering decisions

- **Lexical search works out of the box.** The default setup uses SQLite FTS5, so a first run does not require downloading an embedding model or configuring an LLM provider.
- **Semantic search is optional.** Sentence-transformers can be enabled when the local corpus and query types justify the extra model footprint.
- **Rank fusion avoids mixing incomparable raw scores.** Keyword and dense rankings are combined with reciprocal-rank fusion.
- **Answers remain inspectable.** Each returned citation includes its document, chunk identifier, ordinal, and source character offsets.
- **The no-LLM path is explicit.** Without a configured provider, the API returns ranked evidence rather than pretending a generated answer exists.

### Retrieval behaviour

The default installation uses SQLite FTS5 to rank lexical matches. This provides a lightweight, reproducible baseline without downloading a model. To enable the dense branch, install the `semantic` extra and set `DOCINTEL_ENABLE_SEMANTIC=true`. The first semantic model load may download the configured model. Embeddings are stored with chunks and combined with keyword ranks using reciprocal-rank fusion.

The optional language model is configured independently. Without an API key, the service does **not** pretend to generate a synthesized answer: it reports that no LLM is configured and returns the ranked evidence passages. With an LLM configured, the prompt explicitly requires evidence-only answers and citation markers. Prompting is a guardrail, not a mathematical guarantee; validate model behaviour before using it for consequential decisions.

## Quick start

Requires Python 3.10 or newer.

```bash
# Clone the repository and enter the project directory.
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env

# Start the API
uvicorn docintel.api:app --reload
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`. The SQLite database is created at `./data/docintel.sqlite3` by default.

### Load the included sample document

```bash
curl -X POST "http://127.0.0.1:8000/documents/upload" \\
  -F "files=@examples/knowledge_base/employee_handbook.md"
```

### Ask a question

```bash
curl -X POST "http://127.0.0.1:8000/query" \\
  -H "Content-Type: application/json" \\
  -d '{"question":"How many paid annual leave days are provided?","top_k":4}'
```

The response contains `answer`, `citations`, `retrieval_mode`, and `llm_used`. Each citation includes the document ID, filename, chunk ID, chunk ordinal, and character offsets in the extracted document text.

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

The API is available at `http://127.0.0.1:8000`. SQLite data is stored in the named `docintel-data` volume. The container runs as a non-root user and exposes a `/health` health check.

## Configure an LLM (optional)

The service accepts an OpenAI-compatible `/chat/completions` endpoint. Add values to your local `.env` file:

```dotenv
DOCINTEL_LLM_BASE_URL=https://api.openai.com/v1
DOCINTEL_LLM_API_KEY=replace-with-your-key
DOCINTEL_LLM_MODEL=gpt-4o-mini
```

Restart the application after changing configuration. The `.env` file is ignored by Git. Never commit API credentials. A compatible provider may use a different base URL and model name.

## Enable dense semantic retrieval (optional)

```bash
pip install -e ".[semantic]"
```

Then set:

```dotenv
DOCINTEL_ENABLE_SEMANTIC=true
DOCINTEL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Restart the API. The configured embedding model is loaded lazily and used to create vectors at ingestion time. Dense search is performed over the stored vectors and combined with FTS5 results. On a CPU-only machine this can be slower than lexical retrieval; begin with the default mode unless the semantic benefit is worth the model footprint.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/documents/upload` | Upload one or more PDF/DOCX/TXT/MD files |
| `POST` | `/documents/text` | Ingest a text payload |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/documents/{document_id}` | Get document metadata |
| `DELETE` | `/documents/{document_id}` | Remove a document and its chunks |
| `POST` | `/query` | Retrieve evidence and answer a question |

Example text ingestion body:

```json
{
  "filename": "policy.txt",
  "text": "Employees may work remotely up to two days per week with manager approval."
}
```

Example question body:

```json
{
  "question": "How often can employees work remotely?",
  "top_k": 5,
  "document_ids": [1]
}
```

`document_ids` is optional; when supplied, retrieval is restricted to those documents.

## Retrieval evaluation

The included evaluation file uses transparent `relevant_phrases` labels for a small smoke dataset. A baseline run against the included fictional handbook retrieved a relevant passage for all four queries (hit rate 1.00, recall@5 1.00, precision@5 0.20, MRR 0.875). This is a four-query smoke check, not a general quality claim; the dataset and limits are documented in [the evaluation note](docs/evaluation-baseline.md). Add at least one indexed document matching the cases first, then run:

```bash
docintel evaluate examples/evaluation/sample_queries.jsonl --top-k 5
```

The report includes hit rate, precision@k, recall@k, and mean reciprocal rank (MRR). These phrase checks are a lightweight regression signal, **not** a benchmark or a claim about general answer quality. For a serious evaluation, manually judge relevance across a representative query set and track answer faithfulness, citation correctness, abstention, latency, and cost separately.

## Tests and quality checks

```bash
python -m pytest --cov=docintel --cov-report=term-missing
ruff check src tests
```

Install the `dev` extra to use `pytest`, `pytest-cov`, and `ruff`. The current suite contains 44 tests and measures 90% statement coverage across the `docintel` package in the GitHub Actions validation run. Tests cover chunk boundaries and offsets, PDF/DOCX/text extraction paths, upload validation, lexical and hybrid retrieval, optional semantic and LLM behaviour, database fallback, evaluation errors, and the HTTP API.

## Configuration

All settings use the `DOCINTEL_` environment prefix. See `.env.example` for the full list.

| Setting | Default | Description |
|---|---:|---|
| `DATABASE_PATH` | `./data/docintel.sqlite3` | SQLite database file |
| `MAX_UPLOAD_MB` | `15` | Per-file upload limit |
| `CHUNK_SIZE` | `900` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `140` | Character overlap between long chunks |
| `DEFAULT_TOP_K` | `5` | Default number of retrieved chunks |
| `LLM_API_KEY` | empty | Enables LLM answering when set |
| `LLM_BASE_URL` | OpenAI API URL | OpenAI-compatible API base |
| `LLM_MODEL` | `gpt-4o-mini` | Chat completion model name |
| `ENABLE_SEMANTIC` | `false` | Enables optional dense retrieval |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model identifier |

## Security and known limitations

- Uploaded bytes are read into memory and are never written as user-controlled paths. File size and extension are checked before extraction.
- This version has no authentication or tenant-level authorization. Do not expose it to the public internet with private documents until access control, rate limits, quotas, and operational controls are implemented.
- PDF text extraction relies on embedded text. Scanned-image PDFs require an OCR stage, which is not included.
- The dense retrieval path currently compares a query vector against stored chunk vectors in-process. This is suitable for a small local knowledge base, not a large vector corpus.
- LLM output is probabilistic. Citation prompting does not guarantee faithfulness; verify citations and answers before relying on them.
- The demo database stores extracted source text. Apply appropriate retention, encryption, backup, and access policies for real sensitive information.

## Project layout

```text
src/docintel/
  api.py           FastAPI routes and request validation
  chunking.py      Overlap-aware chunking with source offsets
  cli.py           Local server and evaluation commands
  config.py        Environment-backed settings
  db.py            SQLite and FTS5 persistence
  evaluation.py    Retrieval metrics for labelled examples
  extractors.py    PDF, DOCX, TXT, and Markdown extraction
  llm.py           OpenAI-compatible chat adapter
  retrieval.py     Keyword/dense retrieval and rank fusion
  semantic.py      Optional sentence-transformers wrapper
  service.py       Ingestion and question-answering orchestration
```

## License

MIT. See [LICENSE](LICENSE).
