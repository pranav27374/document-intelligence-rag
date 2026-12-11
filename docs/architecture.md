# Architecture and design notes

## Design goals

1. Keep the default installation light and runnable without an API key or embedding model.
2. Make the retrieved evidence inspectable by returning source file names, chunk IDs, and character offsets.
3. Separate document extraction, chunking, persistence, retrieval, and answer generation so each layer can be tested independently.
4. Avoid silently inventing answers when no model is configured or no evidence is retrieved.

## Ingestion flow

1. Validate file extension and upload size.
2. Extract text in memory (`pypdf`, `python-docx`, or UTF-8 decoder).
3. Calculate SHA-256 over original bytes to prevent duplicate file content from being indexed repeatedly.
4. Chunk normalized text with overlap, retaining source offsets.
5. Persist document metadata and chunks in SQLite; add chunk text to FTS5. When dense retrieval is enabled, store normalized sentence-transformer vectors alongside chunks.

## Retrieval and answer flow

1. Normalize query tokens and retrieve lexical candidates from SQLite FTS5.
2. If dense retrieval is enabled and vectors are available, compute query embedding and cosine similarities.
3. Fuse candidate rankings with reciprocal-rank fusion to avoid requiring scores from different retrieval systems to be directly comparable.
4. Return the top evidence passages with source metadata.
5. If an LLM API key is configured, send only those passages with instructions to answer solely from the evidence and cite source markers. Otherwise, return the evidence without pretending that a generative answer was produced.

## Trade-offs

- SQLite gives a simple local deployment and makes the project easy to reproduce. A larger deployment could move metadata to PostgreSQL and dense retrieval to a dedicated vector store.
- Character-based chunking is deterministic and preserves offsets, but token-aware chunking may be preferable for a specific model context window.
- Phrase-labelled metrics are intentionally simple. A real evaluation requires curated questions, judged relevant passages, answer references, and human review of faithfulness and citations.
- This implementation is single-user and has no authentication. It should not be treated as a multi-tenant document service.
