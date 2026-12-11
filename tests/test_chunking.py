import pytest

from docintel.chunking import chunk_text


def test_chunking_preserves_text_and_offsets():
    source = "First paragraph with useful details.\n\nSecond paragraph with more information."
    chunks = chunk_text(source, chunk_size=45, overlap=8)
    assert chunks
    assert all(chunk.start_char < chunk.end_char for chunk in chunks)
    assert all(chunk.text == source[chunk.start_char:chunk.end_char].strip() for chunk in chunks)
    assert "First paragraph" in " ".join(chunk.text for chunk in chunks)
    assert "Second paragraph" in " ".join(chunk.text for chunk in chunks)


def test_long_text_respects_chunk_size_and_overlap():
    source = " ".join(f"token{i}" for i in range(100))
    chunks = chunk_text(source, chunk_size=80, overlap=15)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert any(chunks[index + 1].start_char < chunks[index].end_char for index in range(len(chunks) - 1))


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_empty_text_returns_no_chunks():
    assert chunk_text(" \n \n ") == []
