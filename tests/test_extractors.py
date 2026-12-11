import pytest

from docintel.extractors import extract_text


def test_extract_plain_text_and_markdown():
    assert extract_text("note.txt", b"Hello\r\nworld. ") == "Hello\nworld."
    assert extract_text("guide.md", b"# Heading\n\nBody") == "# Heading\n\nBody"


def test_reject_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text("payload.exe", b"not a document")


def test_reject_invalid_utf8():
    with pytest.raises(ValueError, match="UTF-8"):
        extract_text("broken.txt", b"\xff\xfe\xff")


def test_reject_malformed_pdf():
    with pytest.raises(ValueError, match="Unable to read this PDF"):
        extract_text("broken.pdf", b"this is not a PDF")


def test_reject_malformed_docx():
    with pytest.raises(ValueError, match="Unable to read this DOCX"):
        extract_text("broken.docx", b"this is not a DOCX")
