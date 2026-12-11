from io import BytesIO

from docx import Document

from docintel.extractors import extract_text


def test_extract_docx_paragraphs_and_table_cells():
    document = Document()
    document.add_paragraph("Employee Handbook")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Annual leave"
    table.cell(0, 1).text = "18 days"
    stream = BytesIO()
    document.save(stream)

    extracted = extract_text("handbook.docx", stream.getvalue())
    assert "Employee Handbook" in extracted
    assert "Annual leave | 18 days" in extracted


def test_extract_text_rejects_empty_file():
    import pytest

    with pytest.raises(ValueError, match="uploaded file is empty"):
        extract_text("empty.txt", b"")


def test_extract_text_rejects_pdf_with_no_extractable_text():
    import pytest
    from pypdf import PdfWriter

    stream = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(stream)

    with pytest.raises(ValueError, match="No extractable text"):
        extract_text("blank.pdf", stream.getvalue())
