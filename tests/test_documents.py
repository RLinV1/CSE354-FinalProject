import pytest

from ats_analyzer.documents import DocumentError, read_document


def make_pdf(text: str | None) -> bytes:
    from io import BytesIO

    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf)
    if text:
        c.drawString(72, 720, text)
    else:
        c.rect(72, 600, 200, 100, fill=1)
    c.showPage()
    c.save()
    return buf.getvalue()


def test_txt_bytes_are_decoded():
    assert read_document("cv.txt", b"Python dev\n") == "Python dev"


def test_text_pdf_returns_text():
    assert "Wrote Python services" in read_document("cv.pdf", make_pdf("Wrote Python services"))


def test_image_only_pdf_raises_no_text():
    with pytest.raises(DocumentError, match="no extractable text"):
        read_document("scan.pdf", make_pdf(None))


def test_empty_input_raises():
    with pytest.raises(DocumentError, match="empty"):
        read_document("cv.txt", b"  \n")


def test_unsupported_type_raises():
    with pytest.raises(DocumentError, match="docx"):
        read_document("cv.docx", b"data")


def test_reads_path(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Hello", encoding="utf-8")
    assert read_document(path) == "Hello"


def test_missing_path_raises(tmp_path):
    with pytest.raises(DocumentError, match="nope.txt"):
        read_document(tmp_path / "nope.txt")
