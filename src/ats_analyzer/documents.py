from io import BytesIO
from pathlib import Path

SUPPORTED = (".txt", ".pdf")


class DocumentError(ValueError):
    pass


def read_document(name: str | Path, data: bytes | None = None) -> str:
    name = Path(name)
    suffix = name.suffix.lower()
    if suffix not in SUPPORTED:
        raise DocumentError(
            f"{name.name}: unsupported file type {suffix or '(none)'}, use .txt or .pdf"
        )
    if data is None:
        try:
            data = name.read_bytes()
        except OSError as exc:
            raise DocumentError(f"{name}: cannot read file ({exc.strerror})") from exc
    if not data.strip():
        raise DocumentError(f"{name.name}: file is empty")
    text = _pdf_text(name.name, data) if suffix == ".pdf" else data.decode("utf-8", "replace")
    return text.strip()


def _pdf_text(name: str, data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as exc:
        raise DocumentError(f"{name}: not a readable PDF ({exc})") from exc
    if not text.strip():
        raise DocumentError(
            f"{name}: no extractable text; upload a text-based PDF or paste the text"
        )
    return text
