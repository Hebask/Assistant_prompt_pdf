from io import BytesIO
from pypdf import PdfReader


def extract_pdf_text(pdf_bytes: bytes) -> list[dict]:
    """Return a list of {page:int, text:str} (1-indexed pages)."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[dict] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text})
    return pages
