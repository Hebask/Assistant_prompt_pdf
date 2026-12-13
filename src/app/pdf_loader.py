from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class InvalidPDF(ValueError):
    """An uploaded PDF could not be accepted."""


def extract_pdf_text(
    pdf_bytes: bytes, *, max_bytes: int, max_pages: int, max_text_chars: int
) -> list[str]:
    if len(pdf_bytes) > max_bytes:
        raise InvalidPDF("PDF exceeds the upload size limit.")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise InvalidPDF("The upload is not a PDF.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=True)
        if reader.is_encrypted:
            raise InvalidPDF("Encrypted PDFs are unsupported.")
        if len(reader.pages) > max_pages:
            raise InvalidPDF("PDF exceeds the page limit.")

        pages = []
        total_chars = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            total_chars += len(page_text)
            if total_chars > max_text_chars:
                raise InvalidPDF("PDF exceeds the extracted text limit.")
            pages.append(page_text)
        return pages
    except InvalidPDF:
        raise
    except (PyPdfError, RecursionError, ValueError, TypeError, KeyError):
        raise InvalidPDF("PDF could not be parsed.") from None
