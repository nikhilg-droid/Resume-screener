"""PDF to text with PyMuPDF. Text PDFs only: scanned PDFs have no text layer."""
from __future__ import annotations

MAX_PDF_BYTES = 4 * 1024 * 1024  # direct multipart uploads; S3 uploads allow more (storage.py)


class PdfError(ValueError):
    pass


def pdf_to_text(data: bytes, max_bytes: int = MAX_PDF_BYTES) -> str:
    import pymupdf

    if not data.startswith(b"%PDF"):
        raise PdfError("file is not a PDF")
    if len(data) > max_bytes:
        raise PdfError(f"PDF is larger than {max_bytes // (1024 * 1024)} MB")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PdfError("PDF is password protected")
            pages = [page.get_text("text", sort=True).strip() for page in doc]
    except PdfError:
        raise
    except Exception as e:  # pymupdf.FileDataError and friends
        raise PdfError("could not read this PDF") from e
    text = "\n".join(p for p in pages if p)
    if not text.strip():
        raise PdfError("no text found in the PDF (scanned PDFs are not supported)")
    return text
