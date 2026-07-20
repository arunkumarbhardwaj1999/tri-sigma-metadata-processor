"""Low-level PDF access: open the document, count pages, extract raw per-page text."""

import fitz  # PyMuPDF


def open_pdf(pdf_path: str) -> fitz.Document:
    return fitz.open(pdf_path)


def get_page_count(doc: fitz.Document) -> int:
    return doc.page_count


def extract_page_text(doc: fitz.Document, page_index: int) -> str:
    """page_index is 0-based, matching PyMuPDF's indexing."""
    page = doc.load_page(page_index)
    return page.get_text("text")


def render_page_png(doc: fitz.Document, page_index: int, zoom: float = 1.5) -> bytes:
    """Render a page to PNG bytes so it can be sent to a vision-capable model.

    Some headings/page numbers in this publication are decorative or
    hand-lettered art rather than printed text - the embedded OCR text layer
    captures zero characters for those spots, which no amount of text-only
    reasoning can recover. Sending the actual page image lets the model read
    them the way a human would.
    """
    page = doc.load_page(page_index)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    return pix.tobytes("png")
