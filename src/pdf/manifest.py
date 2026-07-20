"""Build the fixed page manifest: exactly one entry per PDF page, in order.

Every page gets a row here regardless of content (covers, blanks, ads,
unreadable pages included) - this is the backbone the rest of the pipeline
counts rows against.
"""

from dataclasses import dataclass

from src.pdf.pdf_reader import extract_page_text, get_page_count, open_pdf, render_page_png
from src.pdf.text_cleaner import clean_ocr_text


@dataclass
class PageEntry:
    order: int
    asset_page: int
    asset_filename: str
    raw_text: str
    clean_text: str
    image_png: bytes | None = None


def build_manifest(pdf_path: str, include_images: bool = True) -> list[PageEntry]:
    doc = open_pdf(pdf_path)
    page_count = get_page_count(doc)

    manifest = []
    for i in range(page_count):
        order = i + 1
        raw_text = extract_page_text(doc, i)
        manifest.append(
            PageEntry(
                order=order,
                asset_page=order,
                asset_filename=f"page-{order:03d}.jpg",
                raw_text=raw_text,
                clean_text=clean_ocr_text(raw_text),
                image_png=render_page_png(doc, i) if include_images else None,
            )
        )

    doc.close()
    assert len(manifest) == page_count, "manifest row count must equal PDF page count"
    return manifest
