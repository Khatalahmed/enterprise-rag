"""
============================================================
FILE: app/injection/ocr_pipeline.py
============================================================
WHAT:
    The multimodal bridge for PDFs. Finds pages whose native
    TEXT layer is sparse (slides, scans, image-only pages),
    renders each to an image, and OCRs it with RapidOCR — so
    the text trapped in those pages becomes searchable.

WHY:
    parse_pdf() only reads the text layer; a slide deck or a
    scanned page returns little or nothing. Instead of losing
    that content, we render those specific pages to images and
    run local OCR. Text-heavy pages already have a good text
    layer, so we SKIP them — OCR runs only where it adds value,
    keeping ingestion fast.

FLOW:
    processor sees a .pdf
      -> ocr_sparse_pages(file_path, filename)
      -> fitz reads each page's native text
         enough text?  -> skip (already covered by parse_pdf)
         sparse?       -> render page -> RapidOCR -> keep text
      -> returns one text block per OCR'd page, tagged with the
         page number, ready to be embedded as extra chunks

LOGIC:
    - MIN_TEXT_CHARS: the cutoff. Below it a page is treated as
      image-bearing and sent to OCR. 100 chars ~= a slide with
      only a title has almost no real text layer.
    - 2x render zoom: sharper glyphs -> better OCR accuracy.
    - Each block is prefixed "[Image OCR — page N]" so the
      origin is visible in the cited source card later.
    - Fail-soft per page: one bad page is skipped, never fatal.
============================================================
"""

import logfire
import fitz  # PyMuPDF

from app.injection.vision import describe_image

# Pages with fewer native-text chars than this are treated as
# image/slide pages and sent to OCR.
MIN_TEXT_CHARS = 100


def ocr_sparse_pages(file_path: str, filename: str) -> list[str]:
    """Render + OCR only the sparse-text pages of a PDF.

    Returns a list of OCR text blocks (one per OCR'd page), each
    prefixed with its page number. Empty list if nothing needed OCR.
    """
    blocks: list[str] = []
    with logfire.span("Multimodal OCR (sparse pages)", file=filename):
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            logfire.warning(f"OCR: could not open {filename}: {e}")
            return blocks

        ocr_pages = 0
        for i, page in enumerate(doc):
            native = (page.get_text() or "").strip()
            if len(native) >= MIN_TEXT_CHARS:
                continue  # page already has a usable text layer -> skip OCR

            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x = sharper
                img_bytes = pix.tobytes("png")
                text = describe_image(img_bytes, context=f"{filename} p.{i + 1}")
                if text:
                    blocks.append(f"[Image OCR — page {i + 1}]\n{text}")
                    ocr_pages += 1
            except Exception as e:
                logfire.warning(f"OCR: page {i + 1} of {filename} failed: {e}")

        doc.close()
        logfire.info(f"OCR: recovered text from {ocr_pages} image page(s) in {filename}.")
    return blocks
