"""
============================================================
FILE: app/injection/loaders/pdf.py
============================================================
WHAT:
    Loader for PDF files. File path in -> plain text out.
    Uses pypdf as primary parser, pdfplumber as fallback
    for pages where pypdf extracts nothing.

WHY:
    Our noisy_data is mostly PDFs (50+ CS papers). PDFs are
    the messiest format in the corpus: some pages extract
    fine with the fast library (pypdf), others (scanned or
    image-heavy pages) come back BLANK. One library alone
    either misses text or is slow on everything. The pro
    move: fast tool for all pages, heavy tool ONLY for the
    pages that failed.

FLOW:
    processor.py sees .pdf extension
        -> parse_pdf(file_path)
        -> pypdf reads every page, collecting text
        -> pages that returned blank get recorded
        -> pdfplumber re-reads ONLY those blank pages
        -> all recovered text joined into one string
        -> returned for chunking

LOGIC:
    1. Open logfire span; log total page count.
    2. Loop pages with pypdf:
         got text  -> append to text_parts
         blank     -> remember page number
    3. If any blanks: open pdfplumber, retry just those
       pages, append whatever it recovers.
    4. Still nothing overall -> WARN (probably a scanned/
       image-only PDF -> would need OCR, out of scope today;
       the workshop deferred multimodal to next session).
    5. Crash -> log ERROR + re-raise (fail loudly).

MECHANISM:
    - pypdf.PdfReader: fast, pure-Python page-by-page
      text extraction (page.extract_text()).
    - pdfplumber: slower but stronger layout analysis —
      recovers text pypdf misses.
    - `or ""`: extract_text() can return None; this
      normalizes None -> empty string so .strip() is safe.
    - pdfplumber imported INSIDE the if-block (lazy import):
      the heavy library only loads when actually needed.
============================================================
"""

import logfire
from pypdf import PdfReader


def parse_pdf(file_path: str) -> str:
    """Extract PDF text with pypdf; retry blank pages with pdfplumber."""

    with logfire.span("PDF Parsing (local)", filename=file_path):
        try:
            # PRIMARY PARSER: fast pass over every page
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)
            logfire.info(f"PDF has {total_pages} pages.")

            text_parts: list[str] = []   # collected text, page by page
            blank_pages: list[int] = []  # 1-based page numbers pypdf failed on

            for i, page in enumerate(reader.pages):
                # `or ""` -> extract_text() may return None; make it safe
                text = page.extract_text() or ""
                if text.strip():
                    text_parts.append(text)
                else:
                    blank_pages.append(i + 1)  # remember for the fallback

            # FALLBACK: heavy tool, but ONLY for the failed pages
            if blank_pages:
                logfire.info(
                    f"pypdf returned blank on pages {blank_pages} — retrying with pdfplumber."
                )
                try:
                    # Lazy import: heavy library loads only when needed
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        for page_num in blank_pages:
                            page = pdf.pages[page_num - 1]  # back to 0-based
                            fallback_text = page.extract_text() or ""
                            if fallback_text.strip():
                                text_parts.append(fallback_text)
                except Exception as plumber_err:
                    # Fallback failing is not fatal — we keep what we have
                    logfire.warning(f"pdfplumber fallback failed: {plumber_err}")

            full_text = "\n".join(text_parts)

            # LOGIC: both parsers got nothing -> likely image-only PDF
            # (needs OCR — deferred to the multimodal session)
            if not full_text.strip():
                logfire.warning(
                    f"No text extracted from {file_path}. File may be fully image-based."
                )
            else:
                logfire.info(f"Extracted {len(full_text)} characters from {file_path}.")

            return full_text

        except Exception as e:
            logfire.error(f"PDF Parse Failed for {file_path}: {e}")
            raise