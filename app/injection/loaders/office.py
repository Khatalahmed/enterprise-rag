"""
============================================================
FILE: app/injection/loaders/office.py
============================================================
WHAT:
    Loader for Microsoft Office documents (.docx and .pptx).
    Takes a file path in -> returns clean plain text out.

WHY:
    Our true_data contains architecture.pptx, cronjobs.docx,
    monitor_job.docx. RAG cannot embed binary Office files —
    it needs raw text. Every loader in this folder converts
    ONE file format into the SAME output shape (plain text),
    so the rest of the pipeline (chunking -> embedding) never
    cares where the text came from.

FLOW:
    processor.py (smart parser) sees .docx/.pptx extension
        -> calls parse_office(file_path)
        -> unstructured auto-detects the exact format
        -> extracts elements (titles, paragraphs, slide text)
        -> joins them into one text string
        -> returns text to processor for chunking

LOGIC:
    1. Open a logfire span (one observable unit of work).
    2. partition() the file into structural elements.
    3. Join all elements with newlines into full_text.
    4. Empty result  -> log WARNING (suspicious, not fatal).
       Good result   -> log INFO with character count.
       Crash         -> log ERROR and re-raise (fail loudly).

MECHANISM:
    - unstructured.partition.auto.partition() inspects the
      file and routes to the right internal parser
      (python-docx for .docx, python-pptx for .pptx).
    - Each returned element str()-ifies to its text content.
    - logfire.span() wraps the work so it appears as a timed,
      named step in the observability dashboard.
============================================================
"""

import logfire
from unstructured.partition.auto import partition


def parse_office(file_path: str):
    """Parse .docx/.pptx into plain text via unstructured (auto-detects format)."""

    # SPAN: everything inside this block = one traced unit in Logfire,
    # tagged with the filename so we can watch each file being parsed.
    with logfire.span("Office Document Parsing", filename=file_path):
        try:
            # MECHANISM: partition() auto-detects docx vs pptx and returns
            # a list of elements (title, paragraph, table, slide text...)
            elements = partition(filename=file_path)

            # Same output contract as every loader: ONE plain-text string.
            full_text = "\n".join([str(el) for el in elements])

            # LOGIC: parsed fine but got nothing -> warn (visible in dashboard)
            if not full_text.strip():
                logfire.warning(f"Unstructured returned empty text for {file_path}")
            else:
                logfire.info(f"Successfully parsed {len(full_text)} characters")

            return full_text

        except Exception as e:
            # Fail LOUDLY: log the error for the dashboard, then re-raise
            # so the caller (processor.py) decides how to handle it.
            logfire.error(f"Office Parse Failed: {e}")
            raise e