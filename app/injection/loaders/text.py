"""
============================================================
FILE: app/injection/loaders/text.py
============================================================
WHAT:
    Loader for plain text files (.txt, and .md later).
    File path in -> raw text out.

WHY:
    Our true_data has parallel_work_queue.txt. Plain text
    IS already the target format — no parsing needed —
    but it still gets its own loader so that EVERY file
    type flows through the same pattern: one loader, one
    span, one error policy. Uniformity is what makes the
    smart parser (processor.py) trivially extensible.

FLOW:
    processor.py sees .txt extension
        -> parse_text(file_path)
        -> open + read the whole file
        -> return the string for chunking

LOGIC:
    1. Open logfire span (even trivial work is observable).
    2. Read the file, tolerating bad bytes.
    3. Crash -> log ERROR + re-raise.

MECHANISM:
    - Python's built-in open()/read(). No library needed.
    - errors='ignore' skips undecodable bytes instead of
      crashing the pipeline on one weird character.
============================================================
"""

import logfire


def parse_text(file_path: str):
    """Read a plain text file as-is."""

    with logfire.span("Text Parsing", filename=file_path):
        try:
            # Already plain text — just read it. errors='ignore'
            # keeps one bad byte from killing the whole ingestion.
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as e:
            logfire.error(f"Text Parse Failed: {e}")
            raise e