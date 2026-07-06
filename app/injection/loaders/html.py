"""
============================================================
FILE: app/injection/loaders/html.py
============================================================
WHAT:
    Loader for HTML files. Takes a file path in ->
    returns clean, human-readable plain text out.

WHY:
    Our true_data has job_management.html and
    pods_autoscale.html. Raw HTML is ~80% junk for RAG
    (JavaScript, CSS, metadata). If we embedded raw HTML,
    the chunks would be full of code garbage -> garbage
    embeddings -> garbage retrieval. Clean text in =
    clean chunks = accurate retrieval.

FLOW:
    processor.py (smart parser) sees .html extension
        -> calls parse_html(file_path)
        -> read the raw file
        -> BeautifulSoup parses the tag tree
        -> junk tags deleted (script/style/meta/noscript)
        -> visible text extracted
        -> whitespace collapsed
        -> clean text returned for chunking

LOGIC:
    1. Open logfire span (one observable unit of work).
    2. Read file (errors='ignore': one bad byte must not
       crash a production pipeline).
    3. decompose() = permanently delete junk tags.
    4. get_text() = keep only human-visible text.
    5. Strip every line, drop empties -> compact text.
    6. Crash -> log ERROR + re-raise (fail loudly).

MECHANISM:
    - BeautifulSoup builds a parse tree of the HTML;
      soup([...]) finds all matching tags; .decompose()
      removes them from the tree entirely.
    - get_text(separator="\n") walks remaining tags and
      returns their text, one per line.
    - Generator expressions clean whitespace without
      building intermediate lists (memory-friendly).
============================================================
"""

from bs4 import BeautifulSoup
import logfire


def parse_html(file_path: str):
    """Parse HTML into clean readable text (junk tags removed)."""

    # SPAN: this whole parse = one timed, named step in Logfire.
    with logfire.span("HTML Parsing", filename=file_path):
        try:
            # errors='ignore': skip broken characters instead of crashing.
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            soup = BeautifulSoup(content, "html.parser")

            # 1. REMOVE JUNK: JS, CSS, metadata are useless for RAG —
            #    decompose() deletes these tags from the tree entirely.
            for script in soup(["script", "style", "meta", "noscript"]):
                script.decompose()

            # 2. EXTRACT TEXT: only human-visible content, one tag per line.
            text = soup.get_text(separator="\n")

            # 3. CLEAN WHITESPACE: strip lines, split double-spaces,
            #    keep only non-empty pieces -> collapses blank lines.
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text_clean = "\n".join(chunk for chunk in chunks if chunk)

            return text_clean

        except Exception as e:
            # Fail LOUDLY: visible in dashboard, caller decides what next.
            logfire.error(f"HTML Parse Failed: {e}")
            raise e