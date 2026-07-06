"""
============================================================
FILE: app/injection/chunking/splitter.py
============================================================
WHAT:
    The chunker. Takes one big text string -> returns a
    list of chunks, each up to ~1500 characters, split on
    paragraph boundaries (with a hard-split fallback for
    oversized paragraphs).

WHY:
    Embedding a whole document into ONE vector averages
    all its meanings together -> retrieval becomes vague.
    Small chunks = precise vectors = the retriever can
    find the exact paragraph that answers the question.
    Splitting on paragraphs (not blind character counts)
    keeps each chunk a coherent unit of meaning — cutting
    mid-sentence would destroy semantics.

FLOW:
    processor.py gets parsed text from a loader
        -> chunk_text(full_text)
        -> split text on blank lines ("\n\n") = paragraphs
        -> paragraph bigger than chunk_size? hard-split it
           into fixed windows (defensive fallback)
        -> otherwise greedily pack paragraphs into a chunk
           until the next one would exceed chunk_size
        -> return list of chunks
    Each chunk then gets its own embedding + Qdrant point.

LOGIC:
    1. Empty text -> return [] (nothing to do).
    2. Walk paragraphs, keeping a running current_chunk:
         monster paragraph (>= chunk_size)?
              flush current_chunk, hard-split the monster
              into chunk_size windows
         fits?   append paragraph to current_chunk
         full?   save current_chunk, start fresh with
                 this paragraph
    3. After the loop, save the last partial chunk
       (classic off-by-one trap — easy to forget!).
    4. Filter out any empty/whitespace-only chunks.

MECHANISM:
    - "\n\n" (blank line) is the paragraph separator —
      matches what loaders that preserve blank lines
      produce (text.py, sometimes pdf.py).
    - chunk_size=1500 chars is a starting heuristic, not
      law. The workshop: "experimental value — start
      somewhere, tweak later."
    - FIX vs workshop: oversized paragraphs are hard-split
      into chunk_size windows. Their code emitted 1 giant
      chunk for HTML/office files (those loaders join with
      single "\n" and drop blank lines, so no "\n\n"
      remains) — and giant chunks get silently truncated
      by the embedder's ~2048-token limit, so the end of
      the document never influences retrieval.
    - TRADE-OFF of the fix: hard-splitting can cut
      mid-sentence. Proper production answer = overlap +
      sentence-aware splitting (deferred, upgrade list).
    - NOTE: no chunk OVERLAP here (transcript admitted
      this simplification too).
============================================================
"""

from typing import List
import logfire


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """Split text into paragraph-aligned chunks of up to chunk_size chars.
    Oversized paragraphs are hard-split into fixed windows."""

    with logfire.span("Text Chunking", text_length=len(text)):
        # LOGIC 1: nothing in -> nothing out
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")  # blank line = paragraph boundary
        chunks = []
        current_chunk = ""

        # LOGIC 2: greedy packing — fill a chunk until the next
        # paragraph would push it past chunk_size
        for p in paragraphs:
            # FIX (our improvement over the workshop code):
            # if one "paragraph" is itself bigger than chunk_size
            # (happens when a loader strips all blank lines),
            # flush what we have and hard-split the monster into
            # fixed windows — otherwise we'd emit one giant chunk
            # that overflows the embedding model's token limit.
            if len(p) >= chunk_size:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                for i in range(0, len(p), chunk_size):
                    piece = p[i : i + chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                continue

            if len(current_chunk) + len(p) < chunk_size:
                current_chunk += p + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = p + "\n\n"  # start a fresh chunk

        # LOGIC 3: don't lose the final partial chunk!
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # LOGIC 4: belt-and-braces — drop any empty chunks
        valid_chunks = [c for c in chunks if c.strip()]
        logfire.info(f"Generated {len(valid_chunks)} chunks")
        return valid_chunks