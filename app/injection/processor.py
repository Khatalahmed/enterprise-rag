"""
============================================================
FILE: app/injection/processor.py
============================================================
WHAT:
    The ingestion ORCHESTRATOR — the "smart parser" plus
    the full pipeline runner. Also the CLI entry point:
    python -m app.injection.processor data --wipe

WHY:
    The loaders, chunker, and embedder are workers that
    each do ONE thing. Something has to coordinate them:
    decide which loader handles which file, run the steps
    in order, store results in BOTH places (local JSON for
    inspection + Qdrant for search), and keep going when
    one file fails. That coordination lives here — and
    NOTE: it is deterministic code-level orchestration,
    NOT an LLM agent (a student asked this exact question
    in the workshop).

FLOW (per file — the heart of it):
    process_file()
      1. extension check -> route to the right loader
         pdf->parse_pdf, html->parse_html, txt->parse_text,
         docx/pptx->parse_office, else skip
      2. empty text? -> skip with warning
      3. chunk_text() -> list of chunks
      4. save {filename, source_type, chunks} JSON locally
      5. embed_texts(chunks) -> vectors
      6. build one PointStruct per chunk
         (id=uuid, vector=embedding, payload=metadata)
      7. upsert all points into the Qdrant collection

FLOW (whole run):
    run_universal_ingestion(base_dir)
      -> optional --wipe: delete existing collection
      -> create collection if missing
         (size = get_embedding_dim(), distance = COSINE)
      -> base_dir has sub-folders? process each, inferring
         source_type from folder name (true/noisy)
      -> no sub-folders? process the dir itself
    __main__ block parses CLI args and kicks it off.

LOGIC:
    - Per-file try/except that LOGS and CONTINUES: one
      corrupt file must never kill a 58-file ingestion run.
    - PointStruct = one "row" in the vector DB:
        id      -> unique identity (uuid4)
        vector  -> the embedding (position in meaning-space)
        payload -> metadata: the chunk TEXT itself, source
                   filename, source_type. This is how the
                   chatbot can later CITE its sources.
    - Collection dimension is resolved AT RUNTIME from the
      active embedding model (3072 Gemini / 768 fallback) —
      never hard-coded, so it always matches reality.
    - Local JSON copy = debuggability: you can open
      processed_data/ and SEE exactly what got embedded.

MECHANISM:
    - logfire.configure(service_name=...) — THE one place
      observability is switched on; every span in every
      loader/chunker/embedder now reports to the dashboard.
    - qdrant_client.upsert() = insert-or-update points.
    - COSINE distance: measures the ANGLE between vectors —
      the standard for text similarity search.
    - lazy import of parse_office: unstructured is heavy,
      only load it when an office file actually appears.
============================================================
"""

import os
import sys
import uuid
import json
import logfire

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embeddings import embed_texts, get_embedding_dim
from app.injection.loaders.pdf import parse_pdf
from app.injection.loaders.html import parse_html
from app.injection.loaders.text import parse_text
from app.injection.chunking.splitter import chunk_text

# THE observability switch: from here on, every logfire.span/info
# in the whole pipeline reports to the Logfire dashboard.
logfire.configure(service_name="enterprise-ingestion-service")

# Local folder for parsed+chunked JSON (our inspectable copy;
# production would use S3/GCS — workshop deferred that)
PROCESSED_DATA_DIR = "processed_data"

# One Qdrant client for the whole run
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)  # create if missing, no error if exists
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """THE CORE: parse -> chunk -> save locally -> embed -> index in Qdrant."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. SMART PARSER: route by file extension (deterministic, no LLM)
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                # lazy import: heavy library, load only when needed
                from app.injection.loaders.office import parse_office
                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            # 2. Nothing extracted? Skip — don't embed emptiness.
            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 3. CHUNK
            chunks = chunk_text(full_text)

            # 3b. MULTIMODAL: OCR sparse/image pages (slides, scans) and add
            # their recovered text as extra chunks. Only PDFs; text-heavy
            # pages are skipped inside ocr_sparse_pages, so this is cheap
            # for normal documents and only works on image-bearing ones.
            if ext == "pdf":
                from app.injection.ocr_pipeline import ocr_sparse_pages
                ocr_blocks = ocr_sparse_pages(file_path, filename)
                if ocr_blocks:
                    chunks.extend(ocr_blocks)
                    logfire.info(f"Added {len(ocr_blocks)} OCR chunk(s) from images in {filename}.")

            if not chunks:
                return

            # 4. LOCAL COPY (debuggability: open the JSON, see what got embedded)
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data -> {local_path}")

            # 5+6+7. EMBED + BUILD POINTS + UPSERT
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)

                # PointStruct = one row in the vector DB:
                # id (identity) + vector (meaning) + payload (metadata/citation)
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": chunk,          # the actual text (for the LLM later)
                            "source": filename,     # citation: which file
                            "source_type": source_type,  # true / noisy
                        },
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]

                qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                )
                logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.")

        except Exception as e:
            # LOG AND CONTINUE: one corrupt file must never kill the whole run.
            logfire.error(f"Failed to process {filename}: {e}")


def process_directory(dir_path: str, source_type: str):
    """Run process_file over every file in one directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [
            f for f in os.listdir(dir_path)
            if os.path.isfile(os.path.join(dir_path, f))
        ]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """Scan base_dir, map sub-folders to source types, ingest everything.
    --wipe drops and recreates the collection first (fresh start)."""
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):

        # Optional fresh start
        if wipe:
            with logfire.span("Wiping Collection"):
                if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    qdrant_client.delete_collection(settings.QDRANT_COLLECTION)
                    logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")

        # Create collection if missing — dimension resolved AT RUNTIME
        # from whichever embedding model is actually active.
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            dim = get_embedding_dim()
            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,  # angle between vectors
                ),
            )
            logfire.info(
                f"Created collection '{settings.QDRANT_COLLECTION}' ({dim}-dim, Cosine)."
            )

        # Route: sub-folders present? infer source_type from their names.
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    # CLI usage:
    #   python -m app.injection.processor data\true_data
    #   python -m app.injection.processor data\noisy_sample_10 noisy
    #   python -m app.injection.processor data --wipe
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "data"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")