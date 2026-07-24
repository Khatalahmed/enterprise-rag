"""
============================================================
FILE: app/injection/vision.py
============================================================
WHAT:
    The multimodal OCR worker. Image bytes in -> extracted
    text out, via RapidOCR (a local, ONNX-based OCR engine).
    This is how text locked inside figures, slides, screenshots
    and table-images becomes searchable.

WHY:
    Our PDF loader extracts only the TEXT layer; anything
    rendered as an image (slide text, screenshot tables,
    diagram labels) was invisible to retrieval. The workshop
    demoed GPU-hosted OCR VLMs — but this project runs on
    Cloud Run (CPU, no GPU). We first tried hosted VLMs
    (Gemini / Groq) but hit dead ends: Groq has no vision
    model on the free tier, and Gemini's generateContent is
    gated behind a fully-upgraded (non-trial) billing account.
    So we use a LOCAL engine instead: RapidOCR.

WHY RAPIDOCR:
    - Pure pip install, NO external binary (unlike Tesseract),
      NO API key, NO quota, NO network call — fully offline.
    - Runs on CPU via onnxruntime (already a transitive dep
      from NeMo/fastembed), so nothing heavy is added.
    - This is the "OCR" half of the dual-stage parsing paradigm
      from the workshop notes, done locally.
    Trade-off: it extracts TEXT (very well for slides/tables/
    labels); it does not "understand" a pure diagram the way a
    VLM would. Good fit for a text-heavy K8s slide/paper corpus.

FLOW:
    processor renders a PDF page to a PNG
      -> describe_image(png_bytes, context="file p.3")
      -> RapidOCR detects + recognises every text region
      -> lines joined into one blob -> chunked + embedded with
         the same Gemini embedder -> upserted into Qdrant

LOGIC:
    - Returns "" when no text is found / on failure, so the
      caller skips it just like a blank text page. One bad
      image must never kill an ingestion run.
    - Lazy singleton engine (loading the ONNX models is done
      once per process; mirrors embeddings.py).

MECHANISM:
    - PIL + numpy decode the PNG bytes to an RGB array (the
      shape RapidOCR expects).
    - RapidOCR() returns [ [box, text, confidence], ... ]; we
      keep the text fields, in reading order.
============================================================
"""

import io
import logfire

# Lazy singleton (loading ONNX detection+recognition models is not free)
_engine = None


def _get_engine():
    """Build the RapidOCR engine once per process."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
        logfire.info("RapidOCR ready (local ONNX OCR, CPU).")
    return _engine


def describe_image(image_bytes: bytes, mime_type: str = "image/png", context: str = "") -> str:
    """Image bytes -> extracted text via RapidOCR.

    Returns "" when the image has no readable text or on failure, so the
    caller can skip it just like a blank text page (fail soft, never
    crash the ingestion run).
    """
    with logfire.span("Vision OCR", context=context, mime=mime_type):
        try:
            import numpy as np
            from PIL import Image

            # Decode PNG bytes -> RGB ndarray (the shape RapidOCR wants)
            img = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))

            engine = _get_engine()
            result, _ = engine(img)  # result: [[box, text, conf], ...] or None

            if not result:
                logfire.info(f"Vision: no text found in image ({context}).")
                return ""

            # Keep the recognised text lines in reading order
            text = "\n".join(line[1] for line in result if len(line) > 1 and line[1]).strip()

            if not text:
                return ""

            logfire.info(f"Vision: extracted {len(text)} chars from image ({context}).")
            return text

        except Exception as e:
            # Fail soft: an unreadable image is skipped, not fatal.
            logfire.warning(f"Vision OCR failed for {context}: {e}")
            return ""
