"""
============================================================
FILE: app/services/retrieval/embeddings.py
============================================================
WHAT:
    The embedding service. Converts text (chunks or user
    queries) into numeric vectors. Manages TWO models:
      PRIMARY : Gemini embedding API   (3072 dimensions)
      FALLBACK: all-mpnet-base-v2 local (768 dimensions)

WHY:
    Embeddings are how RAG "understands" meaning: similar
    text -> nearby vectors in space. Gemini gives the best
    quality but has free-tier rate limits; when we ingest
    58 noisy files we WILL hit them. A local sentence-
    transformer keeps the pipeline alive at zero cost.
    CRITICAL RULE: vectors of different dimensions cannot
    be compared (cosine similarity needs equal length), so
    one collection must use ONE model's vectors only.

FLOW:
    processor.py -> embed_texts(chunks)
        -> _init() picks the active model (once per process)
            -> _probe_gemini(): one test call
               reachable?  use Gemini
               not?        load local fallback
        -> texts split into batches of 50
        -> _embed_batch() per batch (with retry logic)
        -> list of vectors returned
    retriever (later) -> embed_query(question) same model.

LOGIC:
    - Lazy singleton: model chosen on FIRST use, then
      reused for the whole process (globals _active_model,
      _model_type).
    - Probe pattern: don't assume the API works — send one
      tiny call and see.
    - Exponential backoff on rate limits: wait 1s -> 2s ->
      4s -> then give up (4 attempts). Waiting longer each
      time gives the quota window a chance to reset.
    - Batching (50 at a time): fewer HTTP round trips, and
      failures only lose one batch, not everything.

MECHANISM:
    - langchain_google_genai.GoogleGenerativeAIEmbeddings:
      .embed_documents(list) for chunks, .embed_query(str)
      for single queries.
    - sentence_transformers.SentenceTransformer.encode()
      returns numpy arrays -> .tolist() for Qdrant.
    - Rate-limit detection: scan the error text for
      "429" / "rate" / "quota" / "resource_exhausted".
    - get_embedding_dim() tells processor.py what vector
      size to create the Qdrant collection with.
============================================================
"""

import time
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings

# Batch size: how many chunks per embedding API call
BATCH_SIZE = 50
# Vector dimensions — MUST match the model actually used
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768  # all-mpnet-base-v2

# Module-level singleton state (set once by _init, reused forever)
_active_model = None
_model_type: str | None = None  # "gemini" or "fallback"


# ── Model initialisation ──────────────────────────────────────────────

def _probe_gemini():
    """PROBE PATTERN: try ONE embed call to verify Gemini is reachable.
    Returns the model if healthy, None if not."""
    try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("probe")  # tiny test call — the health check
        logfire.info("Gemini embeddings ready (3072-dim).")
        return model
    except Exception as e:
        logfire.warning(f"Gemini probe failed: {e}. Will use sentence-transformers fallback.")
        return None


def _load_fallback():
    """Load the local model. Lazy import: sentence-transformers (+torch)
    is heavy — only load it if we actually need it."""
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    """LAZY SINGLETON: choose the embedding model once per process.
    Every public function calls this first; after the first call
    it's a no-op (the 'if already set: return' check)."""
    global _active_model, _model_type
    if _active_model is not None:
        return  # already initialised — do nothing

    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


# ── Public helpers ────────────────────────────────────────────────────

def get_embedding_dim() -> int:
    """WHY: processor.py must create the Qdrant collection with the
    RIGHT vector size — 3072 for Gemini, 768 for the fallback."""
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


# ── Batch embedding with retry ────────────────────────────────────────

def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed one batch. For Gemini: retry rate limits with
    exponential backoff (1s -> 2s -> 4s, 4 attempts total)."""
    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                # MECHANISM: rate-limit errors contain these markers
                is_rate_limit = any(
                    x in err for x in ("429", "rate", "quota", "resource_exhausted")
                )
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt  # 1, 2, 4 seconds
                    logfire.warning(
                        f"Gemini rate limit hit — retrying in {wait}s "
                        f"(attempt {attempt + 1}/4)."
                    )
                    time.sleep(wait)
                else:
                    # Not a rate limit, or out of attempts -> fail loudly
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise
        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")
    else:
        # Local model: no rate limits, just encode.
        # .tolist() converts numpy arrays -> plain lists for Qdrant.
        return _active_model.encode(batch, show_progress_bar=False).tolist()


# ── Public API ────────────────────────────────────────────────────────

def embed_query(query: str) -> list[float]:
    """Embed ONE string (the user's question, at retrieval time).
    MUST use the same model as ingestion — same vector space!"""
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed MANY strings (all chunks of a document), batch by batch."""
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        # Each batch = one visible span in the Logfire dashboard
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings