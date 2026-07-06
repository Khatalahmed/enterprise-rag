"""
============================================================
FILE: app/services/retrieval/ranking_service.py
============================================================
WHAT:
    The reranker. Takes the query + 15 raw candidate
    chunks from vector search -> returns the 5 BEST,
    re-scored by a local cross-encoder (FlashRank).

WHY:
    Vector search (bi-encoder + cosine) embeds query and
    documents SEPARATELY, then compares angles — fast but
    mathematically "fuzzy": relevant chunks can rank below
    irrelevant ones. A CROSS-ENCODER feeds query+document
    through one model TOGETHER (full self-attention between
    their tokens) — far more precise, but too slow to scan
    a whole database. Two-stage solution:
      stage 1: bi-encoder searches 166 points -> top 15
      stage 2: cross-encoder re-scores 15 -> top 5
    Local dev uses FlashRank (free, tiny, ONNX). Production
    would use Jina/Cohere rerankers (workshop's own plan).

FLOW:
    retriever node
        -> search_enterprise_knowledge(query, 15) [stage 1]
        -> rerank_documents(query, texts, top_n=5) [stage 2]
            -> wrap each text as {id, text} passage
            -> RerankRequest(query, passages)
            -> ranker.rerank() -> sorted by new score desc
            -> return top 5 texts
        -> responder gets ONLY the 5 best as LLM context

LOGIC:
    - Lazy singleton (_ranker): the ONNX model downloads/
      loads on FIRST use only, then is reused. Also ensures
      logfire.configure() has already run by then.
    - Empty input -> empty output (no work, no crash).
    - FAILURE FALLBACK: if reranking dies, return the
      first top_n docs in ORIGINAL Qdrant order — user
      still gets an answer, quality degrades gracefully.
      (Same philosophy as qdrant_service returning [].)

MECHANISM:
    - FlashRank runs ms-marco-MiniLM cross-encoder as a
      quantized ONNX model — CPU-fast, no GPU, no API,
      no rate limits, ~35MB download on first run.
    - Timing measured manually (time.time()) and logged:
      reranking latency is a number you WATCH in prod.
============================================================
"""

import time
import logfire
from flashrank import Ranker, RerankRequest

# Lazy singleton — model loads on first use, then reused
_ranker = None


def _get_ranker() -> Ranker:
    """Initialize FlashRank lazily (downloads the ONNX model on first call)."""
    global _ranker
    if _ranker is None:
        logfire.info("Initializing FlashRank cross-encoder locally...")
        try:
            # Dedicated cache dir (avoids permission issues in production)
            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            _ranker = Ranker()  # fall back to default cache location
    return _ranker


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """Stage-2 precision: re-score candidates with a cross-encoder,
    return the top_n best texts (or original order if reranking fails)."""
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"[Reranker] Sending {len(documents)} docs to FlashRank cross-encoder...")

    try:
        ranker = _get_ranker()

        # FlashRank wants passages as {id, text} dicts
        passages = [{"id": i, "text": doc} for i, doc in enumerate(documents)]

        request = RerankRequest(query=query, passages=passages)
        results = ranker.rerank(request)  # sorted: best score first

        reranked_docs = [res["text"] for res in results[:top_n]]

        duration = time.time() - start_time
        top_score = results[0]["score"] if results else "N/A"
        logfire.info(f"[Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")

        return reranked_docs

    except Exception as e:
        # GRACEFUL DEGRADATION: keep original Qdrant order —
        # a worse answer beats no answer.
        logfire.error(f"[Reranker] Semantic reranking failed: {e}")
        return documents[:top_n]