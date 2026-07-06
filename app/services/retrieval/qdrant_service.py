"""
============================================================
FILE: app/services/retrieval/qdrant_service.py
============================================================
WHAT:
    The search service. Takes a user's question (text) ->
    returns the top-N most semantically similar chunks
    from the Qdrant collection, with source + score.

WHY:
    This is the "R" in RAG — Retrieval. The agent's
    retriever node (coming in Phase 12) must not know
    HOW search works, only that it can ask for knowledge.
    Wrapping search in one function means we can later
    swap Qdrant for anything else without touching agents.

FLOW:
    retriever node -> search_enterprise_knowledge(query)
        -> embed_query(query): question -> 3072-dim vector
           (SAME model as ingestion — same vector space!)
        -> client.query_points(): Qdrant compares the
           query vector against all 166 stored vectors
           by cosine similarity, returns the closest N
        -> reshape into simple dicts:
           {content, source, score}
        -> retriever passes these to the reranker next

LOGIC:
    - limit=15 by default (the workshop fetched 15 raw
      candidates, then reranked down to the best 5 —
      "cast a wide net, then pick the pearls").
    - Failure returns [] instead of raising: a search
      outage should degrade the answer, not crash the
      whole request. (Compare: loaders re-raise. A missing
      document at INGESTION time is a data bug you must
      fix; a failed search at REQUEST time should still
      give the user a graceful reply.)

MECHANISM:
    - query_points() is Qdrant's modern search API.
    - with_payload=True: give back the stored metadata
      (the chunk text + source filename) — without it
      we'd get only IDs and scores.
    - score = cosine similarity (0..1, higher = closer
      in meaning). You saw 0.766 for the autoscale query.
============================================================
"""

import logfire
from qdrant_client import QdrantClient
from app.config import settings
from app.services.retrieval.embeddings import embed_query


# One client for the service (reused across requests)
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def search_enterprise_knowledge(query: str, limit: int = 15):
    """Semantic search: question in -> top-N chunks out ({content, source, score})."""
    try:
        # 1. Same embedding model as ingestion -> same vector space
        query_vector = embed_query(query)

        # 2. Cosine-similarity search across all stored points
        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,  # include chunk text + source metadata
        )

        # 3. Reshape into simple dicts the rest of the app understands
        results = []
        for res in response.points:
            results.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            })

        return results

    except Exception as e:
        # Graceful degradation: no search -> empty context,
        # the LLM will say "I don't have that information."
        logfire.error(f"Qdrant Search Failed: {e}")
        return []