"""
============================================================
FILE: app/agents/nodes/retriever.py
============================================================
WHAT:
    The RETRIEVER node — the librarian. Runs ONLY for
    technical queries. Executes the two-stage retrieval
    (vector search -> cross-encoder rerank) and puts the
    winning chunks into state.documents.

WHY:
    The graph routes here only when the planner decided
    the question needs fresh documentation. Conversational
    turns NEVER touch this node — that's the token saving.
    The node itself owns NO search logic; it composes the
    two services from Phase 11. Nodes = thin orchestration,
    services = real work. Swap Qdrant or the reranker
    tomorrow, this file doesn't change.

FLOW:
    planner (technical) -> retrieve_node(state)
      -> query = state.current_query
         (the REFINED query the planner wrote, not the
          user's raw words!)
      -> stage 1: search_enterprise_knowledge(query, 15)
                  bi-encoder, wide net
      -> stage 2: rerank_documents(query, texts, top_n=5)
                  cross-encoder, precision pick
      -> prefix each chunk with "CONTENT: "
      -> write into state.documents
      -> graph continues -> responder builds the answer

LOGIC:
    - limit=15 then top_n=5: the two-stage funnel.
    - "CONTENT: " prefix: clean visual separator when the
      5 chunks get concatenated into the responder's
      prompt — the LLM sees clear document boundaries.
    - plan: state["plan"] + [...] — appends a breadcrumb
      to the journey log (note: manual append; only
      'messages' auto-appends via operator.add).

MECHANISM:
    - Nested logfire spans: "Knowledge Retrieval" wraps
      the whole node, "Semantic Reranking" nests inside —
      producing exactly the waterfall you saw in the
      workshop demo (search 15 -> rerank -> top 5).
============================================================
"""

import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """Two-stage retrieval for technical queries: search wide, rerank narrow."""

    # The planner's REFINED search query (not the user's raw words)
    query = state["current_query"]

    with logfire.span("Knowledge Retrieval"):
        # STAGE 1: bi-encoder vector search — wide net (15 candidates)
        logfire.info(f"Searching Qdrant for: {query}")
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        doc_contents = [doc["content"] for doc in raw_results]

        # STAGE 2: cross-encoder rerank — precision pick (top 5)
        with logfire.span("Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")

        # Boundary markers so the LLM sees where each document starts
        formatted_docs = [f"CONTENT: {doc}" for doc in reranked_contents]

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],  # breadcrumb
    }