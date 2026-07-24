"""
FILE: app/agents/nodes/retriever.py
The RETRIEVER node: two-stage retrieval (vector search, then
cross-encoder rerank). Also tags each kept chunk with its
source document name so the UI can cite sources and the LLM
can attribute its answer.
"""

import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """Two-stage retrieval; keep each chunk's source filename for citations."""
    query = state["current_query"]

    with logfire.span("Knowledge Retrieval"):
        logfire.info(f"Searching Qdrant for: {query}")
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        doc_contents = [doc["content"] for doc in raw_results]
        content_to_meta = {doc["content"]: doc for doc in raw_results}

        with logfire.span("Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")

        formatted_docs = []
        for content in reranked_contents:
            meta = content_to_meta.get(content, {})
            src = meta.get("source", "unknown")
            formatted_docs.append(f"[Source: {src}]\n{content}")

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
    }