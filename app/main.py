"""
============================================================
FILE: app/main.py
============================================================
WHAT:
    The FastAPI backend — wraps the compiled rag_agent in
    an HTTP API with three routes:
      GET  /       -> health check ("is it live?")
      GET  /graph  -> PNG diagram of the agent workflow
      POST /query  -> THE route: run one chat turn
    Now protected by NeMo guardrails as GATE 1.

WHY:
    The agent is a Python object; the outside world speaks
    HTTP. Routes are the doors into our functions. The UI
    POSTs to /query. Security is layered here: every
    request passes through GATE 1 (NeMo guardrails) BEFORE
    reaching GATE 2 (the RAG graph) — blocked messages
    never spend tokens or hit the vector DB. This is the
    "guardrails between user and LLM" architecture from
    the opening diagram.

FLOW (one /query call):
    Streamlit/Swagger POSTs {q, thread_id}
      -> GATE 1: guard(q)
           fired?  return canned safe reply, SKIP the graph
           clean?  continue
      -> GATE 2: rag_agent.invoke(...) runs the full graph:
         planner -> [retriever] -> responder
      -> respond with:
         answer          (final_answer)
         thought_process (plan breadcrumbs — which route!)
         status, sources (retrieved docs, for citations)

LOGIC:
    - logfire.configure() FIRST, before importing agent
      modules: module-level code emits spans at import
      time — configure late and you lose them.
    - initialize_rails() runs ONCE at startup (expensive:
      loads FastEmbed + compiles Colang), reused per request.
    - QueryRequest (pydantic): FastAPI validates the JSON
      body — wrong shape = automatic 422.
    - thread_id defaults to "default_user": same id = same
      memory thread (like one ChatGPT conversation).
    - try/except returns a POLITE error answer — a chat UI
      should apologize, not show a stack trace.

MECHANISM:
    - uvicorn runs this: `uvicorn app.main:app --reload`
      (module path app/main.py : variable named `app`).
    - guard() = NeMo rails gate (Phase 16). Defense layer 1.
      (Layer 2 = identity lock in responder's system prompt.)
    - /graph uses rag_agent.get_graph().draw_mermaid_png().
    - /docs (free from FastAPI) = Swagger UI for testing.
============================================================
"""

# CRITICAL: configure logfire BEFORE importing app modules,
# so spans from module-level code are captured from the start.
import logfire
from dotenv import load_dotenv

load_dotenv()
logfire.configure(service_name="enterprise-rag-api", send_to_logfire="if-token-present")
# Now safe to import the agent + guardrails (their imports emit spans)
from fastapi import FastAPI, Response, Depends, HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional

from app.config import settings
from app.agents.graph import rag_agent
from app.guardrails.rails import initialize_rails, guard


app = FastAPI(title="Enterprise Agentic RAG API")

# --- API-KEY GATE (GATE 0, before guardrails) ---
# Bearer-token check on the sensitive routes. auto_error=False so a
# MISSING header reaches our code (-> clean 401) instead of FastAPI's
# default 403, and so Swagger still loads without a token.
_bearer = HTTPBearer(auto_error=False)


def require_api_key(credentials: HTTPAuthorizationCredentials = Security(_bearer)):
    """Dependency: enforce RAG_API_KEY when it is set; no-op when unset."""
    if not settings.RAG_API_KEY:
        return  # open mode (local dev) — warned loudly at startup
    if credentials is None or credentials.credentials != settings.RAG_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.on_event("startup")
def _startup():
    # Build the NeMo rails ONCE when the server boots (expensive:
    # loads FastEmbed + compiles Colang). Reused for every request.
    initialize_rails()
    if settings.RAG_API_KEY:
        logfire.info("API auth ENABLED: /query and /graph require the bearer token.")
    else:
        logfire.warning("RAG_API_KEY not set — /query is OPEN to anyone. Set it in production!")


class QueryRequest(BaseModel):
    """Shape of the POST /query body — FastAPI validates it for us."""
    q: str
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    """Health check — 'is the backend alive?'"""
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph", dependencies=[Depends(require_api_key)])
def get_graph_image():
    """Draw the agent's workflow as a PNG (LangGraph draws its own wiring)."""
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


@app.post("/query", dependencies=[Depends(require_api_key)])
def query(request: QueryRequest):
    """Run ONE chat turn: guardrails gate, then the agent graph, with memory."""
    q = request.q
    thread_id = request.thread_id

    # Fresh turn: the user's message enters the state.
    # (messages APPENDS via operator.add — old turns come
    # back from the checkpointer for this thread_id.)
    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
    }

    # Which conversation's memory to load/save
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # GATE 1: NeMo guardrails — block off-topic / jailbreaks / greetings
        # BEFORE the expensive RAG graph runs (tokens saved, attacks stopped).
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
            }

        # GATE 2: the LangGraph RAG pipeline (clean messages only)
        final_output = rag_agent.invoke(initial_state, config=config)

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),   # which route it took!
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),  # citations
        }
    except Exception as e:
        # A chat UI should apologize, not show a stack trace.
        logfire.error(f"Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while "
                      "processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": [],
        }