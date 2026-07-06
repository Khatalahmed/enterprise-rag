"""
============================================================
FILE: app/agents/nodes/planner.py
============================================================
WHAT:
    The PLANNER node — the brain's first decision. Reads
    the conversation and decides ONE of two things:
      'CONVERSATIONAL' -> answer from memory, skip search
      <search query>   -> technical; retrieve documents

WHY:
    Not every message needs the vector database. "Hi, who
    are you?" answered via retrieval would waste tokens,
    time, and money. The planner is a router: cheap
    questions take the cheap path.
    BONUS JOB — QUERY REWRITING: for technical questions it
    outputs a REFINED search query (e.g. "how to auto scale
    pods on kubernetes" -> "Kubernetes autoscaling pods
    configuration"). Better query -> better retrieval.

FLOW:
    graph entry -> planner_node(state)
      -> rebuild conversation history as plain text
         (all messages EXCEPT the latest)
      -> prompt the LLM: history + latest message +
         "output ONLY 'CONVERSATIONAL' or a search query"
      -> decision == CONVERSATIONAL?
           state.current_query = 'CONVERSATIONAL'
           (graph routes -> responder directly)
         else:
           state.current_query = <refined search query>
           (graph routes -> retriever first)

LOGIC:
    - History excludes the last message ([:-1]) because the
      last one IS the current query — shown separately so
      the LLM can judge it against prior context.
    - "what was my last question?" is answerable ONLY from
      history -> CONVERSATIONAL.
    - Returns a PARTIAL state update (dict); LangGraph
      merges it into the full state.
    - LLM-AS-ROUTER: the AI decides which node runs next,
      instead of hard-coded keyword if/else.

MECHANISM:
    - LLM is now routed through the Portkey GATEWAY
      (get_langchain_llm) — fallback + cache + retry +
      per-feature observability. Still Groq models under
      the hood; Portkey sits in the middle.
    - .invoke(prompt).content.strip(): one LLM call, trim.
    - logfire.span wraps the decision -> visible as
      "Planner Decision" in the trace waterfall.
============================================================
"""

from app.agents.state import AgentState
from app.gateway.client import get_langchain_llm
import logfire

# The LLM behind the planner — now routed through the Portkey gateway
# (fallback + cache + retry + observability). feature="planner" tags
# these calls in the Portkey dashboard.
llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """Decide: answer from memory (CONVERSATIONAL) or search docs (query)."""

    # Rebuild readable history — everything EXCEPT the latest message
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    # The latest message = the current question being judged
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are an intelligent Assistant Planner.
    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST MESSAGE:
    "{user_message}"

    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be
       answered using ONLY the conversation history above (e.g., "what is my name"),
       respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that
       requires fresh documentation, output a refined search query.

    Output ONLY 'CONVERSATIONAL' or the search query.
    """

    with logfire.span("Planner Decision"):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}")

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    # Technical: current_query now holds the REFINED search query
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }