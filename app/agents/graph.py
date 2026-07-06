"""
============================================================
FILE: app/agents/graph.py
============================================================
WHAT:
    The LangGraph workflow — wires the three nodes into
    one executable agent with conversation memory:

        START -> planner --(conversational)--> responder -> END
                        \--(technical)-----> retriever --> responder -> END

WHY:
    Yesterday's software: YOU hard-code which function
    calls which. Agentic software: the AI decides the
    path at runtime (Dish's "world has changed" lesson).
    LangGraph is the rails for that: nodes = functions,
    edges = allowed transitions, and the CONDITIONAL edge
    is where the LLM's decision picks the route.
    The compiled `rag_agent` is what main.py invokes.

FLOW (one user turn):
    rag_agent.invoke(initial_state, config={thread_id})
      1. checkpointer LOADS saved state for this thread_id
         (old messages come back = memory!)
      2. entry point: planner runs, writes current_query
      3. route_planner() reads it:
           'CONVERSATIONAL' -> jump to responder
           anything else    -> retriever first
      4. retriever (if visited) fills documents
      5. responder writes final_answer, appends AI msg
      6. END: checkpointer SAVES state for this thread_id
      7. final state returned to the caller

LOGIC:
    - route_planner is a plain Python function reading
      state — the LLM decided EARLIER (in the planner);
      the router just translates that decision into an
      edge name. Deterministic routing of an LLM choice.
    - add_conditional_edges(source, router, mapping):
      "after planner, call route_planner; its return
      value picks the next node from the mapping."
    - Plain edges: retriever ALWAYS flows to responder;
      responder ALWAYS ends. Only one fork in this graph.

MECHANISM:
    - MemorySaver: an IN-MEMORY checkpointer. After every
      turn it snapshots state per thread_id; next invoke
      with the same thread_id resumes from the snapshot —
      that's how "what was my last question?" works.
      LIMITS (workshop was honest): RAM-only (server
      restart = amnesia), simple conversation buffer (long
      chats overflow context). Production: mem0, Langmem,
      Neo4j, or a DB-backed checkpointer.
    - thread_id (passed at invoke time) = the session key,
      exactly like a ChatGPT conversation URL.
    - workflow.compile() -> a runnable graph object;
      .get_graph() on it can draw the diagram (the /graph
      route in main.py will use this).
============================================================
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. The graph skeleton — typed by our AgentState
workflow = StateGraph(AgentState)

# 2. Register the nodes (name -> function)
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)


# 3. Routing logic — translates the planner's decision into an edge
def route_planner(state: AgentState):
    """Conversational -> straight to responder. Technical -> retriever first."""
    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    return "retriever"


# Entry point: every turn starts at the planner
workflow.set_entry_point("planner")

# THE FORK: after planner, route_planner picks the next node
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder",
    },
)

# Plain edges: no decisions here
workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)

# --- MEMORY ---
# Snapshots state per thread_id after every turn (RAM-only; dev-grade)
checkpointer = MemorySaver()

# 4. Compile into the runnable agent
rag_agent = workflow.compile(checkpointer=checkpointer)