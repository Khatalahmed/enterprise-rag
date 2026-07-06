"""
============================================================
FILE: app/agents/state.py
============================================================
WHAT:
    The AgentState — the shared memory object that flows
    through every node of the LangGraph workflow
    (planner -> retriever -> responder).

WHY:
    In an agentic system, information must FLOW between
    nodes. Each node is a function that receives the
    current state, does its work, and returns updates.
    Without a shared state, the responder would never
    know what the planner decided or what the retriever
    found. (Dish: "your brain always knows where your
    right hand is" — state is that body-awareness.)

FLOW:
    user question arrives (main.py)
      -> initial state created {messages, current_query,...}
      -> planner reads current_query, writes plan + status
      -> (if technical) retriever writes documents
      -> responder reads documents + messages,
         writes final_answer
      -> main.py returns final_answer to the user

LOGIC — each field:
    messages      : full conversation history. FOUR kinds
                    flow here: human (user), ai (assistant),
                    system (the "who you are" prompt), tool
                    (results from vector DB). This is what
                    memory is made of.
    current_query : the user's latest question.
    documents     : chunks the retriever fetched (empty
                    for conversational turns).
    plan          : what the planner decided (route info).
    status        : where we are / what happened — shows
                    up in traces and the UI.
    final_answer  : the responder's output — what the
                    user actually sees.

MECHANISM:
    - TypedDict: a plain dict with declared keys/types —
      LangGraph's native state format (cheap, serializable,
      checkpointable).
    - Annotated[List[dict], operator.add] on messages:
      THE key trick. When a node returns
      {"messages": [new_msg]}, LangGraph uses operator.add
      to APPEND to existing messages instead of REPLACING
      them. Every other field is overwritten; messages
      accumulate. That accumulation IS the conversation
      memory.
============================================================
"""

from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    # Annotated + operator.add => new messages are APPENDED to
    # history, not replaced. This accumulation is the memory.
    messages: Annotated[List[dict], operator.add]
    current_query: str      # the user's latest question
    documents: List[str]    # chunks fetched by the retriever
    plan: List[str]         # the planner's routing decision
    status: str             # progress marker (traces + UI)
    final_answer: str       # what the user finally sees