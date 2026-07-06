"""
============================================================
FILE: app/guardrails/rails.py
============================================================
WHAT:
    The guardrails engine. Two functions:
      initialize_rails() - build the NeMo rails once at
                           app startup (a singleton)
      guard(message)     - run one user message through
                           the rails; report fired or not

WHY:
    colang_rules.py is just DATA (the rules). This file is
    the ENGINE that loads that data into NeMo and executes
    it. main.py calls guard() as GATE 1 — before the RAG
    graph — so blocked messages never reach the expensive
    pipeline.

FLOW:
    startup: initialize_rails()
      -> build a fast/cheap LLM for the gate (8b-instant)
      -> RailsConfig.from_content(colang, yaml)
      -> LLMRails(config, llm) -> store in _rails singleton

    per request: guard(message)
      -> _rails.generate(user message)
         (NeMo: embed msg -> similarity match example
          utterances -> if matched, run flow -> emit the
          canned bot response; else let its LLM answer)
      -> check if output contains a RAIL_INDICATOR phrase
      -> fired?  return (True, canned_response)
                 => main.py returns it, SKIPS the graph
         clean?  return (False, None)
                 => main.py proceeds to LangGraph

LOGIC:
    - Singleton (_rails): building NeMo rails is expensive
      (loads FastEmbed, compiles Colang). Do it ONCE at
      startup, reuse for every request.
    - TWO different LLMs by design (cost engineering):
        gate  = llama-3.1-8b-instant  (small, fast, cheap)
        RAG   = llama-3.3-70b-versatile (big, smart)
      Intent classification is easy — don't burn the big
      model on "is this a jailbreak?".
    - Fail-open: if rails aren't initialised, guard()
      returns (False, None) so the app still works (a
      broken gate must not take the whole service down).

MECHANISM:
    - RailsConfig.from_content(): build config from our
      in-memory strings (no config files on disk).
    - LLMRails(config, llm=...): the passed llm OVERRIDES
      the YAML's placeholder model — so the gate runs on
      Groq, not OpenAI.
    - _rails.generate(messages=[...]) returns a dict
      {'role':'assistant','content':'...'}; we read
      'content' and scan for RAIL_INDICATORS to decide
      "did a rail fire?".
============================================================
"""

import logfire
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails

from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT, RAIL_INDICATORS


# Built once at startup, reused for every request
_rails: LLMRails | None = None


def initialize_rails() -> None:
    """Build the NeMo rails singleton at app startup.
    Uses a small fast model (8b-instant) for the gate — the heavy
    70b model is reserved for the actual RAG answers."""
    global _rails

    guard_llm = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model="llama-3.1-8b-instant",  # cheap intent classifier
        temperature=0,                 # deterministic gate
    )

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT,
    )

    # The passed llm OVERRIDES the YAML placeholder model
    _rails = LLMRails(config, llm=guard_llm)
    logfire.info("NeMo Guardrails initialised (llama-3.1-8b-instant).")


def guard(message: str) -> tuple[bool, str | None]:
    """Run a message through the rails gate.
    Returns:
      (True, canned_response) -> a rail fired; return this, skip RAG
      (False, None)           -> clean; proceed to the graph"""
    # Fail-open: broken gate must not kill the service
    if _rails is None:
        logfire.warning("Guardrails not initialised — skipping gate.")
        return False, None

    with logfire.span("Guardrails Check"):
        result = _rails.generate(messages=[{"role": "user", "content": message}])

        # NeMo returns {'role':'assistant','content':'...'}
        content = result.get("content", "") if isinstance(result, dict) else str(result)

        # A rail fired if the output contains one of our marker phrases
        fired = any(indicator in content for indicator in RAIL_INDICATORS)

        if fired:
            logfire.info(f"Guardrails FIRED | query='{message[:80]}'")
            return True, content

        logfire.info("Guardrails passed.")
        return False, None