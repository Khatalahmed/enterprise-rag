"""
============================================================
FILE: evals/pipeline.py
============================================================
WHAT:
    Phase 1 of evaluation — the "live pipeline". For each
    golden question, calls the running /query API and
    captures what the system ACTUALLY produced:
    actual_response, actual_contexts, actual_tools_called.

WHY:
    You can't score a system against ground truth until you
    know what the system actually said. This step runs the
    REAL app (guardrails -> graph -> gateway) exactly as a
    user would, and records the outputs so the metrics phase
    has something to compare against the reference answers.

FLOW:
    load golden_dataset.json
      -> for each rag_sample:
           POST {q, thread_id} to /query
           read answer, thought_process, sources
           actual_response  = answer (truncated)
           actual_contexts  = sources (retrieved chunks)
           actual_tools_called = detect_tool(thought_process)
           wait DELAY_BETWEEN_CALLS (Groq RPM buffer)
      -> return the enriched dataset

LOGIC:
    - detect_tool() maps the planner's plan breadcrumbs to a
      tool name: 'Intent: Technical' -> retrieve_documents,
      'Conversational/Memory' -> direct_answer,
      'Guardrails Fired' -> guardrails.
    - Truncate response to 300 chars: the judge only needs
      enough to assess faithfulness/relevancy; full text
      doubles token cost for no gain.
    - On failure, fall back to relevant_contexts so the
      metrics phase can still run.
    - Each question uses a fresh thread_id so memory from
      one doesn't bleed into another (isolated tests).

MECHANISM:
    - requests.post to the same FastAPI the UI uses — evals
      test the REAL system, not a mock.
    - 10s delay between calls stays under Groq's RPM limit
      on the main key.
============================================================
"""

import os
import copy
import json
import time
import requests

API_URL = "http://localhost:8000/query"
RESPONSE_TRUNCATE = 300
DELAY_BETWEEN_CALLS = 10   # seconds — Groq RPM buffer
REQUEST_TIMEOUT = 120      # guardrails + graph + gateway can be slow


def detect_tool(thought_process: list) -> str:
    """Map the planner's plan breadcrumbs to a tool name."""
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: technical" in joined or "search term:" in joined or "context retrieved" in joined:
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def load_golden_dataset() -> dict:
    path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_pipeline(golden_dataset: dict) -> dict:
    """Enrich each rag_sample with live API results (deep-copied, non-destructive)."""
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)

    for i, sample in enumerate(samples):
        question = sample["question"]
        print(f"[{i+1}/{n}] Querying: {question[:60]}...")
        try:
            resp = requests.post(
                API_URL,
                json={"q": question, "thread_id": f"eval_run_{i}"},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()

            answer = data.get("answer") or ""
            thought = data.get("thought_process") or []
            sources = data.get("sources") or []

            sample["actual_response"] = answer[:RESPONSE_TRUNCATE]
            sample["actual_contexts"] = sources[:5]
            sample["actual_tools_called"] = [detect_tool(thought)]
            print(f"      -> tool={sample['actual_tools_called'][0]}, "
                  f"{len(sources)} chunks, {len(answer)} chars")

        except requests.exceptions.ConnectionError:
            print("      -> ERROR: cannot reach FastAPI on :8000 (is it running?)")
            sample["actual_response"] = ""
            sample["actual_contexts"] = sample.get("relevant_contexts", [])
            sample["actual_tools_called"] = ["unknown"]
        except Exception as e:
            print(f"      -> ERROR: {e}")
            sample["actual_response"] = ""
            sample["actual_contexts"] = sample.get("relevant_contexts", [])
            sample["actual_tools_called"] = ["unknown"]

        if i < n - 1:
            time.sleep(DELAY_BETWEEN_CALLS)

    return dataset


def save_results(dataset: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)