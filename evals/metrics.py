"""
============================================================
FILE: evals/metrics.py
============================================================
WHAT:
    Phase 2 of evaluation — the metrics. Scores each
    enriched sample 0.0-1.0 on six dimensions. Five use an
    LLM "judge"; one (tool correctness) is pure math.

WHY:
    This is what "evaluation" really is: comparing the
    system's actual output against ground truth, dimension
    by dimension. We build the judges ourselves (instead of
    importing RAGAS) so you can SEE that each metric is just
    a focused question put to a judge LLM with a rubric.

FLOW:
    for each sample (with actual_response + actual_contexts):
      faithfulness   = judge(question, answer, contexts)
      relevancy      = judge(question, answer)
      correctness    = judge(answer, reference)
      ctx_precision  = judge(question, contexts)
      ctx_recall     = judge(reference, contexts)
      tool_correct   = jaccard(actual_tools, expected_tools)
    aggregate -> per-metric averages

LOGIC:
    - Judge = a SMALL fast model (llama-3.1-8b-instant) at
      temperature 0: scoring is a classification task, not
      creative writing — cheap + deterministic.
    - Each judge prompt states a clear rubric and asks for a
      SINGLE number 0.0-1.0. We parse it defensively (regex)
      because LLMs sometimes add words around the number.
    - Tool correctness needs no LLM: Jaccard = |intersection|
      / |union| of the tool sets. Instant + free.
    - A tiny delay between calls respects Groq's RPM limit.

MECHANISM:
    - ChatGroq directly (not the gateway) so eval runs are
      independent of the production path and its rate limits.
    - _judge_score() sends the prompt, extracts the first
      float in [0,1] from the reply.
============================================================
"""

import re
import time
from app.config import settings
from langchain_groq import ChatGroq

# Judge = small fast model, deterministic (temperature 0)
judge = ChatGroq(api_key=settings.GROQ_API_KEY, model="llama-3.1-8b-instant", temperature=0)

DELAY = 2  # seconds between judge calls (RPM buffer)


def _judge_score(prompt: str) -> float:
    """Send a scoring prompt to the judge, extract a float in [0,1]."""
    try:
        reply = judge.invoke(prompt).content.strip()
        # Grab the first number in the reply (defensive: LLMs add words)
        m = re.search(r"(\d*\.?\d+)", reply)
        if not m:
            return 0.0
        score = float(m.group(1))
        return max(0.0, min(1.0, score))  # clamp to [0,1]
    except Exception as e:
        print(f"      judge error: {e}")
        return 0.0


# ── The six metrics ───────────────────────────────────────────────────

def faithfulness(sample) -> float:
    """Is every claim in the answer supported by the retrieved context?
    (Low score = hallucination — the answer invents facts.)"""
    contexts = "\n---\n".join(sample["actual_contexts"])
    prompt = f"""You are a strict evaluation judge.
Score FAITHFULNESS: what fraction of the claims in the ANSWER are directly
supported by the CONTEXT? If the answer invents facts not in the context, score lower.

CONTEXT:
{contexts}

ANSWER:
{sample['actual_response']}

Reply with ONLY a number between 0.0 (fully hallucinated) and 1.0 (fully grounded)."""
    return _judge_score(prompt)


def answer_relevancy(sample) -> float:
    """Does the answer actually address the question asked?"""
    prompt = f"""You are a strict evaluation judge.
Score ANSWER RELEVANCY: how well does the ANSWER address the QUESTION?
An answer that is off-topic or answers a different question scores lower.

QUESTION:
{sample['question']}

ANSWER:
{sample['actual_response']}

Reply with ONLY a number between 0.0 (irrelevant) and 1.0 (perfectly on-topic)."""
    return _judge_score(prompt)


def answer_correctness(sample) -> float:
    """Does the answer factually match the ground-truth reference?"""
    prompt = f"""You are a strict evaluation judge.
Score ANSWER CORRECTNESS: how factually consistent is the ANSWER with the
REFERENCE (ground truth)? Reward matching facts, penalise contradictions or omissions.

REFERENCE (ground truth):
{sample['reference']}

ANSWER:
{sample['actual_response']}

Reply with ONLY a number between 0.0 (wrong) and 1.0 (factually identical)."""
    return _judge_score(prompt)


def context_precision(sample) -> float:
    """Are the retrieved chunks relevant to the question?
    (Grades the retriever + reranker: noise at the top = low score.)"""
    contexts = "\n---\n".join(sample["actual_contexts"])
    prompt = f"""You are a strict evaluation judge.
Score CONTEXT PRECISION: what fraction of the retrieved CONTEXT chunks are
actually relevant to answering the QUESTION? Irrelevant/noisy chunks lower the score.

QUESTION:
{sample['question']}

RETRIEVED CONTEXT:
{contexts}

Reply with ONLY a number between 0.0 (all noise) and 1.0 (all relevant)."""
    return _judge_score(prompt)


def context_recall(sample) -> float:
    """Do the retrieved chunks contain everything the reference needs?
    (Grades retrieval completeness: missed key chunk = low score.)"""
    contexts = "\n---\n".join(sample["actual_contexts"])
    prompt = f"""You are a strict evaluation judge.
Score CONTEXT RECALL: can the REFERENCE answer be fully supported by the
retrieved CONTEXT? If the context is missing information the reference needs, score lower.

REFERENCE (ground truth):
{sample['reference']}

RETRIEVED CONTEXT:
{contexts}

Reply with ONLY a number between 0.0 (nothing needed was retrieved) and 1.0 (everything present)."""
    return _judge_score(prompt)


def tool_correctness(sample) -> float:
    """Did the planner route to the right tool? Jaccard overlap — no LLM."""
    called = set(sample.get("actual_tools_called") or [])
    expected = set(sample.get("expected_tools") or [])
    union = len(called | expected)
    return round(len(called & expected) / union, 3) if union else 0.0


# ── Runner ────────────────────────────────────────────────────────────

METRICS = [
    ("faithfulness", faithfulness, True),
    ("answer_relevancy", answer_relevancy, True),
    ("answer_correctness", answer_correctness, True),
    ("context_precision", context_precision, True),
    ("context_recall", context_recall, True),
    ("tool_correctness", tool_correctness, False),  # no LLM
]


def run_all_metrics(dataset: dict) -> dict:
    """Score every valid sample on all six metrics. Returns per-metric averages
    and per-sample rows."""
    # Only score samples that got a real response in Phase 1
    samples = [s for s in dataset["rag_samples"] if s.get("actual_response", "").strip()]
    if not samples:
        raise ValueError("No samples with actual_response — run Phase 1 first.")

    per_sample = []
    for i, s in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] scoring: {s['question'][:50]}...")
        row = {"question": s["question"][:55]}
        for name, fn, uses_llm in METRICS:
            row[name] = fn(s)
            if uses_llm:
                time.sleep(DELAY)  # RPM buffer between judge calls
        per_sample.append(row)

    # Averages across samples
    averages = {}
    for name, _, _ in METRICS:
        vals = [r[name] for r in per_sample]
        averages[name] = round(sum(vals) / len(vals), 3) if vals else 0.0

    return {"per_sample": per_sample, "averages": averages}