"""
============================================================
FILE: evals/ragas_eval.py
============================================================
WHAT:
    RAGAS evaluation (industry-standard). Runs Phase 1 to
    capture live responses, then scores 5 RAGAS metrics and
    prints them next to the custom judge's numbers.

WHY:
    RAGAS is the résumé-standard eval library; you already
    understand every metric from building your own judge.
    Running it also teaches two hard operational lessons:
      1. RAGAS fires many concurrent judge calls -> on a free
         tier you MUST pace + retry (Groq 6,000 TPM ceiling).
      2. Eval scores are only as good as the inputs. Earlier
         we truncated context to fit the rate limit and RAGAS
         faithfulness collapsed to 0.25; with FULL context it
         recovered to ~0.75 (matching the custom judge 0.82).
         So this file feeds FULL context and keeps sample
         count small to stay under the limit.

FLOW:
    load golden (first N_SAMPLES)
      -> run_pipeline(): capture live responses (API :8000)
      -> for each metric: score each sample one at a time,
         retrying on 429
      -> print RAGAS averages vs custom-judge reference

MECHANISM (rate-limit survival + fair inputs):
    - ragas_shim imported FIRST (fixes the vertexai import).
    - Judge = Groq 8b via OpenAI-compatible client + ragas
      llm_factory. Embeddings = local MiniLM (no API).
    - FULL context (5 chunks) so context-based metrics aren't
      starved; N_SAMPLES kept small so full context still
      fits under 6,000 TPM.
    - retry-with-backoff on HTTP 429 (40/80/120/160s).
============================================================
"""

import asyncio
import evals.ragas_shim  # MUST be before any ragas import
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall, AnswerCorrectness,
)

from app.config import settings
from evals.pipeline import load_golden_dataset, run_pipeline

# Small sample count + FULL context = fair inputs that still fit under Groq TPM
N_SAMPLES = 2
CONTEXT_TRUNCATE = 2000   # near-full chunks (NOT the 300 that starved faithfulness)
CONTEXT_LIMIT = 5         # ALL retrieved chunks
SAMPLE_DELAY = 8          # between per-sample scores
METRIC_COOLDOWN = 35      # between metrics (let the TPM window recover)

# Reference values from the custom LLM-judge (full context, for comparison)
CUSTOM_JUDGE = {
    "faithfulness": 0.817,
    "answer_relevancy": 0.883,
    "context_precision": 0.742,
    "context_recall": 0.800,
    "answer_correctness": 0.800,
}


def _build_judge():
    client = AsyncOpenAI(api_key=settings.GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    judge = llm_factory("llama-3.1-8b-instant", provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2", use_api=False)
    return judge, embeddings


def _prep(samples):
    """Keep FULL context (5 chunks) — truncation distorts context metrics."""
    out = []
    for s in samples:
        if not s.get("actual_response", "").strip():
            continue
        raw = s.get("actual_contexts") or s.get("relevant_contexts") or []
        s = {**s, "actual_contexts": [c[:CONTEXT_TRUNCATE] for c in raw[:CONTEXT_LIMIT]]}
        out.append(s)
    return out


async def _score_metric(metric, build_input, samples, name):
    """Score each sample one at a time, retrying on 429 rate limits."""
    print(f"  scoring {name}...")
    vals = []
    for i, s in enumerate(samples):
        if i > 0:
            await asyncio.sleep(SAMPLE_DELAY)
        for attempt in range(4):
            try:
                scores = await metric.abatch_score([build_input(s)])
                vals.append(float(scores[0].value))
                break
            except Exception as e:
                msg = str(e).lower()
                if "429" in msg or "rate" in msg:
                    wait = 40 * (attempt + 1)
                    print(f"    RETRY: rate limit — waiting {wait}s ({attempt+1}/4)...")
                    await asyncio.sleep(wait)
                else:
                    print(f"    error: {e}")
                    vals.append(0.0)
                    break
        else:
            print("    gave up -> 0.0")
            vals.append(0.0)
    return round(sum(vals) / len(vals), 3) if vals else 0.0


async def main():
    judge, emb = _build_judge()

    golden = load_golden_dataset()
    golden["rag_samples"] = golden["rag_samples"][:N_SAMPLES]
    print(f">>> Phase 1 — capturing {N_SAMPLES} live responses (API on :8000)...\n")
    enriched = run_pipeline(golden)
    samples = _prep(enriched["rag_samples"])
    if not samples:
        print("No samples captured — is the API running on :8000?")
        return

    print(f"\n>>> RAGAS scoring {len(samples)} samples (FULL context)...\n")
    results = {}

    results["faithfulness"] = await _score_metric(
        Faithfulness(llm=judge),
        lambda s: {"user_input": s["question"], "response": s["actual_response"],
                   "retrieved_contexts": s["actual_contexts"]},
        samples, "faithfulness")
    await asyncio.sleep(METRIC_COOLDOWN)

    results["answer_relevancy"] = await _score_metric(
        AnswerRelevancy(llm=judge, embeddings=emb),
        lambda s: {"user_input": s["question"], "response": s["actual_response"]},
        samples, "answer_relevancy")
    await asyncio.sleep(METRIC_COOLDOWN)

    results["context_precision"] = await _score_metric(
        ContextPrecision(llm=judge),
        lambda s: {"user_input": s["question"], "reference": s["reference"],
                   "retrieved_contexts": s["actual_contexts"]},
        samples, "context_precision")
    await asyncio.sleep(METRIC_COOLDOWN)

    results["context_recall"] = await _score_metric(
        ContextRecall(llm=judge),
        lambda s: {"user_input": s["question"], "reference": s["reference"],
                   "retrieved_contexts": s["actual_contexts"]},
        samples, "context_recall")
    await asyncio.sleep(METRIC_COOLDOWN)

    results["answer_correctness"] = await _score_metric(
        AnswerCorrectness(llm=judge, embeddings=emb),
        lambda s: {"user_input": s["question"], "response": s["actual_response"],
                   "reference": s["reference"]},
        samples, "answer_correctness")

    # Report — RAGAS vs custom judge, side by side
    print("\n" + "=" * 60)
    print(f"  RAGAS vs CUSTOM JUDGE  (RAGAS: {len(samples)} samples, full context)")
    print("=" * 60)
    print(f"  {'metric':22}{'RAGAS':>8}{'custom':>9}")
    print("  " + "-" * 39)
    for name, score in results.items():
        ref = CUSTOM_JUDGE.get(name, 0.0)
        print(f"  {name:22}{score:>8.3f}{ref:>9.3f}")
    print("\n  Close numbers = the two independent judges agree.")
    print("  Big gaps usually mean an input/methodology difference,")
    print("  not a bad RAG (see: truncated-context faithfulness).")


if __name__ == "__main__":
    asyncio.run(main())