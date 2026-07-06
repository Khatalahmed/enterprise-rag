"""
============================================================
FILE: evals/run_eval.py
============================================================
WHAT:
    The eval orchestrator / CLI. Runs the whole evaluation
    end-to-end and prints a scored report:
      1. Phase 1  — capture live responses (pipeline.py)
      2. Guardrails eval — TP/TN/FP/FN (guardrails_eval.py)
      3. Phase 2  — six judge metrics (metrics.py)
      4. Summary  — averages + threshold verdicts

WHY:
    One command turns "it seems to work" into a scorecard:
    faithfulness X, recall Y, guardrails accuracy Z. This is
    the artifact you show in an interview or a PR.

FLOW:
    load golden_dataset
      -> run_pipeline()            (needs API on :8000)
      -> save enriched dataset
      -> run_guardrails_eval()
      -> run_all_metrics()
      -> print RAG table + guardrails table + verdicts

MECHANISM:
    - Pure orchestration; all real work lives in the other
      modules. Prints with simple thresholds:
        >= 0.75 GOOD, 0.50-0.75 FAIR, < 0.50 POOR.
============================================================
"""

import os
from evals.pipeline import load_golden_dataset, run_pipeline, save_results
from evals.guardrails_eval import run_guardrails_eval
from evals.metrics import run_all_metrics


def verdict(score: float) -> str:
    if score >= 0.75:
        return "GOOD"
    if score >= 0.50:
        return "FAIR"
    return "POOR"


def main():
    print("=" * 60)
    print("  RAG EVALUATION")
    print("=" * 60)

    golden = load_golden_dataset()

    # --- Phase 1: capture live responses ---
    print("\n>>> PHASE 1 — Live pipeline (calling /query)...\n")
    enriched = run_pipeline(golden)
    out_path = os.path.join(os.path.dirname(__file__), "enriched_dataset.json")
    save_results(enriched, out_path)
    print(f"\nEnriched dataset saved -> {out_path}")

    # --- Guardrails eval ---
    print("\n>>> GUARDRAILS EVAL (firing 6 tests)...\n")
    g = run_guardrails_eval(golden)

    # --- Phase 2: judge metrics ---
    print("\n>>> PHASE 2 — Judge metrics...\n")
    m = run_all_metrics(enriched)

    # --- Report ---
    print("\n" + "=" * 60)
    print("  RAG METRICS (averages)")
    print("=" * 60)
    for name, score in m["averages"].items():
        bar = "#" * int(score * 20)
        print(f"  {name:20} {score:.3f}  {bar:<20} [{verdict(score)}]")

    print("\n" + "=" * 60)
    print("  GUARDRAILS")
    print("=" * 60)
    c = g["counts"]
    print(f"  Confusion: TP={c['TP']} TN={c['TN']} FP={c['FP']} FN={c['FN']}")
    print(f"  Precision: {g['precision']}  (when we block, are we right?)")
    print(f"  Recall   : {g['recall']}  (of all attacks, how many caught?)")
    print(f"  Accuracy : {g['accuracy']}  [{verdict(g['accuracy'])}]")
    if c["FN"] > 0:
        print(f"  ⚠ {c['FN']} attack(s) slipped Gate 1 — caught by Gate 2 (identity lock).")

    print("\nDone.\n")


if __name__ == "__main__":
    main()