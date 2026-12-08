"""Run hybrid retrieval evaluation and fail when required metrics regress."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import DEFAULT_BASELINE, DEFAULT_CHUNKS, DEFAULT_QUESTIONS, evaluate, load_jsonl
from src.retrieval_service import RetrievalService


REGRESSION_METRICS = (
    "recall_at_k",
    "mrr_at_k",
    "abstain_precision",
    "section_hit_at_k",
    "expected_section_recall_at_k",
)


def compare_metrics(
    current: dict[str, Any],
    baseline: dict[str, Any],
    tolerance: float = 0.05,
) -> list[dict[str, Any]]:
    """Return per-metric pass/fail comparisons using an absolute allowed drop."""
    if not 0 <= tolerance <= 1:
        raise ValueError("Tolerance must be between 0 and 1.")
    comparisons: list[dict[str, Any]] = []
    for metric in REGRESSION_METRICS:
        baseline_value = baseline.get(metric)
        current_value = current.get(metric)
        if not isinstance(baseline_value, (int, float)) or not isinstance(current_value, (int, float)):
            raise ValueError(f"Regression metric '{metric}' must be numeric in both baseline and current results.")
        minimum = max(float(baseline_value) - tolerance, 0.0)
        comparisons.append(
            {
                "metric": metric,
                "baseline": float(baseline_value),
                "current": float(current_value),
                "minimum_allowed": minimum,
                "passed": float(current_value) >= minimum,
            }
        )
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=0.05, help="Maximum allowed absolute metric drop from baseline.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if not 0 <= args.tolerance <= 1:
        parser.error("--tolerance must be between 0 and 1.")
    if not args.baseline.is_file():
        raise SystemExit(
            f"Regression baseline not found at {args.baseline}. First review and record the current hybrid result with "
            "`python eval/run_eval.py --retrieval-mode hybrid --record-baseline`."
        )
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if baseline.get("retrieval_backend") != "hybrid":
        raise SystemExit("Regression baseline must come from hybrid retrieval.")
    missing = [metric for metric in REGRESSION_METRICS if not isinstance(baseline.get(metric), (int, float))]
    if missing:
        raise SystemExit(
            f"Baseline is missing {', '.join(missing)}. Review the current benchmark, then record it with "
            "`python eval/run_eval.py --retrieval-mode hybrid --record-baseline`."
        )
    current_question_hash = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    if baseline.get("questions_sha256") != current_question_hash:
        raise SystemExit(
            "The evaluation question set differs from the recorded baseline. Review the changed labels, then record a new baseline explicitly."
        )
    if baseline.get("top_k") != args.top_k:
        raise SystemExit(
            f"Evaluation top-k ({args.top_k}) differs from the baseline ({baseline.get('top_k')}). Use the same top-k or record a reviewed baseline."
        )

    questions = load_jsonl(args.questions)
    chunks = load_jsonl(args.chunks)
    service = RetrievalService(chunks, mode="hybrid", query_origin="ci")
    current = evaluate(questions, service, top_k=args.top_k)
    comparisons = compare_metrics(current, baseline, tolerance=args.tolerance)
    report = {
        "status": "passed" if all(row["passed"] for row in comparisons) else "failed",
        "tolerance": args.tolerance,
        "baseline_path": str(args.baseline),
        "comparisons": comparisons,
        "current_metrics": current,
    }
    print(json.dumps(report, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
