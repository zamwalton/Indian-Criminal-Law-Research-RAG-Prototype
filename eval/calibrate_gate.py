"""Sweep hybrid confidence thresholds using labeled retrieval questions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval_service import RetrievalService
from src.retrieval import confidence_gate_threshold


DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.jsonl"
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "gold_chunks.jsonl"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "confidence_thresholds.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON Lines records from a file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_scope_category(row: dict[str, Any]) -> str:
    """Return an explicit scope category or infer broad scope from existing labels."""
    category = str(row.get("scope_category", "")).strip().lower()
    if category in {"in_scope", "near_scope", "out_of_scope"}:
        return category
    return "out_of_scope" if row.get("expect_abstention") else "in_scope"


def has_expected_evidence(question: dict[str, Any], results: list[dict[str, Any]]) -> bool:
    """Check source and, when labeled, section support for one retrieved answer."""
    expected_sources = {str(value) for value in question.get("expected_source_document_ids", [])}
    if not expected_sources:
        return False
    expected_sections = {str(value) for value in question.get("expected_section_numbers", [])}
    found_sources = {str(row.get("source_document_id", "")) for row in results}
    if not expected_sources & found_sources:
        return False
    if not expected_sections:
        return True
    expected_pairs = {(source_id, section) for source_id in expected_sources for section in expected_sections}
    found_pairs = {
        (str(row.get("source_document_id", "")), str(row.get("section_number", "")))
        for row in results
    }
    return bool(expected_pairs & found_pairs)


def score_threshold(
    questions: list[dict[str, Any]],
    ranked_by_question: list[list[dict[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    """Measure supported-answer precision proxy, abstain precision, and coverage."""
    if len(questions) != len(ranked_by_question):
        raise ValueError("Question labels and retrieval results must have the same length.")

    accepted_count = 0
    supported_answer_count = 0
    abstained_count = 0
    correct_abstention_count = 0
    relevant_count = 0
    relevant_accepted_count = 0

    for question, results in zip(questions, ranked_by_question):
        expected_abstention = bool(question.get("expect_abstention", False))
        expected_evidence = bool(question.get("expected_source_document_ids"))
        if expected_evidence and not expected_abstention:
            relevant_count += 1
        top_score = float(results[0].get("retrieval_score", 0.0)) if results else None
        accepted = top_score is not None and top_score >= threshold
        if accepted:
            accepted_count += 1
            supported = not expected_abstention and has_expected_evidence(question, results)
            supported_answer_count += int(supported)
            if expected_evidence and not expected_abstention:
                relevant_accepted_count += 1
        else:
            abstained_count += 1
            correct_abstention_count += int(expected_abstention)

    total = len(questions)
    return {
        "threshold": round(float(threshold), 6),
        "questions": total,
        "accepted": accepted_count,
        "abstained": abstained_count,
        "supported_answers": supported_answer_count,
        "answer_precision_proxy": supported_answer_count / accepted_count if accepted_count else None,
        "abstain_precision": correct_abstention_count / abstained_count if abstained_count else None,
        "coverage": accepted_count / total if total else None,
        "relevant_question_answer_coverage": relevant_accepted_count / relevant_count if relevant_count else None,
    }


def threshold_candidates(
    ranked_by_question: list[list[dict[str, Any]]],
    current_threshold: float,
) -> list[float]:
    """Build sweep points from the current threshold and observed top scores."""
    candidates = {0.0, 1.0, round(float(current_threshold), 6)}
    for results in ranked_by_question:
        if results:
            candidates.add(round(float(results[0].get("retrieval_score", 0.0)), 6))
    return sorted(candidates)


def choose_threshold(
    sweep: list[dict[str, Any]],
    minimum_answer_precision: float,
    minimum_abstain_precision: float,
) -> dict[str, Any] | None:
    """Choose the highest-coverage threshold that meets both precision targets."""
    eligible = [
        row
        for row in sweep
        if row["coverage"] is not None
        and row["coverage"] > 0
        and row["answer_precision_proxy"] is not None
        and row["answer_precision_proxy"] >= minimum_answer_precision
        and row["abstain_precision"] is not None
        and row["abstain_precision"] >= minimum_abstain_precision
    ]
    return max(eligible, key=lambda row: (row["coverage"], row["threshold"])) if eligible else None


def main() -> None:
    """Run a threshold sweep and optionally save a reviewed calibration result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-mode", choices=("hybrid", "pgvector", "embeddings", "lexical"), default="hybrid")
    parser.add_argument("--minimum-answer-precision", type=float, default=0.95)
    parser.add_argument("--minimum-abstain-precision", type=float, default=0.80)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--write-config", action="store_true", help="Write a threshold only when the question set is ready.")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if not 0 <= args.minimum_answer_precision <= 1:
        parser.error("--minimum-answer-precision must be between 0 and 1.")
    if not 0 <= args.minimum_abstain_precision <= 1:
        parser.error("--minimum-abstain-precision must be between 0 and 1.")

    questions = load_jsonl(args.questions)
    chunks = load_jsonl(args.chunks)
    service = RetrievalService(chunks, mode=args.retrieval_mode)
    ranked_by_question: list[list[dict[str, Any]]] = []
    scope_warnings = 0
    for row in questions:
        result = service.retrieve(row["question"], {"top_k": args.top_k})
        ranked_by_question.append(result.ranked_chunks)
        scope_warnings += int(bool(result.scope_warning))

    backend = service.retriever.backend
    current_threshold = confidence_gate_threshold(backend)
    candidates = threshold_candidates(ranked_by_question, current_threshold)
    sweep = [score_threshold(questions, ranked_by_question, value) for value in candidates]
    categories = {category: 0 for category in ("in_scope", "near_scope", "out_of_scope")}
    for row in questions:
        categories[question_scope_category(row)] += 1
    question_digest = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    ready = categories["in_scope"] > 0 and categories["near_scope"] > 0 and categories["out_of_scope"] > 0
    blockers = [category for category, count in categories.items() if count == 0]
    selected = (
        choose_threshold(sweep, args.minimum_answer_precision, args.minimum_abstain_precision)
        if ready
        else None
    )

    report: dict[str, Any] = {
        "retrieval_backend": backend,
        "score_name": "normalized_rrf_score" if backend == "hybrid" else "retrieval_score",
        "scope_question_counts": categories,
        "scope_warning_count": scope_warnings,
        "calibration_ready": ready,
        "readiness_blockers": blockers,
        "minimum_answer_precision_proxy": args.minimum_answer_precision,
        "minimum_abstain_precision": args.minimum_abstain_precision,
        "selected_threshold": selected,
        "threshold_sweep": sweep,
        "note": (
            "answer_precision_proxy measures retrieved-source/section support, not legal answer correctness. "
            "A human must review the question labels and generated answers."
        ),
    }

    if args.write_config:
        if not ready:
            report["config_written"] = False
            report["write_block_reason"] = "The labeled set must include in-scope, near-scope, and out-of-scope questions."
        elif selected is None:
            report["config_written"] = False
            report["write_block_reason"] = "No threshold met both configured precision targets."
        else:
            try:
                questions_path = str(args.questions.resolve().relative_to(PROJECT_ROOT))
            except ValueError:
                questions_path = str(args.questions.resolve())
            config = {
                "retrieval_mode": backend,
                "threshold": selected["threshold"],
                "status": "calibrated",
                "score_name": report["score_name"],
                "calibration_run": {
                    "run_at_utc": datetime.now(timezone.utc).isoformat(),
                    "questions_path": questions_path,
                    "questions_sha256": question_digest,
                    "question_count": len(questions),
                    "scope_question_counts": categories,
                    "top_k": args.top_k,
                    "minimum_answer_precision_proxy": args.minimum_answer_precision,
                    "minimum_abstain_precision": args.minimum_abstain_precision,
                    "metrics": selected,
                },
            }
            args.config.parent.mkdir(parents=True, exist_ok=True)
            args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            report["config_written"] = True
            report["config_path"] = str(args.config)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
