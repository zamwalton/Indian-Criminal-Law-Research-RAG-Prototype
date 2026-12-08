"""Evaluate shared retrieval, gating, and optional local-model groundedness."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "gold_chunks.jsonl"
DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.jsonl"
DEFAULT_BASELINE = PROJECT_ROOT / "config" / "regression_baseline.json"

from src.retrieval_service import RetrievalService


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON Lines records from a file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(
    questions: list[dict[str, Any]],
    service: RetrievalService,
    *,
    top_k: int = 5,
    check_groundedness: bool = False,
    ollama_model: str = "qwen3.5:4b",
    ollama_timeout: int = 90,
    groundedness_timeout: int = 60,
) -> dict[str, Any]:
    """Measure source/section retrieval, ranking, abstention, and optional support estimates."""
    source_hits = 0
    reciprocal_rank_total = 0.0
    relevant_questions = 0
    section_complete_hits = 0
    section_any_hits = 0
    section_relevant = 0
    expected_section_recall_total = 0.0
    section_failures: list[dict[str, Any]] = []
    expected_abstentions = 0
    expected_abstentions_correct = 0
    predicted_abstentions = 0
    correct_predicted_abstentions = 0
    grounded_claims = 0
    supported_claims = 0
    groundedness_questions = 0
    groundedness_errors = 0
    unsupported_claims: list[dict[str, Any]] = []
    retrieval_backend = service.retriever.backend

    for row in questions:
        question = str(row["question"])
        outcome = service.retrieve(question, {"top_k": top_k})
        retrieval_backend = outcome.retriever_used
        results = outcome.ranked_chunks
        expected_sources = {str(value) for value in row.get("expected_source_document_ids", [])}
        if expected_sources and not row.get("expect_abstention", False):
            relevant_questions += 1
            first_relevant_rank = next(
                (rank for rank, item in enumerate(results, start=1)
                 if str(item.get("source_document_id", "")) in expected_sources),
                None,
            )
            if first_relevant_rank is not None:
                source_hits += 1
                reciprocal_rank_total += 1.0 / first_relevant_rank

        expected_sections = {str(section) for section in row.get("expected_section_numbers", [])}
        found_section_pairs = {
            (str(item.get("source_document_id", "")), str(item.get("section_number", "")))
            for item in results
        }
        expected_section_pairs = {
            (source_id, section)
            for source_id in expected_sources
            for section in expected_sections
        }
        if expected_sections:
            section_relevant += 1
            if not expected_sources:
                section_failures.append(
                    {
                        "question": question,
                        "reason": "Expected sections are labeled without expected source document IDs.",
                        "expected_section_numbers": sorted(expected_sections),
                        "missing_section_numbers": sorted(expected_sections),
                        "missing_section_pairs": [],
                    }
                )
            else:
                found_expected_pairs = expected_section_pairs & found_section_pairs
                missing_section_pairs = expected_section_pairs - found_section_pairs
                expected_section_recall_total += len(found_expected_pairs) / len(expected_section_pairs)
                section_any_hits += int(bool(found_expected_pairs))
                section_complete_hits += int(not missing_section_pairs)
                if missing_section_pairs:
                    section_failures.append(
                        {
                            "question": question,
                            "expected_section_pairs": [
                                {"source_document_id": source_id, "section_number": section}
                                for source_id, section in sorted(expected_section_pairs)
                            ],
                            "retrieved_expected_section_pairs": [
                                {"source_document_id": source_id, "section_number": section}
                                for source_id, section in sorted(found_expected_pairs)
                            ],
                            "missing_section_pairs": [
                                {"source_document_id": source_id, "section_number": section}
                                for source_id, section in sorted(missing_section_pairs)
                            ],
                        }
                    )

        expected_abstain = bool(row.get("expect_abstention", False))
        predicted_abstain = not outcome.accepted_chunks
        if expected_abstain:
            expected_abstentions += 1
            expected_abstentions_correct += int(predicted_abstain)
        if predicted_abstain:
            predicted_abstentions += 1
            correct_predicted_abstentions += int(expected_abstain)

        if not outcome.scope_warning:
            answer = service.answer(
                question,
                outcome,
                generate=check_groundedness and bool(outcome.accepted_chunks),
                model=ollama_model,
                ollama_timeout=ollama_timeout,
                check_groundedness=check_groundedness,
                groundedness_timeout=groundedness_timeout,
            )
            check = answer.groundedness
            if check_groundedness and check:
                if check.get("status") == "checked":
                    groundedness_questions += 1
                    grounded_claims += int(check.get("claim_count") or 0)
                    supported_claims += int(check.get("supported_claim_count") or 0)
                    for claim in check.get("claims") or []:
                        if isinstance(claim, dict) and not claim.get("supported", False):
                            unsupported_claims.append(
                                {
                                    "question": question,
                                    "claim": claim.get("claim", ""),
                                    "evidence_markers": claim.get("evidence_markers") or [],
                                    "reason": claim.get("reason", ""),
                                    "invalid_or_uncited_markers": claim.get("invalid_or_uncited_markers") or [],
                                }
                            )
                elif check.get("status") == "error":
                    groundedness_errors += 1

    return {
        "questions": len(questions),
        "retrieval_backend": retrieval_backend,
        "top_k": top_k,
        "recall_at_k": source_hits / relevant_questions if relevant_questions else None,
        "mrr_at_k": reciprocal_rank_total / relevant_questions if relevant_questions else None,
        "section_hit_at_k": section_complete_hits / section_relevant if section_relevant else None,
        "expected_section_recall_at_k": (
            expected_section_recall_total / section_relevant if section_relevant else None
        ),
        "any_expected_section_hit_at_k": section_any_hits / section_relevant if section_relevant else None,
        "section_failures": section_failures,
        "abstain_precision": correct_predicted_abstentions / predicted_abstentions if predicted_abstentions else None,
        "confidence_gate_abstention_rate_for_expected_abstentions": (
            expected_abstentions_correct / expected_abstentions if expected_abstentions else None
        ),
        "groundedness_enabled": check_groundedness,
        "groundedness_questions": groundedness_questions if check_groundedness else None,
        "groundedness_claims_assessed": grounded_claims if check_groundedness else None,
        "supported_claims": supported_claims if check_groundedness else None,
        "claim_groundedness_rate": supported_claims / grounded_claims if grounded_claims else None,
        "groundedness_errors": groundedness_errors if check_groundedness else None,
        "unsupported_claims": unsupported_claims if check_groundedness else None,
        "note": (
            "Retrieval and abstention metrics use labeled questions. Claim groundedness, when enabled, is a local-model estimate; "
            "human review is required for citation support and legal answer correctness."
        ),
    }


def save_baseline(path: Path, report: dict[str, Any], questions_path: Path) -> None:
    """Record a reviewed hybrid run as the regression baseline, with question-set provenance."""
    baseline = {
        key: value
        for key, value in report.items()
        if key not in {
            "note",
            "groundedness_enabled",
            "groundedness_questions",
            "groundedness_claims_assessed",
            "supported_claims",
            "claim_groundedness_rate",
            "groundedness_errors",
            "unsupported_claims",
            "any_expected_section_hit_at_k",
            "section_failures",
        }
    }
    baseline["baseline_recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    baseline["questions_path"] = str(questions_path.resolve())
    baseline["questions_sha256"] = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    baseline["baseline_note"] = "Recorded explicitly with --record-baseline after human review."
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrieval-mode",
        choices=("hybrid", "pgvector", "embeddings", "lexical", "auto"),
        default="hybrid",
        help="Hybrid uses PostgreSQL vector and full-text search. Legacy modes are for development comparisons.",
    )
    parser.add_argument("--check-groundedness", action="store_true", help="Generate in-scope answers with Ollama and estimate claim support.")
    parser.add_argument("--ollama-model", default="qwen3.5:4b")
    parser.add_argument("--ollama-timeout", type=int, default=90)
    parser.add_argument("--groundedness-timeout", type=int, default=60)
    parser.add_argument("--record-baseline", action="store_true", help="Save this hybrid run as the regression baseline after review.")
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if args.ollama_timeout < 1 or args.groundedness_timeout < 1:
        parser.error("Ollama timeouts must be positive.")
    if args.record_baseline and args.retrieval_mode != "hybrid":
        parser.error("--record-baseline requires --retrieval-mode hybrid.")

    chunks = load_jsonl(args.chunks)
    questions = load_jsonl(args.questions)
    service = RetrievalService(chunks, mode=args.retrieval_mode, query_origin="evaluator")
    report = evaluate(
        questions,
        service,
        top_k=args.top_k,
        check_groundedness=args.check_groundedness,
        ollama_model=args.ollama_model,
        ollama_timeout=args.ollama_timeout,
        groundedness_timeout=args.groundedness_timeout,
    )
    if args.record_baseline:
        save_baseline(args.baseline_path, report, args.questions)
        report["baseline_recorded"] = True
        report["baseline_path"] = str(args.baseline_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
