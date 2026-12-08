"""Unit tests for ranking/abstention metrics and CI regression comparisons."""

from __future__ import annotations

import unittest

from eval.check_regression import compare_metrics
from eval.run_eval import evaluate
from src.retrieval_service import AnswerResult, RetrievalResult


class FakeEvaluatorService:
    class Backend:
        backend = "hybrid"

    retriever = Backend()

    def __init__(self, outcomes: list[RetrievalResult]) -> None:
        self.outcomes = outcomes
        self.index = 0

    def retrieve(self, query: str, filters: dict) -> RetrievalResult:
        del query, filters
        result = self.outcomes[self.index]
        self.index += 1
        return result

    def answer(self, query: str, outcome: RetrievalResult, **kwargs) -> AnswerResult:
        del query, outcome, kwargs
        return AnswerResult(text="evidence only")


class GroundednessFakeEvaluatorService(FakeEvaluatorService):
    def answer(self, query: str, outcome: RetrievalResult, **kwargs) -> AnswerResult:
        del query, outcome, kwargs
        return AnswerResult(
            text="draft",
            groundedness={
                "status": "checked",
                "claim_count": 2,
                "supported_claim_count": 1,
                "claims": [
                    {"claim": "Supported claim", "supported": True, "evidence_markers": ["E1"], "reason": "ok"},
                    {"claim": "Unsupported claim", "supported": False, "evidence_markers": ["E2"], "reason": "Not in passage"},
                ],
            },
        )


def result(rows: list[dict], accepted: bool) -> RetrievalResult:
    return RetrievalResult(
        ranked_chunks=rows,
        accepted_chunks=rows if accepted else [],
        requested_mode="hybrid",
        retriever_used="hybrid",
        gate_decision="accept" if accepted else "abstain",
        gate_threshold=0.5,
    )


class EvaluationMetricTests(unittest.TestCase):
    def test_evaluator_reports_mrr_and_abstain_precision(self) -> None:
        questions = [
            {"question": "A", "expected_source_document_ids": ["a"]},
            {"question": "B", "expected_source_document_ids": ["b"]},
            {"question": "C", "expected_source_document_ids": [], "expect_abstention": True},
            {"question": "D", "expected_source_document_ids": ["d"]},
        ]
        service = FakeEvaluatorService([
            result([{"source_document_id": "a"}], True),
            result([{"source_document_id": "x"}, {"source_document_id": "b"}], True),
            result([], False),
            result([{"source_document_id": "d"}], False),
        ])

        metrics = evaluate(questions, service)  # type: ignore[arg-type]

        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["mrr_at_k"], (1 + 0.5 + 1) / 3)
        self.assertEqual(metrics["abstain_precision"], 0.5)
        self.assertEqual(metrics["confidence_gate_abstention_rate_for_expected_abstentions"], 1.0)

    def test_regression_comparison_uses_allowed_absolute_drop(self) -> None:
        current = {
            "recall_at_k": 0.98,
            "mrr_at_k": 0.95,
            "abstain_precision": 1.0,
            "section_hit_at_k": 0.95,
            "expected_section_recall_at_k": 0.97,
        }
        baseline = {
            "recall_at_k": 1.0,
            "mrr_at_k": 1.0,
            "abstain_precision": 1.0,
            "section_hit_at_k": 1.0,
            "expected_section_recall_at_k": 1.0,
        }

        comparison = compare_metrics(current, baseline, tolerance=0.05)

        self.assertTrue(all(item["passed"] for item in comparison))
        self.assertFalse(compare_metrics({**current, "mrr_at_k": 0.8}, baseline, tolerance=0.05)[1]["passed"])

    def test_evaluator_reports_unsupported_groundedness_claims(self) -> None:
        questions = [{"question": "A", "expected_source_document_ids": ["a"]}]
        service = GroundednessFakeEvaluatorService([result([{"source_document_id": "a"}], True)])

        metrics = evaluate(questions, service, check_groundedness=True)  # type: ignore[arg-type]

        self.assertEqual(metrics["groundedness_claims_assessed"], 2)
        self.assertEqual(metrics["supported_claims"], 1)
        self.assertEqual(metrics["unsupported_claims"], [{
            "question": "A",
            "claim": "Unsupported claim",
            "evidence_markers": ["E2"],
            "reason": "Not in passage",
            "invalid_or_uncited_markers": [],
        }])


if __name__ == "__main__":
    unittest.main()
