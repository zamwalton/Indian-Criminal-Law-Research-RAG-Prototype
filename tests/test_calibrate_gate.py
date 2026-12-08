"""Tests for confidence threshold metrics and configuration handling."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.calibrate_gate import DEFAULT_QUESTIONS, choose_threshold, load_jsonl, question_scope_category, score_threshold
from src.retrieval import confidence_gate_threshold


class CalibrateGateTests(unittest.TestCase):
    """Verify threshold sweep metrics, selection constraints, and config loading."""

    def test_scope_category_infers_existing_abstention_labels(self) -> None:
        """Keep current broad out-of-scope questions usable without rewriting labels."""
        self.assertEqual(question_scope_category({"expect_abstention": True}), "out_of_scope")
        self.assertEqual(question_scope_category({"expect_abstention": False}), "in_scope")
        self.assertEqual(
            question_scope_category({"expect_abstention": True, "scope_category": "near_scope"}),
            "near_scope",
        )

    def test_active_question_set_has_all_three_scope_categories(self) -> None:
        """Require near-scope examples in the benchmark before calibration."""
        questions = load_jsonl(DEFAULT_QUESTIONS)
        categories = {question_scope_category(row) for row in questions}

        self.assertGreaterEqual(len(questions), 30)
        self.assertEqual(categories, {"in_scope", "near_scope", "out_of_scope"})

    def test_threshold_metrics_measure_support_abstentions_and_coverage(self) -> None:
        """Count section mismatches as unsupported and expected abstentions as correct."""
        questions = [
            {
                "expected_source_document_ids": ["bns-2023"],
                "expected_section_numbers": ["303"],
                "expect_abstention": False,
            },
            {
                "expected_source_document_ids": ["bnss-2023"],
                "expected_section_numbers": ["35"],
                "expect_abstention": False,
            },
            {"expected_source_document_ids": [], "expect_abstention": True},
        ]
        ranked = [
            [{"retrieval_score": 0.9, "source_document_id": "bns-2023", "section_number": "303"}],
            [{"retrieval_score": 0.8, "source_document_id": "bnss-2023", "section_number": "36"}],
            [],
        ]

        metrics = score_threshold(questions, ranked, 0.5)

        self.assertEqual(metrics["accepted"], 2)
        self.assertEqual(metrics["abstained"], 1)
        self.assertEqual(metrics["answer_precision_proxy"], 0.5)
        self.assertEqual(metrics["abstain_precision"], 1.0)
        self.assertAlmostEqual(metrics["coverage"], 2 / 3)

    def test_threshold_choice_maximizes_coverage_subject_to_both_targets(self) -> None:
        """Reject a high-coverage threshold if either precision target fails."""
        sweep = [
            {"threshold": 0.2, "coverage": 0.9, "answer_precision_proxy": 0.8, "abstain_precision": 1.0},
            {"threshold": 0.4, "coverage": 0.7, "answer_precision_proxy": 0.96, "abstain_precision": 0.85},
            {"threshold": 0.6, "coverage": 0.5, "answer_precision_proxy": 1.0, "abstain_precision": 0.95},
        ]

        selected = choose_threshold(sweep, 0.95, 0.8)

        self.assertEqual(selected["threshold"], 0.4)

    def test_threshold_choice_prefers_stricter_gate_when_coverage_ties(self) -> None:
        """Keep the strongest confidence gate when multiple values cover the same questions."""
        sweep = [
            {"threshold": 0.2, "coverage": 0.7, "answer_precision_proxy": 0.96, "abstain_precision": 0.9},
            {"threshold": 0.5, "coverage": 0.7, "answer_precision_proxy": 0.96, "abstain_precision": 0.9},
        ]

        selected = choose_threshold(sweep, 0.95, 0.8)

        self.assertEqual(selected["threshold"], 0.5)

    def test_calibrated_threshold_is_loaded_for_its_backend(self) -> None:
        """Use a saved calibrated value rather than the provisional hybrid default."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "thresholds.json"
            config_path.write_text(
                json.dumps({"retrieval_mode": "hybrid", "threshold": 0.42, "status": "calibrated"}),
                encoding="utf-8",
            )
            with patch("src.retrieval.CONFIDENCE_CONFIG_PATH", config_path):
                self.assertEqual(confidence_gate_threshold("hybrid"), 0.42)


if __name__ == "__main__":
    unittest.main()
