"""Offline tests for marker validation in the optional local groundedness check."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from src.groundedness import check_claim_groundedness


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class GroundednessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.answer = "The section provides a definition [E1]."
        self.evidence = [{"source_document_id": "bns-2023", "section_number": "2", "text": "The section defines the term."}]

    def run_assessment(self, model_result: dict) -> dict:
        ollama_response = {"response": json.dumps(model_result)}
        with patch("src.groundedness.urlopen", return_value=FakeResponse(ollama_response)):
            return check_claim_groundedness(self.answer, self.evidence, "test-model")

    def test_supported_claim_with_real_marker_passes(self) -> None:
        result = self.run_assessment({
            "claims": [{
                "claim": "The section provides a definition.",
                "evidence_markers": ["E1"],
                "supported": True,
                "reason": "The passage states that it defines the term.",
            }]
        })

        self.assertEqual(result["status"], "checked")
        self.assertEqual(result["groundedness_rate"], 1.0)

    def test_model_cannot_validate_unknown_or_uncited_markers(self) -> None:
        result = self.run_assessment({
            "claims": [{
                "claim": "An unsupported claim.",
                "evidence_markers": ["E9"],
                "supported": True,
                "reason": "The model said this was supported.",
            }]
        })

        self.assertFalse(result["claims"][0]["supported"])
        self.assertEqual(result["claims"][0]["invalid_or_uncited_markers"], ["E9"])
        self.assertEqual(result["groundedness_rate"], 0.0)

    def test_malformed_model_response_fails_clearly(self) -> None:
        with patch("src.groundedness.urlopen", return_value=FakeResponse({"response": "not json"})):
            with self.assertRaisesRegex(RuntimeError, "invalid assessment JSON"):
                check_claim_groundedness(self.answer, self.evidence, "test-model")


if __name__ == "__main__":
    unittest.main()
