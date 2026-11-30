"""Focused, offline unit tests for the shared retrieval service."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.retrieval_service import RetrievalService


class FakeRetriever:
    """Small deterministic backend used to test service orchestration."""

    backend = "embeddings"
    fallback_reason = None
    index_cache_hit = False

    def __init__(self, rows: list[dict], score: float = 0.8) -> None:
        self.rows = rows
        self.score = score
        self.search_calls = 0

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_document_ids: set[str] | None = None,
    ) -> list[dict]:
        self.search_calls += 1
        del query
        selected = [
            dict(row, retrieval_score=self.score, retrieval_backend=self.backend)
            for row in self.rows
            if source_document_ids is None or row.get("source_document_id") in source_document_ids
        ]
        return selected[:top_k]


class RetrievalServiceTests(unittest.TestCase):
    """Check shared filtering, confidence gating, and answer orchestration."""

    def setUp(self) -> None:
        self.chunks = [
            {
                "chunk_id": "bns-303",
                "source_document_id": "bns-2023",
                "official_title": "Bharatiya Nyaya Sanhita 2023",
                "section_number": "303",
                "document_type": "statute",
                "text": "Theft is defined in this section.",
            },
            {
                "chunk_id": "bnss-35",
                "source_document_id": "bnss-2023",
                "official_title": "Bharatiya Nagarik Suraksha Sanhita 2023",
                "section_number": "35",
                "document_type": "statute",
                "text": "Arrest without warrant is addressed here.",
            },
        ]

    def test_confident_result_is_returned_with_backend_and_gate(self) -> None:
        """Return scored chunks and make the selected backend and gate explicit."""
        retriever = FakeRetriever(self.chunks)
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("Explain BNS section 303", {"top_k": 1})

        self.assertEqual(result.retriever_used, "embeddings")
        self.assertEqual(result.gate_decision, "accept")
        self.assertEqual(len(result.ranked_chunks), 1)
        self.assertEqual(result.accepted_chunks, result.ranked_chunks)
        self.assertEqual(retriever.search_calls, 1)

    def test_low_confidence_result_abstains(self) -> None:
        """Do not pass a below-threshold result to answer generation."""
        retriever = FakeRetriever(self.chunks, score=0.59)
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("Explain BNS section 303")

        self.assertEqual(result.gate_decision, "abstain")
        self.assertEqual(result.ranked_chunks[0]["retrieval_score"], 0.59)
        self.assertEqual(result.accepted_chunks, [])

    def test_source_filter_is_applied_by_retriever(self) -> None:
        """Restrict ranked results to the requested source document."""
        service = RetrievalService(self.chunks, mode="lexical")

        result = service.retrieve(
            "What does BNS section 303 say about theft?",
            {"top_k": 5, "source_document_ids": {"bns-2023"}},
        )

        self.assertTrue(result.ranked_chunks)
        self.assertEqual(
            {row["source_document_id"] for row in result.ranked_chunks},
            {"bns-2023"},
        )

    def test_out_of_scope_question_abstains_without_search(self) -> None:
        """Report a corpus scope warning before consulting the retrieval backend."""
        retriever = FakeRetriever(self.chunks)
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("What are the latest income tax rates?")

        self.assertIsNotNone(result.scope_warning)
        self.assertEqual(result.gate_decision, "abstain")
        self.assertEqual(retriever.search_calls, 0)

    def test_unknown_filter_is_rejected(self) -> None:
        """Fail clearly when a caller supplies a filter that is not implemented."""
        service = RetrievalService(self.chunks, mode="embeddings", retriever=FakeRetriever(self.chunks))

        with self.assertRaisesRegex(ValueError, "Unsupported retrieval filter"):
            service.retrieve("Explain BNS section 303", {"document_type": "statute"})

    def test_model_failure_is_reported_without_returning_a_draft(self) -> None:
        """Keep the retrieved evidence available when the optional model fails."""
        service = RetrievalService(self.chunks, mode="embeddings", retriever=FakeRetriever(self.chunks))
        retrieval = service.retrieve("Explain BNS section 303")

        with patch("src.retrieval_service.ask_ollama", side_effect=RuntimeError("Ollama unavailable")):
            answer = service.answer("Explain BNS section 303", retrieval, generate=True)

        self.assertIsNone(answer.text)
        self.assertIn("Ollama unavailable", answer.warning or "")


if __name__ == "__main__":
    unittest.main()
