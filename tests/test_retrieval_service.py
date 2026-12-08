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


class FakeQueryStore:
    """Capture persisted query and answer records without PostgreSQL."""

    def __init__(self) -> None:
        self.created: dict | None = None
        self.completed: dict | None = None

    def create_query_log(self, **values: dict) -> int:
        self.created = values
        return 42

    def complete_query_log(self, query_log_id: int, **values: dict) -> None:
        self.completed = {"query_log_id": query_log_id, **values}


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

    def test_historical_code_aliases_abstain_without_search(self) -> None:
        """Recognize IPC and CrPC abbreviations absent from the supplied corpus."""
        for query in (
            "What does IPC section 302 prescribe?",
            "Under CrPC section 41, when may police arrest without a warrant?",
        ):
            with self.subTest(query=query):
                retriever = FakeRetriever(self.chunks)
                service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

                result = service.retrieve(query)

                self.assertIsNotNone(result.scope_warning)
                self.assertEqual(result.accepted_chunks, [])
                self.assertEqual(retriever.search_calls, 0)

    def test_case_law_queries_abstain_when_corpus_has_only_statutes(self) -> None:
        """Do not retrieve statute sections as substitutes for absent court decisions."""
        queries = (
            "What recent Supreme Court rulings interpret BNS section 304?",
            "What is the current Supreme Court position on BNSS section 479?",
            "How have recent courts applied BSA section 63?",
        )
        for query in queries:
            with self.subTest(query=query):
                retriever = FakeRetriever(self.chunks)
                service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

                result = service.retrieve(query)

                self.assertIsNotNone(result.scope_warning)
                self.assertEqual(retriever.search_calls, 0)

    def test_amendment_status_question_abstains_without_updated_source(self) -> None:
        """Require an amended or consolidated version before answering status questions."""
        retriever = FakeRetriever(self.chunks)
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("Have later amendments changed the current status of BNS section 106(2)?")

        self.assertIsNotNone(result.scope_warning)
        self.assertEqual(retriever.search_calls, 0)

    def test_state_notification_question_abstains_without_notification_source(self) -> None:
        """Do not substitute a central statute section for an absent state notification."""
        retriever = FakeRetriever(self.chunks)
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("What state-specific Maharashtra notification modifies BNSS arrest procedure?")

        self.assertIsNotNone(result.scope_warning)
        self.assertEqual(retriever.search_calls, 0)

    def test_scope_guard_allows_case_law_when_judgment_is_indexed(self) -> None:
        """Use judgment retrieval when the corpus actually contains judgment records."""
        judgment_chunks = self.chunks + [
            {
                "chunk_id": "case-para-1",
                "source_document_id": "sc-judgment-2026",
                "official_title": "Supreme Court judgment",
                "document_type": "judgment",
                "text": "A fictional test judgment passage.",
            }
        ]
        retriever = FakeRetriever(judgment_chunks)
        service = RetrievalService(judgment_chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("What recent Supreme Court rulings interpret BNS section 304?")

        self.assertIsNone(result.scope_warning)
        self.assertEqual(retriever.search_calls, 1)

    def test_scope_guard_allows_amendment_status_with_updated_source_metadata(self) -> None:
        """Permit status checks when a source explicitly records its amended version."""
        updated_chunks = [dict(row, source_version="Consolidated as amended through 2026") for row in self.chunks]
        retriever = FakeRetriever(updated_chunks)
        service = RetrievalService(updated_chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("Have later amendments changed the current status of BNS section 106(2)?")

        self.assertIsNone(result.scope_warning)
        self.assertEqual(retriever.search_calls, 1)

    def test_scope_guard_allows_notification_when_notification_source_is_indexed(self) -> None:
        """Permit notification questions when a notification record is in the corpus."""
        notification_chunks = self.chunks + [
            {
                "chunk_id": "mh-notification-1",
                "source_document_id": "mh-notification-2026",
                "official_title": "Maharashtra Gazette Notification 2026",
                "document_type": "notification",
                "text": "A fictional test notification passage.",
            }
        ]
        retriever = FakeRetriever(notification_chunks)
        service = RetrievalService(notification_chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("What state-specific Maharashtra notification modifies arrest procedure?")

        self.assertIsNone(result.scope_warning)
        self.assertEqual(retriever.search_calls, 1)

    def test_unknown_filter_is_rejected(self) -> None:
        """Fail clearly when a caller supplies a filter that is not implemented."""
        service = RetrievalService(self.chunks, mode="embeddings", retriever=FakeRetriever(self.chunks))

        with self.assertRaisesRegex(ValueError, "Unsupported retrieval filter"):
            service.retrieve("Explain BNS section 303", {"document_type": "statute"})

    def test_model_failure_is_reported_without_returning_a_draft(self) -> None:
        """Keep the retrieved evidence available when the optional model fails."""
        service = RetrievalService(self.chunks, mode="embeddings", retriever=FakeRetriever(self.chunks))
        query = "Explain the theft rule in the supplied corpus."
        retrieval = service.retrieve(query)

        with patch("src.retrieval_service.ask_ollama", side_effect=RuntimeError("Ollama unavailable")):
            answer = service.answer(query, retrieval, generate=True)

        self.assertIsNone(answer.text)
        self.assertIn("Ollama unavailable", answer.warning or "")

    def test_retrieval_and_answer_are_saved_to_query_log(self) -> None:
        retriever = FakeRetriever(self.chunks)
        store = FakeQueryStore()
        retriever.store = store
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever, query_origin="app")

        retrieval = service.retrieve("Explain BNS section 303", {"top_k": 1})
        answer = service.answer("Explain BNS section 303", retrieval)

        self.assertEqual(retrieval.query_log_id, 42)
        self.assertEqual(store.created["query"], "Explain BNS section 303")
        self.assertEqual(store.created["filters"]["top_k"], 1)
        self.assertEqual(store.created["ranked_chunks"][0]["chunk_id"], "bns-303")
        self.assertEqual(store.created["query_origin"], "app")
        self.assertEqual(store.completed["query_log_id"], 42)
        self.assertEqual(store.completed["answer"], answer.text)

    def test_scope_abstention_is_saved_as_the_answer(self) -> None:
        retriever = FakeRetriever(self.chunks)
        store = FakeQueryStore()
        retriever.store = store
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)

        result = service.retrieve("What are the latest income tax rates?")

        self.assertEqual(result.gate_decision, "abstain")
        self.assertEqual(store.completed["answer"], result.scope_warning)

    def test_optional_groundedness_is_attached_to_answer_log(self) -> None:
        retriever = FakeRetriever(self.chunks)
        store = FakeQueryStore()
        retriever.store = store
        service = RetrievalService(self.chunks, mode="embeddings", retriever=retriever)
        retrieval = service.retrieve("Explain BNS section 303")
        check = {"status": "checked", "claim_count": 1, "supported_claim_count": 1, "groundedness_rate": 1.0}

        with patch("src.retrieval_service.ask_ollama", return_value="A supported answer [E1]."), patch(
            "src.retrieval_service.check_claim_groundedness", return_value=check
        ):
            answer = service.answer(
                "Explain BNS section 303",
                retrieval,
                generate=True,
                check_groundedness=True,
            )

        self.assertEqual(answer.groundedness, check)
        self.assertEqual(store.completed["groundedness"], check)

    def test_exact_section_fallback_skips_groundedness(self) -> None:
        """Do not send source-only fallback text to the claims checker."""
        service = RetrievalService(self.chunks, mode="embeddings", retriever=FakeRetriever(self.chunks))
        retrieval = service.retrieve("Explain BNS section 303")

        with patch(
            "src.retrieval_service.ask_ollama",
            side_effect=RuntimeError("structured response unavailable"),
        ), patch(
            "src.retrieval_service.check_claim_groundedness",
            side_effect=AssertionError("fallback text must not be checked"),
        ):
            answer = service.answer(
                "Explain BNS section 303",
                retrieval,
                generate=True,
                check_groundedness=True,
            )

        self.assertFalse(answer.generated)
        self.assertIsNone(answer.groundedness)
        self.assertIn("section text", (answer.warning or "").casefold())


if __name__ == "__main__":
    unittest.main()
