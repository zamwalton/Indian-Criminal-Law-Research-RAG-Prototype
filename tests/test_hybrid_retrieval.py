"""Offline tests for hybrid SQL retrieval, law filters, and rank fusion."""

from __future__ import annotations

import unittest

from src.hybrid_retrieval import (
    HybridPgVectorRetriever,
    normalize_rrf_score,
    reciprocal_rank_fusion,
    resolve_source_filter,
)


class QueryVector(list):
    """List-like stand-in for a normalized embedding vector."""

    def tolist(self) -> list[float]:
        return list(self)


class FakeEncoder:
    """Return a deterministic query embedding without loading a model."""

    def encode(self, queries: list[str], **kwargs: object) -> list[QueryVector]:
        del queries, kwargs
        return [QueryVector([1.0, 0.0])]


class FakeCursor:
    """Return a predetermined hybrid-query result set."""

    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows

    def fetchall(self) -> list[tuple]:
        return self.rows


class FakeConnection:
    """Capture SQL and return fixed rows for an offline retriever test."""

    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows
        self.query = ""
        self.parameters: tuple = ()

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        del args

    def execute(self, query: str, parameters: tuple) -> FakeCursor:
        self.query = query
        self.parameters = parameters
        return FakeCursor(self.rows)


class FakeStore:
    """Provide a single fake database connection."""

    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    def connect(self) -> FakeConnection:
        return self.connection


class HybridRetrievalTests(unittest.TestCase):
    """Check RRF ordering and the PostgreSQL hybrid query contract."""

    def setUp(self) -> None:
        self.chunks = [
            {
                "chunk_id": "bns-303",
                "source_document_id": "bns-2023",
                "official_title": "Bharatiya Nyaya Sanhita 2023",
                "text": "Theft provision.",
            },
            {
                "chunk_id": "bnss-35",
                "source_document_id": "bnss-2023",
                "official_title": "Bharatiya Nagarik Suraksha Sanhita 2023",
                "text": "Arrest provision.",
            },
        ]

    def test_rrf_rewards_passages_found_by_both_searches(self) -> None:
        """A passage near the top of both lists outranks single-list results."""
        scores = reciprocal_rank_fusion(
            ["bns-303", "bns-304"],
            ["bns-303", "bns-351"],
            rrf_k=60,
        )

        self.assertGreater(scores["bns-303"], scores["bns-304"])
        self.assertEqual(normalize_rrf_score(scores["bns-303"], 60), 1.0)
        self.assertLess(normalize_rrf_score(scores["bns-304"], 60), 1.0)

    def test_named_law_becomes_a_source_metadata_filter(self) -> None:
        """Resolve a named BNS query to the corresponding source-document ID."""
        selected = resolve_source_filter("What does BNS say about theft?", self.chunks, None)

        self.assertEqual(selected, {"bns-2023"})
        self.assertEqual(
            resolve_source_filter("What does BNS say about theft?", self.chunks, {"bnss-2023"}),
            set(),
        )

    def test_hybrid_search_queries_both_indexes_and_returns_fused_scores(self) -> None:
        """Use vector and full-text SQL with the named-law filter and score the merged rows."""
        rows = [
            ("bns-303", {"source_document_id": "bns-2023", "section_number": "303"}, "Theft", 1, 1),
            ("bns-304", {"source_document_id": "bns-2023", "section_number": "304"}, "Snatching", 2, None),
        ]
        connection = FakeConnection(rows)
        retriever = HybridPgVectorRetriever.__new__(HybridPgVectorRetriever)
        retriever.chunks = self.chunks
        retriever.backend = "hybrid"
        retriever.encoder = FakeEncoder()
        retriever._Vector = QueryVector
        retriever._register_vector = lambda active_connection: None
        retriever.store = FakeStore(connection)
        retriever.rrf_k = 60
        retriever.candidate_k = 50
        retriever.reranker = None

        results = retriever.search("Explain BNS theft", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk_id"], "bns-303")
        self.assertEqual(results[0]["retrieval_backend"], "hybrid")
        self.assertEqual(results[0]["dense_rank"], 1)
        self.assertEqual(results[0]["lexical_rank"], 1)
        self.assertIn("websearch_to_tsquery", connection.query)
        self.assertIn("embedding <=>", connection.query)
        self.assertIn("search_vector @@", connection.query)
        self.assertIn("source_document_id = ANY(%s)", connection.query)
        self.assertIn(["bns-2023"], connection.parameters)


if __name__ == "__main__":
    unittest.main()
