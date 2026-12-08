"""Offline tests for normalized PostgreSQL corpus records and migrations."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import unittest

from src.postgres_store import (
    corpus_fingerprint,
    embedding_input_sha256,
    parse_date,
    prepare_corpus_records,
    stale_embedding_chunk_ids,
)


class PostgresStoreRecordTests(unittest.TestCase):
    """Validate data transformations without requiring a running PostgreSQL server."""

    def setUp(self) -> None:
        self.chunk = {
            "chunk_id": "bns-2023:0001",
            "source_document_id": "bns-2023",
            "document_type": "statute",
            "official_title": "Bharatiya Nyaya Sanhita 2023",
            "act_number": "45",
            "section_number": "303",
            "effective_from": "2024-07-01",
            "content_sha256": "abc123",
            "chunker_version": "legal-units-v2",
            "jurisdiction": "India",
            "heading": "Section 303",
            "text": "Theft is defined in this section.",
            "created_at": "2026-11-18T20:29:53+00:00",
        }
        self.embedding = [0.0] * 384

    def test_prepare_records_separates_document_and_chunk_metadata(self) -> None:
        """Map manifest fields and section metadata into typed store fields."""
        documents, chunks = prepare_corpus_records(
            [self.chunk], [self.embedding], embedding_model="test-model"
        )

        self.assertEqual(documents[0]["source_document_id"], "bns-2023")
        self.assertEqual(documents[0]["effective_from"], date(2024, 7, 1))
        self.assertEqual(chunks[0]["section"], "303")
        self.assertEqual(chunks[0]["law_name"], "Bharatiya Nyaya Sanhita 2023")
        self.assertEqual(chunks[0]["chunking_version"], "legal-units-v2")
        self.assertEqual(chunks[0]["embedding_model"], "test-model")
        self.assertEqual(chunks[0]["chunk_text_sha256"], embedding_input_sha256(self.chunk))
        self.assertEqual(chunks[0]["embedding"], self.embedding)
        self.assertNotIn("text", chunks[0]["metadata"])

    def test_invalid_dates_and_duplicate_ids_fail_clearly(self) -> None:
        """Reject malformed legal dates and unstable duplicate chunk identities."""
        with self.assertRaisesRegex(ValueError, "Invalid effective_from date"):
            parse_date("not-a-date", "effective_from", "bns-2023")
        with self.assertRaisesRegex(ValueError, "Duplicate chunk_id"):
            prepare_corpus_records(
                [self.chunk, self.chunk], [self.embedding, self.embedding], embedding_model="test-model"
            )

    def test_embedding_shape_is_validated(self) -> None:
        """Reject vectors that cannot fit the migrated vector column."""
        with self.assertRaisesRegex(ValueError, "expected 384"):
            prepare_corpus_records([self.chunk], [[0.0] * 10], embedding_model="test-model")

    def test_fingerprint_ignores_generated_timestamps(self) -> None:
        """Avoid rebuilding the vector index when only ingestion time changes."""
        later = dict(self.chunk, created_at="2026-11-30T12:00:00+00:00")
        self.assertEqual(corpus_fingerprint([self.chunk]), corpus_fingerprint([later]))

    def test_only_missing_or_changed_embedding_inputs_are_stale(self) -> None:
        stored = {
            "bns-2023:0001": {
                "chunking_version": "legal-units-v2",
                "embedding_model": "test-model",
                "chunk_text_sha256": embedding_input_sha256(self.chunk),
                "embedding": self.embedding,
            }
        }
        changed_text = dict(self.chunk, text="A revised theft definition.")
        missing = dict(self.chunk, chunk_id="bns-2023:0002")

        stale = stale_embedding_chunk_ids([self.chunk, changed_text, missing], stored, "test-model")

        self.assertEqual(stale, {"bns-2023:0001", "bns-2023:0002"})
        source_updated = dict(self.chunk, content_sha256="updated-source-hash")
        self.assertEqual(stale_embedding_chunk_ids([source_updated], stored, "test-model"), set())

    def test_model_and_chunker_changes_mark_embeddings_stale(self) -> None:
        state = {
            "bns-2023:0001": {
                "chunking_version": "old-version",
                "embedding_model": "old-model",
                "chunk_text_sha256": embedding_input_sha256(self.chunk),
                "embedding": self.embedding,
            }
        }
        self.assertEqual(
            stale_embedding_chunk_ids([self.chunk], state, "test-model"),
            {"bns-2023:0001"},
        )

    def test_migration_defines_vector_full_text_and_metadata_indexes(self) -> None:
        """Keep the SQL migration aligned with the phase-two schema requirements."""
        migration_path = Path(__file__).resolve().parents[1] / "migrations" / "001_postgres_corpus.sql"
        migration = migration_path.read_text(encoding="utf-8")
        for required in (
            "CREATE TABLE IF NOT EXISTS documents",
            "CREATE TABLE IF NOT EXISTS chunks",
            "embedding vector(384)",
            "search_vector tsvector GENERATED ALWAYS",
            "USING hnsw",
            "USING gin (search_vector)",
            "chunks_law_name_idx",
            "chunks_section_idx",
            "chunks_jurisdiction_idx",
            "chunks_effective_date_idx",
            "chunks_source_hash_idx",
            "chunks_chunking_version_idx",
            "chunks_embedding_model_idx",
        ):
            with self.subTest(required=required):
                self.assertIn(required, migration)
        incremental_migration = migration_path.with_name("002_chunk_text_hash.sql").read_text(encoding="utf-8")
        self.assertIn("chunk_text_sha256", incremental_migration)

    def test_query_log_migration_records_retrieval_and_answer_fields(self) -> None:
        migration_path = Path(__file__).resolve().parents[1] / "migrations" / "003_query_logs.sql"
        migration = migration_path.read_text(encoding="utf-8")
        for required in (
            "CREATE TABLE IF NOT EXISTS query_logs",
            "query_text text NOT NULL",
            "filters jsonb",
            "retrieved_chunk_ids text[]",
            "retrieval_scores jsonb",
            "retriever_used text NOT NULL",
            "gate_decision text NOT NULL",
            "retrieval_latency_ms double precision",
            "answer_text text",
            "groundedness jsonb",
        ):
            with self.subTest(required=required):
                self.assertIn(required, migration)


if __name__ == "__main__":
    unittest.main()
