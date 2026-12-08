"""PostgreSQL schema migration and idempotent corpus storage helpers."""

from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIGRATIONS_DIR = PROJECT_ROOT / "migrations"


def parse_date(value: object, field_name: str, record_id: str) -> date | None:
    """Normalize an optional ISO date and reject malformed non-empty values."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        if len(text) == 10:
            parsed = date.fromisoformat(text)
        elif len(text) > 10 and text[10] in {"T", " "}:
            parsed = datetime.fromisoformat(text).date()
        else:
            raise ValueError("Expected ISO date or date-time text.")
        return parsed
    except ValueError as exc:
        raise ValueError(f"Invalid {field_name} date for {record_id}: {text!r}") from exc


def corpus_fingerprint(chunks: list[dict[str, Any]]) -> str:
    """Hash stable chunk content and metadata while ignoring generated timestamps."""
    digest = hashlib.sha256()
    volatile = {"created_at", "ingested_at"}
    for row in sorted(chunks, key=lambda item: str(item.get("chunk_id", ""))):
        stable_row = {key: value for key, value in row.items() if key not in volatile}
        digest.update(json.dumps(stable_row, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def embedding_input_sha256(chunk: dict[str, Any]) -> str:
    """Hash the exact heading and passage text supplied to the embedding model."""
    embedding_text = f"{chunk.get('heading', '')}\n{chunk.get('text', '')}"
    return hashlib.sha256(embedding_text.encode("utf-8")).hexdigest()


def stale_embedding_chunk_ids(
    chunks: list[dict[str, Any]],
    stored_states: dict[str, dict[str, Any]],
    embedding_model: str,
) -> set[str]:
    """Select chunks with missing vectors or stale model, chunker, or input text."""
    stale: set[str] = set()
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "")
        state = stored_states.get(chunk_id)
        expected_version = str(chunk.get("chunking_version") or chunk.get("chunker_version") or "unknown")
        if (
            not state
            or state.get("embedding") is None
            or state.get("embedding_model") != embedding_model
            or state.get("chunking_version") != expected_version
            or state.get("chunk_text_sha256") != embedding_input_sha256(chunk)
        ):
            stale.add(chunk_id)
    return stale


def prepare_corpus_records(
    chunks: list[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    embedding_model: str,
    dimensions: int = 384,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate and map gold chunks into normalized document and chunk records."""
    if not chunks:
        raise ValueError("The gold corpus is empty; there is nothing to store.")
    if len(chunks) != len(embeddings):
        raise ValueError(f"Received {len(chunks)} chunks but {len(embeddings)} embeddings.")

    documents: dict[str, dict[str, Any]] = {}
    prepared_chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    chunk_specific_keys = {
        "chunk_id", "chunk_index", "chunker_version", "chunking_version", "heading", "section_number",
        "section_or_case_id", "text", "word_count", "created_at", "ingested_at",
    }

    for row, vector in zip(chunks, embeddings):
        chunk_id = str(row.get("chunk_id") or "").strip()
        source_id = str(row.get("source_document_id") or "").strip()
        text = str(row.get("text") or "").strip()
        if not chunk_id or not source_id or not text:
            raise ValueError("Each gold chunk must have a stable chunk_id, source_document_id, and non-empty text.")
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id in gold corpus: {chunk_id}")
        seen_chunk_ids.add(chunk_id)
        if len(vector) != dimensions:
            raise ValueError(f"Embedding for {chunk_id} has {len(vector)} dimensions; expected {dimensions}.")
        vector_values = [float(value) for value in vector]

        if source_id not in documents:
            documents[source_id] = {
                "source_document_id": source_id,
                "document_type": str(row.get("document_type") or "unknown"),
                "official_title": str(row.get("official_title") or row.get("title") or ""),
                "act_number": str(row.get("act_number") or ""),
                "neutral_citation": str(row.get("neutral_citation") or ""),
                "decision_date": parse_date(row.get("decision_date"), "decision_date", source_id),
                "effective_from": parse_date(row.get("effective_from"), "effective_from", source_id),
                "effective_to": parse_date(row.get("effective_to"), "effective_to", source_id),
                "source_url": str(row.get("source_url") or ""),
                "source_hash": str(row.get("content_sha256") or row.get("source_hash") or "") or None,
                "law_interpreted": str(row.get("law_interpreted") or ""),
                "jurisdiction": str(row.get("jurisdiction") or ""),
                "metadata": {key: value for key, value in row.items() if key not in chunk_specific_keys},
            }

        prepared_chunks.append(
            {
                "chunk_id": chunk_id,
                "source_document_id": source_id,
                "text": text,
                "heading": str(row.get("heading") or ""),
                "embedding": vector_values,
                "law_name": str(row.get("law_interpreted") or row.get("official_title") or row.get("title") or ""),
                "section": str(row.get("section_number") or row.get("section_or_case_id") or ""),
                "jurisdiction": str(row.get("jurisdiction") or ""),
                "effective_date": parse_date(row.get("effective_from"), "effective_from", chunk_id),
                "source_hash": str(row.get("content_sha256") or row.get("source_hash") or "") or None,
                "chunking_version": str(row.get("chunking_version") or row.get("chunker_version") or "unknown"),
                "embedding_model": embedding_model,
                "chunk_text_sha256": embedding_input_sha256(row),
                "metadata": {key: value for key, value in row.items() if key != "text"},
            }
        )

    return list(documents.values()), prepared_chunks


class PostgresStore:
    """Apply SQL migrations and upsert a versioned gold corpus into PostgreSQL."""

    DEFAULT_DSN = "postgresql://lawrag:lawrag-local@127.0.0.1:5432/lawrag"
    DIMENSIONS = 384
    INDEX_NAME = "default"

    def __init__(self, dsn: str | None = None, migrations_dir: str | Path | None = None) -> None:
        """Load optional PostgreSQL dependencies and connection settings."""
        try:
            import psycopg
            from pgvector import Vector
            from pgvector.psycopg import register_vector
            from psycopg.types.json import Jsonb
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL storage needs its optional packages. Install them with "
                "`python -m pip install -r requirements-pgvector.txt`."
            ) from exc

        self._psycopg = psycopg
        self._Vector = Vector
        self._register_vector = register_vector
        self._Jsonb = Jsonb
        self.dsn = dsn or os.environ.get("PGVECTOR_DSN", self.DEFAULT_DSN)
        self.migrations_dir = Path(migrations_dir or DEFAULT_MIGRATIONS_DIR)

    def connect(self) -> Any:
        """Open a psycopg connection to the configured local PostgreSQL instance."""
        return self._psycopg.connect(self.dsn)

    def create_query_log(
        self,
        *,
        query: str,
        filters: dict[str, Any],
        ranked_chunks: list[dict[str, Any]],
        retriever_used: str,
        gate_decision: str,
        gate_threshold: float,
        retrieval_latency_ms: float,
        query_origin: str = "app",
    ) -> int:
        """Persist one query, its retrieval result, and the confidence-gate decision."""
        scores = [
            {
                "chunk_id": str(row.get("chunk_id") or ""),
                "score": float(row.get("retrieval_score", 0.0)),
            }
            for row in ranked_chunks
        ]
        with self.connect() as connection:
            row = connection.execute(
                """INSERT INTO query_logs (
                       query_origin, query_text, filters, retrieved_chunk_ids,
                       retrieval_scores, retriever_used, gate_decision, gate_threshold,
                       retrieval_latency_ms
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   RETURNING query_log_id""",
                (
                    query_origin,
                    query,
                    self._Jsonb(filters),
                    [str(item.get("chunk_id") or "") for item in ranked_chunks],
                    self._Jsonb(scores),
                    retriever_used,
                    gate_decision,
                    float(gate_threshold),
                    max(float(retrieval_latency_ms), 0.0),
                ),
            ).fetchone()
        if not row:
            raise RuntimeError("PostgreSQL did not return the query log ID.")
        return int(row[0])

    def complete_query_log(
        self,
        query_log_id: int,
        *,
        answer: str | None,
        generated: bool,
        model: str | None,
        answer_latency_ms: float,
        groundedness: dict[str, Any] | None = None,
        warning: str | None = None,
    ) -> None:
        """Attach the displayed answer and optional groundedness result to a query log."""
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE query_logs SET
                       answer_text = %s,
                       answer_generated = %s,
                       answer_model = %s,
                       answer_latency_ms = %s,
                       groundedness = %s,
                       answer_warning = %s
                   WHERE query_log_id = %s""",
                (
                    answer,
                    bool(generated),
                    model,
                    max(float(answer_latency_ms), 0.0),
                    self._Jsonb(groundedness) if groundedness is not None else None,
                    warning,
                    query_log_id,
                ),
            )
            updated_rows = cursor.rowcount
        if updated_rows != 1:
            raise RuntimeError(f"Query log {query_log_id} was not found when saving its answer.")

    def migrate(self) -> list[str]:
        """Apply each numbered SQL migration once and return newly applied versions."""
        migration_files = sorted(self.migrations_dir.glob("[0-9][0-9][0-9]_*.sql"))
        if not migration_files:
            raise RuntimeError(f"No numbered SQL migrations found in {self.migrations_dir}.")

        applied_now: list[str] = []
        with self.connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS lawrag_schema_migrations (
                    version text PRIMARY KEY,
                    filename text NOT NULL,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )"""
            )
            applied = dict(connection.execute(
                "SELECT version, filename FROM lawrag_schema_migrations"
            ).fetchall())

            for migration_path in migration_files:
                version = migration_path.name[:3]
                if version in applied:
                    if applied[version] != migration_path.name:
                        raise RuntimeError(
                            f"Migration version {version} was recorded as {applied[version]}, "
                            f"but the local file is {migration_path.name}."
                        )
                    continue
                sql = migration_path.read_text(encoding="utf-8")
                try:
                    with connection.transaction():
                        connection.execute(sql, prepare=False)
                        connection.execute(
                            "INSERT INTO lawrag_schema_migrations (version, filename) VALUES (%s, %s)",
                            (version, migration_path.name),
                        )
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not apply PostgreSQL migration {migration_path.name}: {exc}"
                    ) from exc
                applied_now.append(migration_path.name)
        return applied_now

    def is_index_current(
        self,
        fingerprint: str,
        embedding_model: str,
        chunk_count: int,
        source_document_ids: Sequence[str],
    ) -> bool:
        """Return whether PostgreSQL already contains this exact indexed corpus version."""
        selected_sources = sorted(set(source_document_ids))
        with self.connect() as connection:
            state = connection.execute(
                """SELECT corpus_sha256, embedding_model, chunk_count, source_document_ids
                   FROM corpus_index_state WHERE index_name = %s""",
                (self.INDEX_NAME,),
            ).fetchone()
            if state != (fingerprint, embedding_model, chunk_count, selected_sources):
                return False
            stored_count, stale_count = connection.execute(
                """SELECT count(*), count(*) FILTER (
                       WHERE chunk_text_sha256 = '' OR embedding_model <> %s
                   )
                   FROM chunks WHERE source_document_id = ANY(%s)""",
                (embedding_model, selected_sources),
            ).fetchone()
        return stored_count == chunk_count and stale_count == 0

    def get_chunk_embedding_states(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Load saved vectors and their versions so unchanged chunk embeddings can be reused."""
        if not chunk_ids:
            return {}
        with self.connect() as connection:
            self._register_vector(connection)
            rows = connection.execute(
                """SELECT chunk_id, chunking_version, embedding_model,
                          chunk_text_sha256, embedding
                   FROM chunks WHERE chunk_id = ANY(%s)""",
                (list(chunk_ids),),
            ).fetchall()
        return {
            row[0]: {
                "chunking_version": row[1],
                "embedding_model": row[2],
                "chunk_text_sha256": row[3],
                "embedding": row[4],
            }
            for row in rows
        }

    def upsert_corpus(
        self,
        chunks: list[dict[str, Any]],
        embeddings: Sequence[Sequence[float]],
        embedding_model: str,
        fingerprint: str,
    ) -> dict[str, int | str]:
        """Upsert the full corpus snapshot, then remove rows absent from that snapshot."""
        documents, prepared_chunks = prepare_corpus_records(
            chunks,
            embeddings,
            embedding_model=embedding_model,
            dimensions=self.DIMENSIONS,
        )
        source_ids = sorted({row["source_document_id"] for row in prepared_chunks})
        chunk_ids = [row["chunk_id"] for row in prepared_chunks]

        document_sql = """INSERT INTO documents (
            source_document_id, document_type, official_title, act_number, neutral_citation,
            decision_date, effective_from, effective_to, source_url, source_hash,
            law_interpreted, jurisdiction, metadata
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source_document_id) DO UPDATE SET
            document_type = EXCLUDED.document_type,
            official_title = EXCLUDED.official_title,
            act_number = EXCLUDED.act_number,
            neutral_citation = EXCLUDED.neutral_citation,
            decision_date = EXCLUDED.decision_date,
            effective_from = EXCLUDED.effective_from,
            effective_to = EXCLUDED.effective_to,
            source_url = EXCLUDED.source_url,
            source_hash = EXCLUDED.source_hash,
            law_interpreted = EXCLUDED.law_interpreted,
            jurisdiction = EXCLUDED.jurisdiction,
            metadata = EXCLUDED.metadata,
            updated_at = now()"""
        chunk_sql = """INSERT INTO chunks (
            chunk_id, source_document_id, text, heading, embedding, law_name, section,
            jurisdiction, effective_date, source_hash, chunking_version, embedding_model,
            metadata, chunk_text_sha256
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (chunk_id) DO UPDATE SET
            source_document_id = EXCLUDED.source_document_id,
            text = EXCLUDED.text,
            heading = EXCLUDED.heading,
            embedding = EXCLUDED.embedding,
            law_name = EXCLUDED.law_name,
            section = EXCLUDED.section,
            jurisdiction = EXCLUDED.jurisdiction,
            effective_date = EXCLUDED.effective_date,
            source_hash = EXCLUDED.source_hash,
            chunking_version = EXCLUDED.chunking_version,
            embedding_model = EXCLUDED.embedding_model,
            chunk_text_sha256 = EXCLUDED.chunk_text_sha256,
            metadata = EXCLUDED.metadata"""

        stale_chunks_removed = 0
        stale_documents_removed = 0
        with self.connect() as connection:
            self._register_vector(connection)
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.executemany(
                        document_sql,
                        [
                            (
                                row["source_document_id"], row["document_type"], row["official_title"],
                                row["act_number"], row["neutral_citation"], row["decision_date"],
                                row["effective_from"], row["effective_to"], row["source_url"],
                                row["source_hash"], row["law_interpreted"], row["jurisdiction"],
                                self._Jsonb(row["metadata"]),
                            )
                            for row in documents
                        ],
                    )
                    cursor.executemany(
                        chunk_sql,
                        [
                            (
                                row["chunk_id"], row["source_document_id"], row["text"], row["heading"],
                                self._Vector(row["embedding"]), row["law_name"], row["section"],
                                row["jurisdiction"], row["effective_date"], row["source_hash"],
                                row["chunking_version"], row["embedding_model"], self._Jsonb(row["metadata"]),
                                row["chunk_text_sha256"],
                            )
                            for row in prepared_chunks
                        ],
                    )
                delete_cursor = connection.execute(
                    "DELETE FROM chunks WHERE chunk_id <> ALL(%s)",
                    (chunk_ids,),
                )
                stale_chunks_removed = max(delete_cursor.rowcount, 0)
                document_delete_cursor = connection.execute(
                    "DELETE FROM documents WHERE source_document_id <> ALL(%s)",
                    (source_ids,),
                )
                stale_documents_removed = max(document_delete_cursor.rowcount, 0)
                connection.execute(
                    """INSERT INTO corpus_index_state
                    (index_name, corpus_sha256, embedding_model, chunk_count, source_document_ids, updated_at)
                    VALUES (%s, %s, %s, %s, %s, now())
                    ON CONFLICT (index_name) DO UPDATE SET
                        corpus_sha256 = EXCLUDED.corpus_sha256,
                        embedding_model = EXCLUDED.embedding_model,
                        chunk_count = EXCLUDED.chunk_count,
                        source_document_ids = EXCLUDED.source_document_ids,
                        updated_at = now()""",
                    (self.INDEX_NAME, fingerprint, embedding_model, len(prepared_chunks), source_ids),
                )
        return {
            "documents_upserted": len(documents),
            "chunks_upserted": len(prepared_chunks),
            "stale_chunks_removed": stale_chunks_removed,
            "stale_documents_removed": stale_documents_removed,
        }
