"""Local lexical retrieval with an optional SentenceTransformers/FAISS backend."""

from __future__ import annotations

import math
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
LOGGER = logging.getLogger(__name__)
LAW_ENDINGS = {"act", "code", "sanhita", "adhiniyam"}
GENERIC_LAW_WORDS = {"a", "an", "the", "this", "that", "said", "relevant", "applicable", "new", "old"}
LAW_REFERENCE_BOUNDARIES = {
    "about", "after", "against", "and", "by", "for", "from", "in", "into", "of", "on",
    "or", "s", "the", "to", "under", "what", "which", "who", "with",
}
SUPPORTED_LAW_ALIASES = {
    "bns",
    "bns act",
    "bharatiya nyaya sanhita",
    "bharatiya nyaya sanhita act",
    "bnss",
    "bnss act",
    "bharatiya nagarik suraksha sanhita",
    "bharatiya nagarik suraksha sanhita act",
    "bsa",
    "bsa act",
    "bharatiya sakshya adhiniyam",
}
LAW_SOURCE_ALIASES = {
    "bns-2023": ("bns", "bharatiya nyaya sanhita"),
    "bnss-2023": ("bnss", "bharatiya nagarik suraksha sanhita"),
    "bsa-2023": ("bsa", "bharatiya sakshya adhiniyam"),
}
INCOME_TAX_TOPIC_RE = re.compile(
    r"\b(?:income[\s-]*tax|tax\s+(?:slabs?|brackets?|rates?))\b", re.IGNORECASE
)


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def embedding_dimension(encoder: Any) -> int | None:
    """Support both the current and older SentenceTransformers method names."""
    current_method = getattr(encoder, "get_embedding_dimension", None)
    if callable(current_method):
        return current_method()
    return encoder.get_sentence_embedding_dimension()


def normalize_law_name(words: list[str]) -> str:
    normalized = [
        word for word in words
        if word not in GENERIC_LAW_WORDS and word not in LAW_ENDINGS and not word.isdigit()
    ]
    return " ".join(normalized)


def explicit_source_document_ids(query: str, chunks: list[dict[str, Any]]) -> set[str] | None:
    """Find corpus laws explicitly named in the question, if any."""
    normalized_query = " ".join(tokenize(query))
    available: dict[str, set[str]] = {}
    for row in chunks:
        source_id = str(row.get("source_document_id") or "").strip()
        if not source_id:
            continue
        aliases = available.setdefault(source_id, set())
        aliases.update(LAW_SOURCE_ALIASES.get(source_id, ()))
        title = str(row.get("official_title") or row.get("title") or "")
        title_name = normalize_law_name(tokenize(title))
        if title_name:
            aliases.add(title_name)

    matched: set[str] = set()
    for source_id, aliases in available.items():
        if any(
            re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_query)
            for alias in aliases
            if alias
        ):
            matched.add(source_id)
    return matched or None


def query_scope_warning(query: str, chunks: list[dict[str, Any]]) -> str | None:
    """Reject explicit references to laws/topics the indexed corpus does not cover."""
    tokens = tokenize(query)
    supported_names = set(SUPPORTED_LAW_ALIASES)
    for chunk in chunks:
        title = str(chunk.get("official_title") or chunk.get("title") or "")
        title_tokens = tokenize(title)
        if title_tokens:
            supported_names.add(normalize_law_name(title_tokens))

    normalized_query = " ".join(tokens)
    mentions_supported_law = any(
        re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_query)
        for alias in ("bns", "bnss", "bsa")
    ) or any(
        name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", normalized_query)
        for name in supported_names
        if len(name.split()) > 1
    )

    if INCOME_TAX_TOPIC_RE.search(query) and not mentions_supported_law:
        return (
            "This question is about income-tax rates, but this corpus contains criminal-law "
            "statutes only (BNS, BNSS, and BSA). No passages were returned."
        )

    unsupported_refs: list[str] = []
    for end, token in enumerate(tokens):
        if token not in LAW_ENDINGS:
            continue
        start = end - 1
        while start >= 0 and end - start <= 6 and tokens[start] not in LAW_REFERENCE_BOUNDARIES:
            start -= 1
        candidate = normalize_law_name(tokens[start + 1 : end + 1])
        if not candidate or candidate in supported_names:
            continue
        unsupported_refs.append(candidate)

    if unsupported_refs:
        name = unsupported_refs[0]
        return (
            f"The question names '{name}', which is not in this corpus. "
            "The indexed collection covers the BNS, BNSS, and BSA only."
        )

    return None


class Retriever:
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    DEFAULT_FAISS_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "index" / "faiss"

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        mode: str = "auto",
        faiss_cache_dir: str | Path | None = None,
    ) -> None:
        self.chunks = [row for row in chunks if str(row.get("text", "")).strip()]
        self.mode = mode
        self.backend = "lexical"
        self.fallback_reason: str | None = None
        self.index_cache_hit = False
        self.faiss_cache_dir = Path(
            faiss_cache_dir or os.environ.get("FAISS_INDEX_CACHE_DIR", self.DEFAULT_FAISS_CACHE_DIR)
        )
        self.lexical_docs = [tokenize(f"{row.get('heading', '')} {row.get('text', '')}") for row in self.chunks]
        self.doc_freq: Counter[str] = Counter()
        for tokens in self.lexical_docs:
            self.doc_freq.update(set(tokens))
        self.avg_len = sum(map(len, self.lexical_docs)) / max(len(self.lexical_docs), 1)
        self.encoder = None
        self.index = None
        if mode in {"auto", "embeddings"}:
            self._try_embeddings()

    def _try_embeddings(self) -> None:
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(self.MODEL_NAME)
            texts = [f"{row.get('heading', '')}\n{row.get('text', '')}" for row in self.chunks]
            cache_path = self._faiss_cache_path(texts)
            if cache_path.is_file():
                try:
                    cached_index = faiss.read_index(str(cache_path))
                    if cached_index.ntotal == len(self.chunks) and cached_index.d == embedding_dimension(self.encoder):
                        self.index = cached_index
                        self.index_cache_hit = True
                        self.backend = "embeddings"
                        return
                except Exception:
                    # A missing, partial, or incompatible cache is safe to rebuild.
                    pass

            vectors = self.encoder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors.astype("float32"))
            try:
                self._save_faiss_index(faiss, self.index, cache_path)
            except Exception:
                # Keep the in-memory index usable if the cache directory is not writable.
                pass
            self.backend = "embeddings"
        except Exception as exc:
            # Keep auto mode usable, but disclose when its requested backend was unavailable.
            self.encoder = None
            self.index = None
            self.backend = "lexical"
            self.fallback_reason = f"Embeddings unavailable; using lexical retrieval. Details: {exc}"
            if self.mode == "embeddings":
                raise RuntimeError(self.fallback_reason) from exc
            LOGGER.warning("%s", self.fallback_reason)

    def _faiss_cache_path(self, texts: list[str]) -> Path:
        digest = hashlib.sha256()
        digest.update(self.MODEL_NAME.encode("utf-8"))
        for row, text in zip(self.chunks, texts):
            digest.update(str(row.get("chunk_id") or "").encode("utf-8"))
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        return self.faiss_cache_dir / f"faiss-{digest.hexdigest()}.index"

    @staticmethod
    def _save_faiss_index(faiss: Any, index: Any, cache_path: Path) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temp_name = tempfile.mkstemp(
            prefix="faiss-index-", suffix=".tmp", dir=cache_path.parent
        )
        os.close(file_descriptor)
        try:
            faiss.write_index(index, temp_name)
            os.replace(temp_name, cache_path)
        finally:
            if os.path.exists(temp_name):
                os.remove(temp_name)

    def _lexical_search(
        self,
        query: str,
        top_k: int,
        source_document_ids: set[str] | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        terms = tokenize(query)
        if not terms:
            return []
        eligible = [
            (row, tokens)
            for row, tokens in zip(self.chunks, self.lexical_docs)
            if source_document_ids is None or str(row.get("source_document_id") or "") in source_document_ids
        ]
        total = max(len(eligible), 1)
        if source_document_ids is None:
            doc_freq = self.doc_freq
            avg_len = self.avg_len
        else:
            doc_freq: Counter[str] = Counter()
            for _, tokens in eligible:
                doc_freq.update(set(tokens))
            avg_len = sum(map(lambda item: len(item[1]), eligible)) / max(total, 1)
        results: list[tuple[float, dict[str, Any]]] = []
        k1, b = 1.5, 0.75
        for row, tokens in eligible:
            frequencies = Counter(tokens)
            length = len(tokens) or 1
            score = 0.0
            for term in terms:
                freq = frequencies[term]
                if not freq:
                    continue
                idf = math.log(1 + (total - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                denom = freq + k1 * (1 - b + b * length / max(avg_len, 1))
                score += idf * (freq * (k1 + 1) / denom)
            if score > 0:
                results.append((score / (score + 5.0), row))
        results.sort(key=lambda item: item[0], reverse=True)
        return results[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip() or not self.chunks:
            return []
        if query_scope_warning(query, self.chunks):
            return []
        query_source_ids = explicit_source_document_ids(query, self.chunks)
        if source_document_ids and query_source_ids:
            selected_source_ids = source_document_ids & query_source_ids
        else:
            selected_source_ids = source_document_ids or query_source_ids
        if source_document_ids and query_source_ids and not selected_source_ids:
            return []
        if self.backend == "embeddings" and self.index is not None and self.encoder is not None:
            vector = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
            search_count = len(self.chunks) if selected_source_ids else min(top_k, len(self.chunks))
            scores, indices = self.index.search(vector, search_count)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                chunk = self.chunks[int(idx)]
                if selected_source_ids and str(chunk.get("source_document_id") or "") not in selected_source_ids:
                    continue
                row = dict(chunk)
                row["retrieval_score"] = float((score + 1.0) / 2.0)
                row["retrieval_backend"] = self.backend
                results.append(row)
                if len(results) >= top_k:
                    break
            return results
        results = []
        for score, chunk in self._lexical_search(query, top_k, selected_source_ids):
            row = dict(chunk)
            row["retrieval_score"] = score
            row["retrieval_backend"] = self.backend
            results.append(row)
        return results


class PgVectorRetriever:
    """Sentence-transformer retrieval backed by persistent local pgvector storage."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    DIMENSIONS = 384
    TABLE_NAME = "lawrag_chunks"
    STATE_TABLE_NAME = "lawrag_index_state"
    INDEX_NAME = "default"
    DEFAULT_DSN = "postgresql://lawrag:lawrag-local@127.0.0.1:5432/lawrag"

    def __init__(self, chunks: list[dict[str, Any]], dsn: str | None = None) -> None:
        self.chunks = [row for row in chunks if str(row.get("text", "")).strip()]
        if not self.chunks:
            raise RuntimeError("The corpus has no non-empty passages to index.")
        self.backend = "pgvector"
        self.fallback_reason: str | None = None
        self.index_cache_hit = False
        self.dsn = dsn or os.environ.get("PGVECTOR_DSN", self.DEFAULT_DSN)

        try:
            import psycopg
            from pgvector.psycopg import register_vector
            from pgvector import Vector
            from psycopg.types.json import Jsonb

            self._psycopg = psycopg
            self._register_vector = register_vector
            self._Vector = Vector
            self._Jsonb = Jsonb
        except ImportError as exc:
            raise RuntimeError(
                "pgvector mode needs its optional packages. Install them with "
                "`python -m pip install -r requirements-pgvector.txt`."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Could not load pgvector's Python packages: {exc}") from exc

        try:
            self._ensure_schema()
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize pgvector. Confirm PostgreSQL is running, PGVECTOR_DSN is correct, "
                "and the server has the pgvector extension installed. "
                f"Details: {exc}"
            ) from exc

        try:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(self.MODEL_NAME)
        except ImportError as exc:
            raise RuntimeError(
                "pgvector mode needs its optional packages. Install them with "
                "`python -m pip install -r requirements-pgvector.txt`."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the local embedding model '{self.MODEL_NAME}'. "
                f"Check the model download/cache and retry. Details: {exc}"
            ) from exc

        dimension = embedding_dimension(self.encoder)
        if dimension != self.DIMENSIONS:
            raise RuntimeError(
                f"The configured embedding model returns {dimension} dimensions; "
                f"pgvector is configured for {self.DIMENSIONS}."
            )
        try:
            self._ensure_index()
        except Exception as exc:
            raise RuntimeError(f"Could not build or load the pgvector corpus index: {exc}") from exc

    def _connect(self):
        return self._psycopg.connect(self.dsn)

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._register_vector(connection)
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {self.TABLE_NAME} (
                    chunk_id text PRIMARY KEY,
                    source_document_id text NOT NULL DEFAULT '',
                    payload jsonb NOT NULL,
                    embedding vector({self.DIMENSIONS}) NOT NULL
                )"""
            )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS lawrag_chunks_source_document_id_idx "
                f"ON {self.TABLE_NAME} (source_document_id)"
            )
            connection.execute(
                f"""CREATE TABLE IF NOT EXISTS {self.STATE_TABLE_NAME} (
                    index_name text PRIMARY KEY,
                    corpus_sha256 text NOT NULL,
                    model_name text NOT NULL,
                    chunk_count integer NOT NULL,
                    updated_at timestamptz NOT NULL DEFAULT now()
                )"""
            )

    @staticmethod
    def _corpus_fingerprint(chunks: list[dict[str, Any]]) -> str:
        """Ignore timestamps emitted by the local pipeline so identical content reuses vectors."""
        digest = hashlib.sha256()
        volatile = {"created_at", "ingested_at"}
        for row in sorted(chunks, key=lambda item: str(item.get("chunk_id", ""))):
            stable_row = {key: value for key, value in row.items() if key not in volatile}
            serialized = json.dumps(stable_row, ensure_ascii=False, sort_keys=True, default=str)
            digest.update(serialized.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _ensure_index(self) -> None:
        fingerprint = self._corpus_fingerprint(self.chunks)
        with self._connect() as connection:
            self._register_vector(connection)
            state = connection.execute(
                f"SELECT corpus_sha256, model_name, chunk_count FROM {self.STATE_TABLE_NAME} "
                "WHERE index_name = %s",
                (self.INDEX_NAME,),
            ).fetchone()
            row_count = connection.execute(f"SELECT count(*) FROM {self.TABLE_NAME}").fetchone()[0]
            if state == (fingerprint, self.MODEL_NAME, len(self.chunks)) and row_count == len(self.chunks):
                return

        texts = [f"{row.get('heading', '')}\n{row.get('text', '')}" for row in self.chunks]
        vectors = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        if vectors.shape != (len(self.chunks), self.DIMENSIONS):
            raise RuntimeError(f"Unexpected embedding matrix shape: {vectors.shape}")

        records = []
        for row, vector in zip(self.chunks, vectors):
            payload = {key: value for key, value in row.items() if key not in {"created_at", "ingested_at"}}
            records.append((
                str(row.get("chunk_id") or ""),
                str(row.get("source_document_id") or ""),
                self._Jsonb(payload),
                self._Vector(vector.tolist()),
            ))

        with self._connect() as connection:
            self._register_vector(connection)
            with connection.transaction():
                connection.execute(f"DELETE FROM {self.TABLE_NAME}")
                with connection.cursor() as cursor:
                    cursor.executemany(
                        f"INSERT INTO {self.TABLE_NAME} "
                        "(chunk_id, source_document_id, payload, embedding) VALUES (%s, %s, %s, %s)",
                        records,
                    )
                connection.execute(
                    f"""INSERT INTO {self.STATE_TABLE_NAME}
                    (index_name, corpus_sha256, model_name, chunk_count, updated_at)
                    VALUES (%s, %s, %s, %s, now())
                    ON CONFLICT (index_name) DO UPDATE SET
                        corpus_sha256 = EXCLUDED.corpus_sha256,
                        model_name = EXCLUDED.model_name,
                        chunk_count = EXCLUDED.chunk_count,
                        updated_at = now()""",
                    (self.INDEX_NAME, fingerprint, self.MODEL_NAME, len(self.chunks)),
                )

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip() or not self.chunks or query_scope_warning(query, self.chunks):
            return []
        query_source_ids = explicit_source_document_ids(query, self.chunks)
        if source_document_ids and query_source_ids:
            selected_source_ids = source_document_ids & query_source_ids
        else:
            selected_source_ids = source_document_ids or query_source_ids
        if source_document_ids and query_source_ids and not selected_source_ids:
            return []
        vector = self.encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        query_vector = self._Vector(vector.tolist())
        if selected_source_ids:
            rows = self._search_rows(
                "WHERE source_document_id = ANY(%s)",
                (query_vector, list(selected_source_ids), query_vector, top_k),
            )
        else:
            rows = self._search_rows("", (query_vector, query_vector, top_k))

        results = []
        for payload, distance in rows:
            row = dict(payload)
            row["retrieval_score"] = float(1.0 - (float(distance) / 2.0))
            row["retrieval_backend"] = self.backend
            results.append(row)
        return results

    def _search_rows(self, where_clause: str, parameters: tuple[Any, ...]):
        with self._connect() as connection:
            self._register_vector(connection)
            return connection.execute(
                f"""SELECT payload, embedding <=> %s AS distance
                    FROM {self.TABLE_NAME}
                    {where_clause}
                    ORDER BY embedding <=> %s
                    LIMIT %s""",
                parameters,
            ).fetchall()


def create_retriever(chunks: list[dict[str, Any]], mode: str = "auto") -> Retriever | PgVectorRetriever:
    """Create a retriever for any of the supported local backends."""
    if mode == "pgvector":
        return PgVectorRetriever(chunks)
    if mode not in {"auto", "lexical", "embeddings"}:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return Retriever(chunks, mode=mode)


def apply_confidence_gate(results: list[dict[str, Any]], backend: str) -> list[dict[str, Any]]:
    """Conservative demonstration threshold; calibrate using a reviewed set."""
    threshold = confidence_gate_threshold(backend)
    if not results:
        return []
    return results if float(results[0].get("retrieval_score", 0.0)) >= threshold else []


def confidence_gate_threshold(backend: str) -> float:
    """Return the existing confidence-gate threshold for a retrieval backend."""
    return 0.60 if backend in {"embeddings", "pgvector"} else 0.02
