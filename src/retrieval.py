"""Local lexical retrieval with an optional SentenceTransformers/FAISS backend."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .postgres_store import PostgresStore, corpus_fingerprint, stale_embedding_chunk_ids

if TYPE_CHECKING:
    from .hybrid_retrieval import HybridPgVectorRetriever


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
LOGGER = logging.getLogger(__name__)
CONFIDENCE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "confidence_thresholds.json"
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
UNSUPPORTED_CRIMINAL_LAW_ALIASES = {
    "Indian Penal Code": ("ipc", "indian penal code"),
    "Code of Criminal Procedure": ("crpc", "code of criminal procedure"),
}
CASE_LAW_REQUEST_RE = re.compile(
    r"\b(?:supreme\s+court|high\s+court|case[\s-]?law|judg(?:ment|ements)|rulings?|"
    r"(?:recent|latest)\s+courts?|courts?\s+(?:have\s+)?(?:applied|interpreted|held|ruled))\b",
    re.IGNORECASE,
)
AMENDMENT_STATUS_REQUEST_RE = re.compile(
    r"\b(?:(?:(?:later|subsequent|recent|latest)\s+)?amendments?\s+"
    r"(?:changed|change|affected|affect|modified|modify)|"
    r"(?:later|subsequent|recent|latest)\s+amendments?|"
    r"current\s+(?:legal\s+)?status|latest\s+status|as\s+of\s+(?:today|now)|still\s+in\s+force)\b",
    re.IGNORECASE,
)
STATE_NOTIFICATION_REQUEST_RE = re.compile(
    r"\b(?:notifications?|state[\s-]+specific|state[\s-]+government|state[\s-]+level)\b",
    re.IGNORECASE,
)
CASE_LAW_DOCUMENT_TYPES = {"case", "case-law", "case_law", "court_decision", "judgment", "judgement"}
NOTIFICATION_DOCUMENT_TYPES = {"gazette_notification", "notification"}
AMENDMENT_METADATA_RE = re.compile(r"\b(?:amendments?|amended|consolidated|updated)\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def embedding_dimension(encoder: Any) -> int | None:
    """Support both the current and older SentenceTransformers method names."""
    current_method = getattr(encoder, "get_embedding_dimension", None)
    if callable(current_method):
        return current_method()
    return encoder.get_sentence_embedding_dimension()


def embedding_as_float_list(embedding: Any) -> list[float]:
    """Normalize stored pgvector, NumPy, or sequence values for index reuse."""
    to_list = getattr(embedding, "to_list", None)
    if callable(to_list):
        embedding = to_list()
    else:
        tolist = getattr(embedding, "tolist", None)
        if callable(tolist):
            embedding = tolist()
    if isinstance(embedding, (str, bytes, bytearray)):
        raise TypeError(f"Stored embedding has unsupported type {type(embedding).__name__}.")
    try:
        return [float(value) for value in embedding]
    except TypeError as exc:
        raise TypeError(
            f"Stored embedding has unsupported type {type(embedding).__name__}; expected a vector-like value."
        ) from exc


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
    corpus_descriptors: list[str] = []
    has_case_law = False
    has_amendment_metadata = False
    has_notification_source = False
    for chunk in chunks:
        title = str(chunk.get("official_title") or chunk.get("title") or "")
        title_tokens = tokenize(title)
        if title_tokens:
            supported_names.add(normalize_law_name(title_tokens))
        corpus_descriptors.extend(
            str(chunk.get(key) or "")
            for key in ("source_document_id", "official_title", "title", "source_version")
        )
        document_type = str(chunk.get("document_type") or "").strip().casefold().replace(" ", "_")
        has_case_law = has_case_law or document_type in CASE_LAW_DOCUMENT_TYPES
        has_notification_source = has_notification_source or document_type in NOTIFICATION_DOCUMENT_TYPES
        has_notification_source = has_notification_source or bool(
            re.search(r"\bnotification\b", " ".join(
                str(chunk.get(key) or "") for key in ("official_title", "title", "source_version")
            ), re.IGNORECASE)
        )
        has_amendment_metadata = has_amendment_metadata or bool(
            AMENDMENT_METADATA_RE.search(" ".join(
                str(chunk.get(key) or "") for key in ("official_title", "title", "source_version")
            ))
        )

    normalized_query = " ".join(tokens)
    normalized_corpus_descriptors = " ".join(tokenize(" ".join(corpus_descriptors)))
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

    for law_name, aliases in UNSUPPORTED_CRIMINAL_LAW_ALIASES.items():
        if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_query) for alias in aliases):
            if not any(
                re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized_corpus_descriptors)
                for alias in aliases
            ):
                return (
                    f"The question refers to the {law_name}, which is not in this corpus. "
                    "The indexed collection covers the BNS, BNSS, and BSA only."
                )

    if CASE_LAW_REQUEST_RE.search(query) and not has_case_law:
        return (
            "This question asks for case law or a court's position, but the corpus contains no "
            "judgments. No passages were returned."
        )

    if AMENDMENT_STATUS_REQUEST_RE.search(query) and not has_amendment_metadata:
        return (
            "This question asks about amendments or current legal status, but the corpus does "
            "not identify an amended or consolidated source version. No passages were returned."
        )

    if STATE_NOTIFICATION_REQUEST_RE.search(query) and not has_notification_source:
        return (
            "This question asks about a notification, but the corpus contains no notification "
            "sources. No passages were returned."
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
    """Low-level lexical or dense search; use RetrievalService for scope and confidence checks."""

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
    """Low-level pgvector search; use RetrievalService for scope and confidence checks."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    DIMENSIONS = 384
    TABLE_NAME = "chunks"
    INDEX_NAME = "default"
    DEFAULT_DSN = PostgresStore.DEFAULT_DSN

    def __init__(self, chunks: list[dict[str, Any]], dsn: str | None = None) -> None:
        self.chunks = [row for row in chunks if str(row.get("text", "")).strip()]
        if not self.chunks:
            raise RuntimeError("The corpus has no non-empty passages to index.")
        self.backend = "pgvector"
        self.fallback_reason: str | None = None
        self.index_cache_hit = False
        self.index_write_stats: dict[str, int] = {
            "documents_upserted": 0,
            "chunks_upserted": 0,
            "stale_chunks_removed": 0,
            "stale_documents_removed": 0,
            "chunks_embedded": 0,
            "chunks_reused": 0,
        }
        self.dsn = dsn or os.environ.get("PGVECTOR_DSN", self.DEFAULT_DSN)

        try:
            from pgvector.psycopg import register_vector
            from pgvector import Vector

            self._register_vector = register_vector
            self._Vector = Vector
            self.store = PostgresStore(self.dsn)
        except ImportError as exc:
            raise RuntimeError(
                "pgvector mode needs its optional packages. Install them with "
                "`python -m pip install -r requirements-pgvector.txt`."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Could not load pgvector's Python packages: {exc}") from exc

        try:
            self.store.migrate()
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize the PostgreSQL corpus schema. Confirm PostgreSQL is running, "
                "PGVECTOR_DSN is correct, and the server has pgvector installed. "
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

    def _connect(self) -> Any:
        return self.store.connect()

    def _ensure_index(self) -> None:
        fingerprint = corpus_fingerprint(self.chunks)
        source_ids = [str(row.get("source_document_id") or "") for row in self.chunks]
        if self.store.is_index_current(
            fingerprint,
            self.MODEL_NAME,
            len(self.chunks),
            source_ids,
        ):
            self.index_cache_hit = True
            return

        chunk_ids = [str(row.get("chunk_id") or "") for row in self.chunks]
        states = self.store.get_chunk_embedding_states(chunk_ids)
        stale_ids = stale_embedding_chunk_ids(self.chunks, states, self.MODEL_NAME)
        stale_chunks = [row for row in self.chunks if str(row.get("chunk_id") or "") in stale_ids]
        new_vectors: dict[str, list[float]] = {}
        if stale_chunks:
            texts = [f"{row.get('heading', '')}\n{row.get('text', '')}" for row in stale_chunks]
            vectors = self.encoder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            if vectors.shape != (len(stale_chunks), self.DIMENSIONS):
                raise RuntimeError(f"Unexpected embedding matrix shape: {vectors.shape}")
            new_vectors = {
                str(row["chunk_id"]): vector.astype("float32").tolist()
                for row, vector in zip(stale_chunks, vectors)
            }
        all_vectors = []
        for chunk_id in chunk_ids:
            if chunk_id in new_vectors:
                all_vectors.append(new_vectors[chunk_id])
            else:
                all_vectors.append(embedding_as_float_list(states[chunk_id]["embedding"]))
        self.index_write_stats = self.store.upsert_corpus(
            self.chunks,
            all_vectors,
            embedding_model=self.MODEL_NAME,
            fingerprint=fingerprint,
        )
        self.index_write_stats["chunks_embedded"] = len(stale_chunks)
        self.index_write_stats["chunks_reused"] = len(self.chunks) - len(stale_chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip() or not self.chunks:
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
        for metadata, text, distance in rows:
            row = dict(metadata)
            row["text"] = text
            row["retrieval_score"] = float(1.0 - (float(distance) / 2.0))
            row["retrieval_backend"] = self.backend
            results.append(row)
        return results

    def _search_rows(self, where_clause: str, parameters: tuple[Any, ...]):
        with self._connect() as connection:
            self._register_vector(connection)
            return connection.execute(
                f"""SELECT metadata, text, embedding <=> %s AS distance
                    FROM {self.TABLE_NAME}
                    {where_clause}
                    ORDER BY embedding <=> %s
                    LIMIT %s""",
                parameters,
            ).fetchall()


def create_retriever(
    chunks: list[dict[str, Any]],
    mode: str = "hybrid",
) -> Retriever | PgVectorRetriever | HybridPgVectorRetriever:
    """Create a retriever for any of the supported local backends."""
    if mode == "hybrid":
        from .hybrid_retrieval import HybridPgVectorRetriever

        return HybridPgVectorRetriever(chunks)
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
    """Return a calibrated file threshold when present, otherwise the provisional default."""
    if CONFIDENCE_CONFIG_PATH.is_file():
        try:
            config = json.loads(CONFIDENCE_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read confidence gate config at {CONFIDENCE_CONFIG_PATH}: {exc}") from exc
        if not isinstance(config, dict):
            raise RuntimeError(f"Confidence gate config at {CONFIDENCE_CONFIG_PATH} must be a JSON object.")
        if config.get("retrieval_mode") == backend:
            threshold = config.get("threshold")
            if config.get("status") != "calibrated":
                raise RuntimeError(f"Confidence gate config for {backend} is not marked calibrated.")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
                raise RuntimeError(f"Confidence gate threshold for {backend} must be between 0 and 1.")
            return float(threshold)
    if backend == "hybrid":
        return 0.30
    return 0.60 if backend in {"embeddings", "pgvector"} else 0.02
