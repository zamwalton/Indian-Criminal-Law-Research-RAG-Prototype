"""PostgreSQL dense and full-text retrieval combined with reciprocal-rank fusion."""

from __future__ import annotations

import os
from typing import Any, Sequence

from .retrieval import PgVectorRetriever, explicit_source_document_ids, query_scope_warning


def reciprocal_rank_fusion(
    dense_ranked_ids: Sequence[str],
    lexical_ranked_ids: Sequence[str],
    rrf_k: int = 60,
) -> dict[str, float]:
    """Combine dense and lexical rankings using reciprocal rank fusion."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")
    scores: dict[str, float] = {}
    for ranked_ids in (dense_ranked_ids, lexical_ranked_ids):
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def normalize_rrf_score(score: float, rrf_k: int = 60) -> float:
    """Normalize RRF against the best possible two-list score for the confidence gate."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer.")
    best_score = 2.0 / (rrf_k + 1)
    return min(max(float(score) / best_score, 0.0), 1.0)


def resolve_source_filter(
    query: str,
    chunks: list[dict[str, Any]],
    requested_source_ids: set[str] | None,
) -> set[str] | None:
    """Combine an explicit source filter with any law named in the query."""
    named_source_ids = explicit_source_document_ids(query, chunks)
    if requested_source_ids is None:
        return named_source_ids
    if named_source_ids is None:
        return requested_source_ids
    return requested_source_ids & named_source_ids


def _positive_int_setting(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    """Read and validate a positive integer retrieval setting from the environment."""
    raw_value = os.environ.get(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer; received {raw_value!r}.") from exc
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise RuntimeError(f"{name} must be {bound}; received {value}.")
    return value


class HybridPgVectorRetriever(PgVectorRetriever):
    """Retrieve from PostgreSQL vectors and full-text search, then fuse and optionally rerank."""

    def __init__(self, chunks: list[dict[str, Any]], dsn: str | None = None) -> None:
        """Load the shared PostgreSQL corpus and apply hybrid search configuration."""
        self.rrf_k = _positive_int_setting("LAWRAG_RRF_K", default=60)
        self.candidate_k = _positive_int_setting("LAWRAG_HYBRID_CANDIDATES", default=50, minimum=20, maximum=50)
        self.rerank_top_n = _positive_int_setting("LAWRAG_RERANK_TOP_N", default=30, minimum=20, maximum=50)
        super().__init__(chunks, dsn=dsn)
        self.backend = "hybrid"

        self.reranker_model = os.environ.get("LAWRAG_CROSS_ENCODER_MODEL", "").strip()
        self.reranker = None
        if self.reranker_model:
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(self.reranker_model)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load configured cross-encoder '{self.reranker_model}'. "
                    f"Check its local cache or model access. Details: {exc}"
                ) from exc

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run dense and full-text SQL retrieval, fuse the ranks, and optionally rerank."""
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not query.strip() or not self.chunks or query_scope_warning(query, self.chunks):
            return []

        selected_source_ids = resolve_source_filter(query, self.chunks, source_document_ids)
        if selected_source_ids is not None and not selected_source_ids:
            return []

        vector = self.encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        query_vector = self._Vector(vector.tolist())
        dense_filter = "WHERE c.source_document_id = ANY(%s)" if selected_source_ids else ""
        lexical_filter = "AND c.source_document_id = ANY(%s)" if selected_source_ids else ""
        sql = f"""WITH terms AS (
                SELECT websearch_to_tsquery('simple', %s) AS tsq
            ), dense_nearest AS MATERIALIZED (
                SELECT c.chunk_id, c.embedding <=> %s AS distance
                FROM chunks AS c
                {dense_filter}
                ORDER BY c.embedding <=> %s
                LIMIT %s
            ), dense_candidates AS (
                SELECT chunk_id, row_number() OVER (ORDER BY distance) AS position
                FROM dense_nearest
            ), lexical_candidates AS (
                SELECT c.chunk_id,
                       row_number() OVER (
                           ORDER BY ts_rank_cd(c.search_vector, terms.tsq) DESC, c.chunk_id
                       ) AS position
                FROM chunks AS c CROSS JOIN terms
                WHERE c.search_vector @@ terms.tsq
                {lexical_filter}
                ORDER BY ts_rank_cd(c.search_vector, terms.tsq) DESC, c.chunk_id
                LIMIT %s
            ), ranked_hits AS (
                SELECT chunk_id, position AS dense_rank, NULL::bigint AS lexical_rank
                FROM dense_candidates
                UNION ALL
                SELECT chunk_id, NULL::bigint AS dense_rank, position AS lexical_rank
                FROM lexical_candidates
            ), combined AS (
                SELECT chunk_id, min(dense_rank) AS dense_rank, min(lexical_rank) AS lexical_rank
                FROM ranked_hits
                GROUP BY chunk_id
            )
            SELECT c.chunk_id, c.metadata, c.text, combined.dense_rank, combined.lexical_rank
            FROM combined
            JOIN chunks AS c ON c.chunk_id = combined.chunk_id
            ORDER BY c.chunk_id
            LIMIT %s"""

        parameters: list[object] = [query, query_vector]
        if selected_source_ids:
            parameters.append(sorted(selected_source_ids))
        parameters.extend([query_vector, self.candidate_k])
        if selected_source_ids:
            parameters.append(sorted(selected_source_ids))
        parameters.extend([self.candidate_k, self.candidate_k * 2])

        with self.store.connect() as connection:
            self._register_vector(connection)
            rows = connection.execute(sql, tuple(parameters)).fetchall()

        dense_ids = [str(row[0]) for row in sorted(rows, key=lambda item: item[3] or float("inf")) if row[3] is not None]
        lexical_ids = [str(row[0]) for row in sorted(rows, key=lambda item: item[4] or float("inf")) if row[4] is not None]
        fused_scores = reciprocal_rank_fusion(dense_ids, lexical_ids, self.rrf_k)
        results: list[dict[str, Any]] = []
        for chunk_id, metadata, text, dense_rank, lexical_rank in rows:
            raw_score = fused_scores.get(str(chunk_id), 0.0)
            result = dict(metadata)
            result.update(
                {
                    "chunk_id": str(chunk_id),
                    "text": text,
                    "retrieval_score": normalize_rrf_score(raw_score, self.rrf_k),
                    "rrf_score": raw_score,
                    "dense_rank": int(dense_rank) if dense_rank is not None else None,
                    "lexical_rank": int(lexical_rank) if lexical_rank is not None else None,
                    "retrieval_backend": self.backend,
                }
            )
            results.append(result)
        results.sort(key=lambda row: (-float(row["rrf_score"]), str(row["chunk_id"])))

        if self.reranker is not None and results:
            rerank_count = min(self.rerank_top_n, len(results))
            rerank_rows = results[:rerank_count]
            pairs = [(query, str(row.get("text", ""))) for row in rerank_rows]
            try:
                rerank_scores = self.reranker.predict(pairs)
                if len(rerank_scores) != len(rerank_rows):
                    raise ValueError("The cross-encoder returned a different number of scores than passages.")
                for row, score in zip(rerank_rows, rerank_scores):
                    row["reranker_score"] = float(score)
            except Exception as exc:
                raise RuntimeError(f"The configured cross-encoder could not rerank the passages: {exc}") from exc
            rerank_rows.sort(
                key=lambda row: (-float(row["reranker_score"]), -float(row["rrf_score"]), str(row["chunk_id"]))
            )
            results = rerank_rows + results[rerank_count:]
        return results[:top_k]
