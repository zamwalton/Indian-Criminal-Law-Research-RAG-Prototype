"""Shared retrieval, confidence-gating, and answer orchestration for the prototype."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Literal, Mapping, Protocol

from .answer import ask_ollama, evidence_only_answer
from .retrieval import (
    apply_confidence_gate,
    confidence_gate_threshold,
    create_retriever,
    query_scope_warning,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_TOP_K = 5
SUPPORTED_FILTERS = {"top_k", "source_document_ids"}


class RetrievalBackend(Protocol):
    """Public behavior required from a concrete retrieval backend."""

    backend: str
    fallback_reason: str | None
    index_cache_hit: bool

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        source_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return ranked passages from the backend."""


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked and gated evidence plus backend diagnostics for one query."""

    ranked_chunks: list[dict[str, Any]]
    accepted_chunks: list[dict[str, Any]]
    requested_mode: str
    retriever_used: str
    gate_decision: Literal["accept", "abstain"]
    gate_threshold: float
    scope_warning: str | None = None
    fallback_reason: str | None = None
    index_cache_hit: bool = False


@dataclass(frozen=True)
class AnswerResult:
    """Rendered answer text, or a warning when generated text was omitted."""

    text: str | None
    warning: str | None = None
    generated: bool = False


class RetrievalService:
    """Provide the common retrieval and response path for the app and evaluator."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        mode: str = "hybrid",
        retriever: RetrievalBackend | None = None,
    ) -> None:
        """Build the selected retriever once, or accept a test double."""
        self.chunks = chunks
        self.requested_mode = mode
        self.retriever = retriever if retriever is not None else create_retriever(chunks, mode=mode)

    def retrieve(
        self,
        query: str,
        filters: Mapping[str, object] | None = None,
    ) -> RetrievalResult:
        """Search, apply supported filters and the confidence gate, and report the decision.

        Supported filters are ``top_k`` and ``source_document_ids``. Unknown filters fail
        explicitly so callers cannot believe an ignored constraint was applied.
        """
        options = dict(filters or {})
        unknown_filters = set(options) - SUPPORTED_FILTERS
        if unknown_filters:
            names = ", ".join(sorted(unknown_filters))
            raise ValueError(f"Unsupported retrieval filter(s): {names}")

        top_k = options.get("top_k", DEFAULT_TOP_K)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("The top_k filter must be a positive integer.")

        raw_source_ids = options.get("source_document_ids")
        source_document_ids: set[str] | None = None
        if raw_source_ids is not None:
            if isinstance(raw_source_ids, str) or not isinstance(raw_source_ids, (set, frozenset, list, tuple)):
                raise ValueError("source_document_ids must be a collection of document ID strings.")
            if any(not isinstance(item, str) for item in raw_source_ids):
                raise ValueError("source_document_ids must contain only document ID strings.")
            source_document_ids = {item.strip() for item in raw_source_ids if item.strip()}
            if not source_document_ids:
                result = self._result([], None)
                self._log_result(result)
                return result

        scope_warning = query_scope_warning(query, self.chunks)
        if scope_warning:
            result = self._result([], scope_warning)
            self._log_result(result)
            return result

        ranked = self.retriever.search(
            query,
            top_k=top_k,
            source_document_ids=source_document_ids,
        )
        accepted = apply_confidence_gate(ranked, self.retriever.backend)
        result = RetrievalResult(
            ranked_chunks=ranked,
            accepted_chunks=accepted,
            requested_mode=self.requested_mode,
            retriever_used=str(self.retriever.backend),
            gate_decision="accept" if accepted else "abstain",
            gate_threshold=confidence_gate_threshold(str(self.retriever.backend)),
            scope_warning=None,
            fallback_reason=getattr(self.retriever, "fallback_reason", None),
            index_cache_hit=bool(getattr(self.retriever, "index_cache_hit", False)),
        )
        self._log_result(result)
        return result

    def answer(
        self,
        query: str,
        retrieval: RetrievalResult,
        *,
        generate: bool = False,
        model: str = "qwen2.5:3b",
    ) -> AnswerResult:
        """Create a grounded local-model draft or the existing evidence-only response."""
        if retrieval.scope_warning:
            return AnswerResult(text=None)
        if not retrieval.accepted_chunks:
            return AnswerResult(text=evidence_only_answer(query, []))
        if not generate:
            return AnswerResult(text=evidence_only_answer(query, retrieval.accepted_chunks))
        try:
            return AnswerResult(
                text=ask_ollama(query, retrieval.accepted_chunks, model=model),
                generated=True,
            )
        except RuntimeError as exc:
            return AnswerResult(
                text=None,
                warning=f"{exc} The draft was omitted; review the retrieved passages below.",
            )

    def _result(self, ranked: list[dict[str, Any]], scope_warning: str | None) -> RetrievalResult:
        """Create a consistent result for scope or empty-filter abstentions."""
        backend = str(self.retriever.backend)
        return RetrievalResult(
            ranked_chunks=ranked,
            accepted_chunks=[],
            requested_mode=self.requested_mode,
            retriever_used=backend,
            gate_decision="abstain",
            gate_threshold=confidence_gate_threshold(backend),
            scope_warning=scope_warning,
            fallback_reason=getattr(self.retriever, "fallback_reason", None),
            index_cache_hit=bool(getattr(self.retriever, "index_cache_hit", False)),
        )

    @staticmethod
    def _log_result(result: RetrievalResult) -> None:
        """Log backend and gate diagnostics without recording user query text."""
        LOGGER.info(
            "retrieval requested_mode=%s backend=%s ranked=%d gate=%s threshold=%.3f scope_warning=%s",
            result.requested_mode,
            result.retriever_used,
            len(result.ranked_chunks),
            result.gate_decision,
            result.gate_threshold,
            bool(result.scope_warning),
        )

