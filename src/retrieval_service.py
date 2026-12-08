"""Shared retrieval, confidence-gating, and answer orchestration for the prototype."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from time import perf_counter
from typing import Any, Literal, Mapping, Protocol

from .answer import (
    ask_ollama,
    evidence_only_answer,
    render_explicit_section_answer,
    render_mapped_comparison,
)
from .comparison_retrieval import (
    assemble_comparison_results,
    load_comparison_topic_map,
    plan_comparison_topics,
)
from .groundedness import check_claim_groundedness
from .retrieval import (
    apply_confidence_gate,
    confidence_gate_threshold,
    create_retriever,
    query_scope_warning,
)
from .section_retrieval import assemble_explicit_section_results, plan_explicit_section_lookup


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
    retrieval_latency_ms: float = 0.0
    query_log_id: int | None = None
    comparison_required: bool = False
    comparison_complete: bool = True
    comparison_topics: tuple[str, ...] = ()
    missing_comparison_topics: tuple[str, ...] = ()
    explicit_section_required: bool = False
    explicit_section_complete: bool = True
    explicit_section_numbers: tuple[str, ...] = ()
    missing_explicit_sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerResult:
    """Rendered answer; generated is true only for local-model synthesis."""

    text: str | None
    warning: str | None = None
    generated: bool = False
    groundedness: dict[str, Any] | None = None


class RetrievalService:
    """Provide the common retrieval and response path for the app and evaluator."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        mode: str = "hybrid",
        retriever: RetrievalBackend | None = None,
        query_origin: str = "app",
    ) -> None:
        """Build the selected retriever once, or accept a test double."""
        self.chunks = chunks
        self.requested_mode = mode
        self.retriever = retriever if retriever is not None else create_retriever(chunks, mode=mode)
        self.comparison_topic_map = load_comparison_topic_map()
        self.query_origin = query_origin
        self.query_store = getattr(self.retriever, "store", None)
        if mode in {"hybrid", "pgvector"} and self.query_store is None:
            raise RuntimeError(f"Persistent query logging is unavailable for retrieval mode '{mode}'.")

    def retrieve(
        self,
        query: str,
        filters: Mapping[str, object] | None = None,
    ) -> RetrievalResult:
        """Search, apply supported filters and the confidence gate, and report the decision.

        Supported filters are ``top_k`` and ``source_document_ids``. Unknown filters fail
        explicitly so callers cannot believe an ignored constraint was applied.
        """
        started_at = perf_counter()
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
                return self._record_retrieval(
                    result, query, {"top_k": top_k, "source_document_ids": []}, started_at
                )

        scope_warning = query_scope_warning(query, self.chunks)
        if scope_warning:
            result = self._result([], scope_warning)
            return self._record_retrieval(
                result, query, {"top_k": top_k, "source_document_ids": sorted(source_document_ids) if source_document_ids is not None else None}, started_at
            )

        ranked = self.retriever.search(
            query,
            top_k=top_k,
            source_document_ids=source_document_ids,
        )
        globally_accepted = apply_confidence_gate(ranked, self.retriever.backend)
        accepted = globally_accepted
        comparison_required = False
        comparison_complete = True
        comparison_topics: tuple[str, ...] = ()
        missing_comparison_topics: tuple[str, ...] = ()
        comparison_plan = plan_comparison_topics(
            query,
            self.chunks,
            self.comparison_topic_map,
            requested_source_ids=source_document_ids,
        )
        explicit_section_required = False
        explicit_section_complete = True
        explicit_section_numbers: tuple[str, ...] = ()
        missing_explicit_sections: tuple[str, ...] = ()
        if comparison_plan is not None:
            comparison_required = True
            (
                ranked,
                mapped_chunks,
                comparison_topics,
                comparison_complete,
                missing_comparison_topics,
            ) = assemble_comparison_results(
                chunks=self.chunks,
                ranked=ranked,
                plan=comparison_plan,
                top_k=top_k,
                backend=str(self.retriever.backend),
            )
            # Keep the calibrated gate based on ordinary retrieval scores. Once it
            # accepts, use the curated section passages as the comparison context.
            accepted = mapped_chunks if globally_accepted else []
        else:
            section_plan = plan_explicit_section_lookup(
                query,
                self.chunks,
                requested_source_ids=source_document_ids,
            )
            if section_plan is not None:
                explicit_section_required = True
                _, explicit_section_numbers = section_plan
                (
                    ranked,
                    exact_section_chunks,
                    missing_explicit_sections,
                    explicit_section_complete,
                ) = assemble_explicit_section_results(
                    chunks=self.chunks,
                    ranked=ranked,
                    plan=section_plan,
                    top_k=top_k,
                    backend=str(self.retriever.backend),
                )
                accepted = exact_section_chunks if globally_accepted else []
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
            comparison_required=comparison_required,
            comparison_complete=comparison_complete,
            comparison_topics=comparison_topics,
            missing_comparison_topics=missing_comparison_topics,
            explicit_section_required=explicit_section_required,
            explicit_section_complete=explicit_section_complete,
            explicit_section_numbers=explicit_section_numbers,
            missing_explicit_sections=missing_explicit_sections,
        )
        return self._record_retrieval(
            result,
            query,
            {"top_k": top_k, "source_document_ids": sorted(source_document_ids) if source_document_ids is not None else None},
            started_at,
        )

    def answer(
        self,
        query: str,
        retrieval: RetrievalResult,
        *,
        generate: bool = False,
        model: str = "qwen3.5:4b",
        ollama_timeout: int = 90,
        check_groundedness: bool = False,
        groundedness_timeout: int = 60,
    ) -> AnswerResult:
        """Create source-extractive mapped answers or a local-model draft."""
        started_at = perf_counter()
        if retrieval.scope_warning:
            answer = AnswerResult(text=None)
        elif retrieval.comparison_required and not retrieval.comparison_complete:
            missing = ", ".join(retrieval.missing_comparison_topics) or "one or more requested topics"
            warning = (
                f"Comparison evidence is incomplete; mapped evidence for {missing} could not be included in the result set. "
                "No synthesized comparison was generated."
            )
            answer = AnswerResult(
                text=evidence_only_answer(retrieval.accepted_chunks),
                warning=warning,
            )
        elif retrieval.explicit_section_required and not retrieval.explicit_section_complete:
            missing = ", ".join(retrieval.missing_explicit_sections) or "one or more requested sections"
            warning = (
                f"Evidence for explicitly requested section {missing} could not be included in the results. "
                "No synthesized answer was generated."
            )
            answer = AnswerResult(
                text=evidence_only_answer(retrieval.accepted_chunks),
                warning=warning,
            )
        elif not retrieval.accepted_chunks:
            answer = AnswerResult(text=evidence_only_answer([]))
        elif retrieval.comparison_required:
            try:
                answer_text = render_mapped_comparison(retrieval.accepted_chunks)
            except RuntimeError as exc:
                answer = AnswerResult(
                    text=evidence_only_answer(retrieval.accepted_chunks),
                    warning=f"{exc} Review the retrieved passages below.",
                )
            else:
                groundedness: dict[str, Any] | None = None
                warning: str | None = None
                if check_groundedness:
                    try:
                        groundedness = check_claim_groundedness(
                            answer_text,
                            retrieval.accepted_chunks,
                            model=model,
                            timeout=groundedness_timeout,
                        )
                    except Exception as exc:
                        groundedness = {"status": "error", "reason": str(exc)}
                        warning = f"The optional claim-support check could not complete: {exc}"
                answer = AnswerResult(
                    text=answer_text,
                    warning=warning,
                    generated=False,
                    groundedness=groundedness,
                )
        elif retrieval.explicit_section_required:
            try:
                source_answer = render_explicit_section_answer(retrieval.accepted_chunks)
            except RuntimeError as exc:
                answer = AnswerResult(
                    text=evidence_only_answer(retrieval.accepted_chunks),
                    warning=f"{exc} Review the retrieved passages below.",
                )
            else:
                generated = False
                warning: str | None = None
                answer_text = source_answer
                if generate:
                    try:
                        answer_text = ask_ollama(
                            query,
                            retrieval.accepted_chunks,
                            model=model,
                            timeout=ollama_timeout,
                        )
                        generated = True
                    except RuntimeError as exc:
                        warning = f"The local model summary was omitted: {exc}. Showing the requested section text instead."

                groundedness = None
                if check_groundedness:
                    try:
                        groundedness = check_claim_groundedness(
                            answer_text,
                            retrieval.accepted_chunks,
                            model=model,
                            timeout=groundedness_timeout,
                        )
                    except Exception as exc:
                        groundedness = {"status": "error", "reason": str(exc)}
                        support_warning = f"The optional claim-support check could not complete: {exc}"
                        warning = f"{warning} {support_warning}" if warning else support_warning
                answer = AnswerResult(
                    text=answer_text,
                    warning=warning,
                    generated=generated,
                    groundedness=groundedness,
                )
        elif not generate:
            answer = AnswerResult(text=evidence_only_answer(retrieval.accepted_chunks))
        else:
            try:
                answer_text = ask_ollama(
                    query,
                    retrieval.accepted_chunks,
                    model=model,
                    timeout=ollama_timeout,
                )
                groundedness: dict[str, Any] | None = None
                warning: str | None = None
                if check_groundedness:
                    try:
                        groundedness = check_claim_groundedness(
                            answer_text,
                            retrieval.accepted_chunks,
                            model=model,
                            timeout=groundedness_timeout,
                        )
                    except Exception as exc:
                        groundedness = {"status": "error", "reason": str(exc)}
                        warning = f"The optional claim-support check could not complete: {exc}"
                answer = AnswerResult(
                    text=answer_text,
                    warning=warning,
                    generated=True,
                    groundedness=groundedness,
                )
            except RuntimeError as exc:
                detail = str(exc).strip().rstrip(".")
                if "draft was omitted" in detail.casefold():
                    warning = f"{detail}. Review the retrieved passages below."
                else:
                    warning = f"{detail}. The draft was omitted; review the retrieved passages below."
                answer = AnswerResult(
                    text=None,
                    warning=warning,
                )
        self._complete_answer(retrieval, answer, model if generate else None, started_at)
        return answer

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

    def _record_retrieval(
        self,
        result: RetrievalResult,
        query: str,
        filters: dict[str, Any],
        started_at: float,
    ) -> RetrievalResult:
        """Persist retrieval details and return the assigned query-log ID."""
        result = replace(result, retrieval_latency_ms=max((perf_counter() - started_at) * 1000, 0.0))
        if self.query_store is not None:
            try:
                query_log_id = self.query_store.create_query_log(
                    query=query,
                    filters=filters,
                    ranked_chunks=result.ranked_chunks,
                    retriever_used=result.retriever_used,
                    gate_decision=result.gate_decision,
                    gate_threshold=result.gate_threshold,
                    retrieval_latency_ms=result.retrieval_latency_ms,
                    query_origin=self.query_origin,
                )
            except Exception as exc:
                raise RuntimeError(f"Could not persist the PostgreSQL query log: {exc}") from exc
            result = replace(result, query_log_id=query_log_id)
            if result.scope_warning:
                self._complete_answer(
                    result,
                    AnswerResult(text=result.scope_warning),
                    None,
                    perf_counter(),
                )
        elif self.query_origin in {"app", "evaluator", "ci"}:
            LOGGER.debug("Persistent query logging is disabled for development backend '%s'.", result.retriever_used)
        self._log_result(result)
        return result

    def _complete_answer(
        self,
        retrieval: RetrievalResult,
        answer: AnswerResult,
        model: str | None,
        started_at: float,
    ) -> None:
        """Persist the answer and optional claim-support assessment for this query."""
        if retrieval.query_log_id is not None and self.query_store is not None:
            logged_answer = answer.text if answer.text is not None else retrieval.scope_warning
            try:
                self.query_store.complete_query_log(
                    retrieval.query_log_id,
                    answer=logged_answer,
                    generated=answer.generated,
                    model=model if answer.generated else None,
                    answer_latency_ms=max((perf_counter() - started_at) * 1000, 0.0),
                    groundedness=answer.groundedness,
                    warning=answer.warning,
                )
            except Exception as exc:
                raise RuntimeError(f"Could not save the answer to the PostgreSQL query log: {exc}") from exc

    @staticmethod
    def _log_result(result: RetrievalResult) -> None:
        """Log backend and gate diagnostics without query text in application logs."""
        LOGGER.info(
            "retrieval requested_mode=%s backend=%s ranked=%d gate=%s threshold=%.3f scope_warning=%s",
            result.requested_mode,
            result.retriever_used,
            len(result.ranked_chunks),
            result.gate_decision,
            result.gate_threshold,
            bool(result.scope_warning),
        )

