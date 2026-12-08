"""Exact lookup for legal sections explicitly named in a question."""

from __future__ import annotations

import re
from typing import Any

from .retrieval import explicit_source_document_ids


SECTION_LIST_RE = re.compile(
    r"\bsections?\s+(\d+[A-Za-z]?(?:\s*(?:,|and|or)\s*\d+[A-Za-z]?)*)",
    re.IGNORECASE,
)
SECTION_NUMBER_RE = re.compile(r"\d+[A-Za-z]?", re.IGNORECASE)


def plan_explicit_section_lookup(
    query: str,
    chunks: list[dict[str, Any]],
    requested_source_ids: set[str] | None = None,
) -> tuple[str, tuple[str, ...]] | None:
    """Resolve section numbers only when one source law is unambiguous."""
    section_numbers: list[str] = []
    for match in SECTION_LIST_RE.finditer(query):
        for section in SECTION_NUMBER_RE.findall(match.group(1)):
            normalized = section.upper()
            if normalized not in section_numbers:
                section_numbers.append(normalized)
    if not section_numbers:
        return None

    named_sources = explicit_source_document_ids(query, chunks)
    if requested_source_ids is not None and named_sources is not None:
        eligible_sources = requested_source_ids & named_sources
    elif requested_source_ids is not None:
        eligible_sources = requested_source_ids
    else:
        eligible_sources = named_sources
    if not eligible_sources or len(eligible_sources) != 1:
        return None
    return next(iter(eligible_sources)), tuple(section_numbers)


def assemble_explicit_section_results(
    *,
    chunks: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    plan: tuple[str, tuple[str, ...]],
    top_k: int,
    backend: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[str, ...], bool]:
    """Put exact requested statute sections first and report missing references."""
    source_id, section_numbers = plan
    ranked_by_id = {
        str(row.get("chunk_id")): row
        for row in ranked
        if row.get("chunk_id") is not None
    }
    by_section: dict[str, list[dict[str, Any]]] = {}
    for row in chunks:
        if str(row.get("source_document_id") or "") != source_id:
            continue
        section = str(row.get("section_number") or "").strip().upper()
        if section:
            by_section.setdefault(section, []).append(row)

    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    for section in section_numbers:
        candidates = by_section.get(section, [])
        if not candidates:
            missing.append(section)
            continue
        source_chunk = max(
            candidates,
            key=lambda row: (len(str(row.get("text") or "")), str(row.get("chunk_id") or "")),
        )
        chunk_id = str(source_chunk.get("chunk_id") or "")
        result = dict(ranked_by_id.get(chunk_id, source_chunk))
        result.setdefault("retrieval_score", 0.0)
        result.setdefault("retrieval_backend", backend)
        result["retrieval_route"] = "explicit_section"
        result["requested_section_number"] = section
        selected.append(result)

    if len(selected) > top_k:
        for row in selected[top_k:]:
            section = str(row.get("requested_section_number") or "")
            if section and section not in missing:
                missing.append(section)
    visible = selected[:top_k]
    visible_ids = {str(row.get("chunk_id") or "") for row in visible}
    merged = visible + [
        row for row in ranked
        if str(row.get("chunk_id") or "") not in visible_ids
    ]
    return merged[:top_k], visible, tuple(missing), not missing and len(selected) <= top_k
