"""Curated section coverage for explicit legal comparison queries."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .retrieval import explicit_source_document_ids


TOPIC_MAP_PATH = Path(__file__).resolve().parents[1] / "config" / "comparison_topic_sections.json"
COMPARISON_INTENT_RE = re.compile(
    r"\b(?:compare|compared|comparison|distinguish(?:es|ed)?|difference(?:s)?|versus|vs\.?)\b",
    re.IGNORECASE,
)


def load_comparison_topic_map(path: Path = TOPIC_MAP_PATH) -> dict[str, list[dict[str, Any]]]:
    """Load and validate the auditable topic-to-section mapping."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load comparison topic map at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Comparison topic map at {path} must be a JSON object.")

    normalized: dict[str, list[dict[str, Any]]] = {}
    for source_id, raw_topics in payload.items():
        if not isinstance(source_id, str) or not isinstance(raw_topics, list):
            raise RuntimeError(f"Invalid comparison topic mapping for source {source_id!r}.")
        topics: list[dict[str, Any]] = []
        for row in raw_topics:
            if not isinstance(row, dict):
                raise RuntimeError(f"Comparison topic entries for {source_id} must be objects.")
            topic = str(row.get("topic") or "").strip()
            aliases = row.get("aliases")
            sections = row.get("section_numbers")
            if (
                not topic
                or not isinstance(aliases, list)
                or not aliases
                or any(not isinstance(alias, str) or not alias.strip() for alias in aliases)
                or not isinstance(sections, list)
                or not sections
            ):
                raise RuntimeError(f"Invalid topic or section list in mapping for {source_id}.")
            topics.append(
                {
                    "topic": topic,
                    "aliases": [alias.strip() for alias in aliases],
                    "section_numbers": [str(section).strip() for section in sections],
                }
            )
        normalized[source_id] = topics
    return normalized


def plan_comparison_topics(
    query: str,
    chunks: list[dict[str, Any]],
    topic_map: dict[str, list[dict[str, Any]]],
    requested_source_ids: set[str] | None = None,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Resolve explicit comparison terms to a single curated source map."""
    if not COMPARISON_INTENT_RE.search(query):
        return None

    named_source_ids = explicit_source_document_ids(query, chunks)
    if requested_source_ids is not None and named_source_ids is not None:
        eligible_source_ids = requested_source_ids & named_source_ids
    elif requested_source_ids is not None:
        eligible_source_ids = requested_source_ids
    else:
        eligible_source_ids = named_source_ids

    available_sources = {str(row.get("source_document_id") or "") for row in chunks}
    candidates: list[tuple[str, list[dict[str, Any]]]] = []
    for source_id, topic_rows in topic_map.items():
        if source_id not in available_sources:
            continue
        if eligible_source_ids is not None and source_id not in eligible_source_ids:
            continue

        matched: list[tuple[int, dict[str, Any]]] = []
        for topic_row in topic_rows:
            positions = [
                match.start()
                for alias in topic_row["aliases"]
                if (match := re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", query, re.IGNORECASE))
            ]
            if positions:
                matched.append((min(positions), topic_row))
        if len(matched) >= 2:
            matched.sort(key=lambda item: item[0])
            candidates.append((source_id, [row for _, row in matched]))

    return candidates[0] if len(candidates) == 1 else None


def assemble_comparison_results(
    *,
    chunks: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    plan: tuple[str, list[dict[str, Any]]],
    top_k: int,
    backend: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[str, ...], bool, tuple[str, ...]]:
    """Place one mapped passage for each requested topic before general results."""
    source_id, topics = plan
    ranked_by_id = {
        str(row.get("chunk_id")): row
        for row in ranked
        if row.get("chunk_id") is not None
    }
    chunks_by_section: dict[str, list[dict[str, Any]]] = {}
    for row in chunks:
        if str(row.get("source_document_id") or "") != source_id:
            continue
        section = str(row.get("section_number") or "").strip()
        if section:
            chunks_by_section.setdefault(section, []).append(row)

    topic_rows: list[dict[str, Any]] = []
    missing_topics: list[str] = []
    covered_topics: list[str] = []
    for topic_row in topics:
        topic = str(topic_row["topic"])
        topic_row_start = len(topic_rows)
        topic_sections = [str(value) for value in topic_row["section_numbers"]]
        for section in topic_row["section_numbers"]:
            candidates = chunks_by_section.get(str(section), [])
            if not candidates:
                continue
            source_chunk = max(
                candidates,
                key=lambda row: (
                    sum(
                        str(alias).casefold() in " ".join(
                            (
                                str(row.get("heading") or ""),
                                str(row.get("text") or "")[:600],
                            )
                        ).casefold()
                        for alias in topic_row["aliases"]
                    ),
                    len(str(row.get("text") or "")),
                    str(row.get("chunk_id") or ""),
                ),
            )
            chunk_id = str(source_chunk.get("chunk_id") or "")
            result_row = dict(ranked_by_id.get(chunk_id, source_chunk))
            result_row.setdefault("retrieval_score", 0.0)
            result_row.setdefault("retrieval_backend", backend)
            result_row["comparison_topic"] = topic
            result_row["retrieval_route"] = "topic_section_map"
            topic_rows.append(result_row)
        mapped_sections = {
            str(row.get("section_number") or "") for row in topic_rows[topic_row_start:]
        }
        if all(section in mapped_sections for section in topic_sections):
            covered_topics.append(topic)
        else:
            missing_topics.append(topic)

    if len(topic_rows) > top_k:
        visible_topics = {str(row.get("comparison_topic") or "") for row in topic_rows[:top_k]}
        for topic in covered_topics:
            if topic not in visible_topics and topic not in missing_topics:
                missing_topics.append(topic)
        covered_topics = [topic for topic in covered_topics if topic in visible_topics]
    selected_topic_rows = topic_rows[:top_k]
    selected_ids = {str(row.get("chunk_id") or "") for row in selected_topic_rows}
    merged = selected_topic_rows + [
        row for row in ranked if str(row.get("chunk_id") or "") not in selected_ids
    ]
    merged = merged[:top_k]
    complete = not missing_topics and len(topic_rows) <= top_k
    return (
        merged,
        selected_topic_rows,
        tuple(covered_topics),
        complete,
        tuple(missing_topics),
    )
