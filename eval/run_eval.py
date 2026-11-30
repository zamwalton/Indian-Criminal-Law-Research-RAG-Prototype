"""Evaluate the shared retrieval service; this is not a legal accuracy test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "gold_chunks.jsonl"
DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.jsonl"

from src.retrieval_service import RetrievalService


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrieval-mode",
        choices=("hybrid", "pgvector", "embeddings", "lexical", "auto"),
        default="hybrid",
        help="Hybrid uses PostgreSQL vector and full-text search. Legacy modes are for development comparisons.",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    chunks, questions = load_jsonl(args.chunks), load_jsonl(args.questions)
    service = RetrievalService(chunks, mode=args.retrieval_mode)
    hits = 0
    section_hits = 0
    section_relevant = 0
    abstention_cases = 0
    abstention_correct = 0
    retrieval_backend = service.retriever.backend
    for row in questions:
        outcome = service.retrieve(row["question"], {"top_k": args.top_k})
        retrieval_backend = outcome.retriever_used
        results = outcome.ranked_chunks
        expected = set(row.get("expected_source_document_ids", []))
        found = {str(item.get("source_document_id", "")) for item in results}
        if expected and expected & found:
            hits += 1
        expected_sections = {str(section) for section in row.get("expected_section_numbers", [])}
        expected_section_pairs = {
            (str(source_id), section)
            for source_id in expected
            for section in expected_sections
        }
        found_section_pairs = {
            (str(item.get("source_document_id", "")), str(item.get("section_number", "")))
            for item in results
        }
        if expected_sections:
            section_relevant += 1
            if expected_section_pairs & found_section_pairs:
                section_hits += 1
        if row.get("expect_abstention"):
            abstention_cases += 1
            if not outcome.accepted_chunks:
                abstention_correct += 1
    relevant = sum(bool(row.get("expected_source_document_ids")) for row in questions)
    print(json.dumps({
        "questions": len(questions),
        "retrieval_backend": retrieval_backend,
        "recall_at_k": hits / relevant if relevant else None,
        "section_hit_at_k": section_hits / section_relevant if section_relevant else None,
        "confidence_gate_abstention_rate_for_expected_abstentions": abstention_correct / abstention_cases if abstention_cases else None,
        "note": "A retrieval evaluation only; human review is required for citation support and answer correctness.",
    }, indent=2))


if __name__ == "__main__":
    main()
