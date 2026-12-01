"""Build or refresh the local pgvector index for the processed gold corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .retrieval import PgVectorRetriever


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "data" / "processed" / "gold_chunks.jsonl"


def load_chunks(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    args = parser.parse_args()
    if not args.chunks.is_file():
        raise SystemExit(
            f"Gold chunks not found: {args.chunks}. Build them first with `python -m src.pipeline`."
        )
    retriever = PgVectorRetriever(load_chunks(args.chunks))
    print(
        json.dumps(
            {
                "status": "ready",
                "retrieval_backend": retriever.backend,
                "embedding_model": retriever.MODEL_NAME,
                "indexed_passages": len(retriever.chunks),
                "storage_tables": ["documents", "chunks"],
                "embedding_cache_hit": retriever.index_cache_hit,
                "write_stats": retriever.index_write_stats,
                "database": "local PostgreSQL with pgvector",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
