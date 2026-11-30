"""Build or load the local persistent FAISS index for the gold corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .retrieval import Retriever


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

    retriever = Retriever(load_chunks(args.chunks), mode="embeddings")
    if retriever.backend != "embeddings":
        raise SystemExit(
            "FAISS index was not built. Install `requirements-embeddings.txt` and check that "
            "the local embedding model can load."
        )
    print(
        json.dumps(
            {
                "status": "ready",
                "retrieval_backend": retriever.backend,
                "indexed_passages": len(retriever.chunks),
                "loaded_existing_index": retriever.index_cache_hit,
                "cache_directory": str(retriever.faiss_cache_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
