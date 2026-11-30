"""Build provenance-preserving bronze, silver, and gold JSONL datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".html", ".htm"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        if suffix in {".html", ".htm"}:
            text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
            text = re.sub(r"(?s)<[^>]+>", " ", text)
        return text
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF input requires pypdf. Install requirements.txt first.") from exc
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Unsupported source file type: {suffix or '(none)'}")


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_units(text: str, document_type: str) -> list[tuple[str, str]]:
    """Return heading/text units, preserving section labels when recognizable."""
    if document_type == "statute":
        pattern = re.compile(
            r"(?m)^(?P<head>(?:Section\s+)?\d+[A-Z]?(?:\.\s*(?:\([^)]+\)\s*)?|\s+(?:\([^)]+\)\s*)?)[^\n]{1,180})\s*$",
            re.IGNORECASE,
        )
        matches = [
            match
            for match in pattern.finditer(text)
            if not re.match(r"(?:Section\s+)?\d+\s+of\s+\d{4}\b", match.group("head"), re.IGNORECASE)
        ]
        if matches:
            units: list[tuple[str, str]] = []
            if matches[0].start() > 0 and text[: matches[0].start()].strip():
                units.append(("Preamble", text[: matches[0].start()].strip()))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
                units.append((match.group("head").strip(), text[match.start() : end].strip()))
            return units
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [line.strip() for line in text.splitlines() if line.strip()]
    return [(f"Paragraph {i + 1}", paragraph) for i, paragraph in enumerate(paragraphs)]


def make_chunks(document: dict[str, Any], target_words: int = 550) -> list[dict[str, Any]]:
    text = str(document.get("text", ""))
    document_type = str(document.get("document_type", "judgment"))
    units = split_units(text, document_type)
    chunks: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []
    pending_words = 0

    def emit(parts: Iterable[tuple[str, str]]) -> None:
        parts = list(parts)
        if not parts:
            return
        headings = [heading for heading, _ in parts]
        body = "\n\n".join(content for _, content in parts)
        index = len(chunks)
        chunk_id = f"{document['source_document_id']}:{index:04d}"
        chunk = {key: value for key, value in document.items() if key != "text"}
        section_match = re.match(
            r"(?:Section\s+)?(?P<number>\d+[A-Z]?)\b", headings[0], re.IGNORECASE
        )
        section_number = ""
        if document_type == "statute":
            section_number = section_match.group("number") if section_match else headings[0]
        chunk.update(
            {
                "chunk_id": chunk_id,
                "chunk_index": index,
                "heading": " | ".join(headings),
                "section_number": section_number,
                "text": body,
                "word_count": len(body.split()),
                "chunker_version": "legal-units-v2",
                "created_at": utc_now(),
            }
        )
        chunks.append(chunk)

    if document_type == "statute":
        # Keep each recognized statutory section in its own retrievable chunk.
        # This avoids burying a provision inside a multi-section chunk.
        for unit in units:
            emit([unit])
        return chunks

    for unit in units:
        unit_words = len(unit[1].split())
        # Keep each complete paragraph unit together even when it exceeds the target.
        if pending and pending_words + unit_words > target_words:
            emit(pending)
            pending, pending_words = [], 0
        pending.append(unit)
        pending_words += unit_words
    emit(pending)
    return chunks


def read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(manifest_path: Path, output_dir: Path) -> dict[str, int]:
    manifest_rows = read_manifest(manifest_path)
    bronze: list[dict[str, Any]] = []
    silver: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for row in manifest_rows:
        source_id = (row.get("source_document_id") or "").strip()
        source_file = (row.get("source_file") or "").strip()
        if not source_id or not source_file:
            bronze.append({**row, "parse_status": "failed", "parse_error": "Missing source_document_id or source_file"})
            continue
        path = Path(source_file)
        if not path.is_absolute():
            path = ROOT / path
        # Keep the manifest path (usually relative) in exports; do not leak a local username/path.
        record: dict[str, Any] = {**row, "ingested_at": utc_now()}
        try:
            if not path.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            digest = sha256_file(path)
            if digest in seen_hashes:
                record.update({"content_sha256": digest, "parse_status": "duplicate", "parse_error": "Duplicate content hash"})
                bronze.append(record)
                continue
            seen_hashes.add(digest)
            raw_text = extract_text(path)
            record.update({"content_sha256": digest, "raw_text": raw_text, "parse_status": "success", "parse_error": ""})
            bronze.append(record)
            clean_text = normalize_text(raw_text)
            if not clean_text:
                record.update({"parse_status": "warning", "parse_error": "No extractable text; likely scanned or empty source"})
                continue
            normalized = {**row, "content_sha256": digest, "text": clean_text, "quality_status": "ok"}
            silver.append(normalized)
            gold.extend(make_chunks(normalized))
        except Exception as exc:  # Preserve failures in bronze for review.
            record.update({"parse_status": "failed", "parse_error": str(exc)})
            bronze.append(record)

    write_jsonl(output_dir / "bronze_documents.jsonl", bronze)
    write_jsonl(output_dir / "silver_documents.jsonl", silver)
    write_jsonl(output_dir / "gold_chunks.jsonl", gold)
    return {"manifest_rows": len(manifest_rows), "bronze": len(bronze), "silver": len(silver), "gold_chunks": len(gold)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.manifest.exists():
        raise SystemExit(
            f"Manifest not found: {args.manifest}. Copy data/manifest.example.csv "
            "to data/manifest.csv and add source files."
        )
    counts = build(args.manifest, args.output)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
