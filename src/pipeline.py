"""Build provenance-preserving bronze, silver, and gold JSONL datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed"
EXTRACTOR_VERSION = "pdf-page-layout-v3"
CHUNKING_VERSION = "legal-units-v3"
NORMALIZER_VERSION = "text-normalization-v2"
QUALITY_REPORT_NAME = "pipeline_quality_report.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_text_with_quality(path: Path) -> tuple[str, list[int]]:
    """Extract text and return 1-based PDF pages without selectable text."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".html", ".htm"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        if suffix in {".html", ".htm"}:
            text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
            text = re.sub(r"(?s)<[^>]+>", " ", text)
        return text, []
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF input requires pypdf. Install requirements.txt first.") from exc
        reader = PdfReader(str(path))
        page_texts: list[str] = []
        empty_pages: list[int] = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = _extract_pdf_page(page)
            if not page_text.strip():
                empty_pages.append(page_number)
            page_texts.append(page_text)
        return "\n\n".join(page_texts), empty_pages
    raise ValueError(f"Unsupported source file type: {suffix or '(none)'}")


def _extract_pdf_page(page: Any) -> str:
    """Extract a page and drop short marginal section labels when a side column exists."""
    from pypdf import mult

    fragments: list[tuple[str, float]] = []

    def collect_text(text: str, user_matrix: Any, text_matrix: Any, _font: Any, _size: float) -> None:
        position = mult(text_matrix, user_matrix)
        fragments.append((text, float(position[4])))

    page.extract_text(visitor_text=collect_text)
    if not any(text.strip() for text, _ in fragments):
        return _clean_pdf_page_text(page.extract_text() or "")

    width = float(page.mediabox.width)
    long_line_positions = [x for text, x in fragments if len(text.strip()) >= 60]
    if long_line_positions:
        body_left = min(long_line_positions)
        cutoff = body_left - 15.0
        marginal_fragments = [
            text.strip()
            for text, x in fragments
            if x < cutoff and text.strip()
        ]
        has_short_marginal_headings = (
            body_left > width * 0.32
            and len(marginal_fragments) >= 3
            and all(len(text) <= 35 for text in marginal_fragments)
        )
        if has_short_marginal_headings:
            fragments = [(text, x) for text, x in fragments if x >= cutoff]

    page_text = "".join(text for text, _ in fragments)
    return _clean_pdf_page_text(page_text)


def _clean_pdf_page_text(text: str) -> str:
    """Remove Gazette running matter, page artifacts, and common glyph losses."""
    text = re.sub(
        r"(?i)(?:\bSec\.\s*\d+\]\s*)?\b(?:THE|HE)\s+GAZETTE\s+OF\s+INDIA\s+EXTRAORDINARY[^\n]*",
        "",
        text,
    )
    text = re.sub(r"(?i)\bSec\.\s*\d+\]\s*(?=(?:THE|HE)\s+GAZETTE)", "", text)
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)
    text = re.sub(r"(?i)\bWhen\s+police\s+may\s+arrest\s+without\s+warrant\.?", "", text)
    text = re.sub(r"(?m)^\s*[-_]{3,}\s*$", "", text)
    text = re.sub(r"(?<=\w)\s*\uFFFD\s*(?=s\b)", "’", text)
    text = re.sub(r"(?<=\.)\uFFFD(?=[A-Z])", "—", text)
    return text


def extract_text(path: Path) -> str:
    """Extract text from one supported source file."""
    return extract_text_with_quality(path)[0]


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_units(text: str, document_type: str) -> list[tuple[str, str]]:
    """Return heading/text units, preserving section labels when recognizable."""
    if document_type == "statute":
        schedule_pattern = re.compile(
            r"(?im)^\s*THE\s+(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|\d+(?:ST|ND|RD|TH))\s+SCHEDULE\b"
        )
        schedule_match = schedule_pattern.search(text)
        body_text = text[: schedule_match.start()] if schedule_match else text
        section_pattern = re.compile(
            r"(?m)^(?P<head>\d+[A-Z]?\.\s*[^\n]{1,180})\s*$",
        )
        matches = list(section_pattern.finditer(body_text))
        if matches:
            units: list[tuple[str, str]] = []
            if matches[0].start() > 0 and text[: matches[0].start()].strip():
                units.append(("Preamble", body_text[: matches[0].start()].strip()))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(body_text)
                units.append((match.group("head").strip(), body_text[match.start() : end].strip()))
            if schedule_match:
                schedule_lines = [line.strip() for line in text[schedule_match.start() :].splitlines() if line.strip()]
                pending_lines: list[str] = []
                pending_words = 0
                part_number = 1
                for line in schedule_lines:
                    line_words = len(line.split())
                    if pending_lines and pending_words + line_words > 550:
                        units.append((f"Schedule part {part_number}", "\n".join(pending_lines)))
                        part_number += 1
                        pending_lines, pending_words = [], 0
                    pending_lines.append(line)
                    pending_words += line_words
                if pending_lines:
                    units.append((f"Schedule part {part_number}", "\n".join(pending_lines)))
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
        if document_type == "statute" and not headings[0].startswith("Schedule part "):
            section_number = section_match.group("number") if section_match else headings[0]
        chunk.update(
            {
                "chunk_id": chunk_id,
                "chunk_index": index,
                "heading": " | ".join(headings),
                "section_number": section_number,
                "text": body,
                "word_count": len(body.split()),
                "chunker_version": CHUNKING_VERSION,
                "chunking_version": CHUNKING_VERSION,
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
    """Atomically replace one JSONL output file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = stream.name
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read an existing JSONL stage and identify malformed cached rows clearly."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"Expected a JSON object in {path} at line {line_number}.")
            rows.append(row)
    return rows


def _by_source(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        source_id = str(row.get("source_document_id") or "").strip()
        if source_id:
            grouped.setdefault(source_id, []).append(row)
    return grouped


def _refresh_metadata(
    cached: dict[str, Any],
    manifest_row: dict[str, Any],
    preserved_fields: set[str],
) -> dict[str, Any]:
    """Update manifest metadata while reusing an unchanged stage's content."""
    refreshed = dict(cached)
    refreshed.update(manifest_row)
    for field in preserved_fields:
        if field in cached:
            refreshed[field] = cached[field]
    return refreshed


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically write the pipeline quality report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def _chunk_quality_issues(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find duplicate identities and duplicate normalized passage text per source."""
    issues: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_text: dict[tuple[str, str], str] = {}
    for row in chunks:
        source_id = str(row.get("source_document_id") or "")
        chunk_id = str(row.get("chunk_id") or "")
        text = normalize_text(str(row.get("text") or "")).casefold()
        if not chunk_id:
            issues.append({"source_document_id": source_id, "code": "missing_chunk_id", "message": "A gold passage has no chunk_id."})
        elif chunk_id in seen_ids:
            issues.append({"source_document_id": source_id, "chunk_id": chunk_id, "code": "duplicate_chunk_id", "message": "The gold output contains a duplicate chunk_id."})
        else:
            seen_ids.add(chunk_id)
        if not text:
            issues.append({"source_document_id": source_id, "chunk_id": chunk_id, "code": "empty_chunk_text", "message": "A gold passage has empty text."})
            continue
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (source_id, text_hash)
        previous_chunk_id = seen_text.get(key)
        if previous_chunk_id:
            issues.append({
                "source_document_id": source_id,
                "chunk_id": chunk_id,
                "code": "duplicate_chunk_text",
                "message": f"Passage text duplicates chunk {previous_chunk_id} within the same source.",
            })
        else:
            seen_text[key] = chunk_id
    return issues


def build(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    """Incrementally build all stages and publish them only when there are no errors."""
    manifest_rows = read_manifest(manifest_path)
    bronze_path = output_dir / "bronze_documents.jsonl"
    silver_path = output_dir / "silver_documents.jsonl"
    gold_path = output_dir / "gold_chunks.jsonl"
    try:
        old_bronze = _by_source(_read_jsonl(bronze_path))
        old_silver = _by_source(_read_jsonl(silver_path))
        old_gold = _by_source(_read_jsonl(gold_path))
    except RuntimeError as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "status": "failed",
            "extractor_version": EXTRACTOR_VERSION,
            "chunking_version": CHUNKING_VERSION,
            "normalizer_version": NORMALIZER_VERSION,
            "counts": {},
            "removed_source_document_ids": [],
            "errors": [{"code": "cached_stage_invalid", "message": str(exc)}],
            "warnings": [],
            "outputs_published": False,
        }
        _write_json(output_dir / QUALITY_REPORT_NAME, report)
        return report

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    bronze: list[dict[str, Any]] = []
    silver: list[dict[str, Any]] = []
    gold: list[dict[str, Any]] = []
    seen_source_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    valid_manifest_ids: set[str] = set()
    files_reprocessed = 0
    files_reused = 0
    sources_rechunked = 0
    chunks_reused = 0
    chunks_rebuilt = 0

    for row in manifest_rows:
        source_id = str(row.get("source_document_id") or "").strip()
        source_file = str(row.get("source_file") or "").strip()
        if not source_id or not source_file:
            errors.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "missing_manifest_identity",
                "message": "Manifest rows require both source_document_id and source_file.",
            })
            continue
        if source_id in seen_source_ids:
            errors.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "duplicate_source_document_id",
                "message": "The manifest contains this source_document_id more than once.",
            })
            continue
        seen_source_ids.add(source_id)
        valid_manifest_ids.add(source_id)
        path = Path(source_file)
        if not path.is_absolute():
            path = ROOT / path

        record: dict[str, Any] = {**row, "ingested_at": utc_now()}
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Source file does not exist: {source_file}")
            digest = sha256_file(path)
        except Exception as exc:
            errors.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "source_hash_failed",
                "message": str(exc),
            })
            bronze.append({**record, "parse_status": "failed", "parse_error": str(exc)})
            continue

        duplicate_source_id = seen_hashes.get(digest)
        if duplicate_source_id and duplicate_source_id != source_id:
            errors.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "duplicate_source_file",
                "message": f"The file has the same SHA-256 content as source {duplicate_source_id}.",
            })
            bronze.append({
                **record,
                "content_sha256": digest,
                "parse_status": "duplicate",
                "parse_error": f"Duplicate source content: {duplicate_source_id}",
            })
            continue
        seen_hashes[digest] = source_id

        cached_bronze_rows = old_bronze.get(source_id, [])
        cached_bronze = cached_bronze_rows[0] if cached_bronze_rows else {}
        cache_has_extraction = (
            cached_bronze.get("content_sha256") == digest
            and cached_bronze.get("parse_status") == "success"
            and isinstance(cached_bronze.get("raw_text"), str)
            and cached_bronze.get("extractor_version") == EXTRACTOR_VERSION
        )
        cached_page_quality = isinstance(cached_bronze.get("empty_text_pages"), list)
        if cache_has_extraction:
            raw_text = str(cached_bronze["raw_text"])
            empty_text_pages = [int(page) for page in cached_bronze.get("empty_text_pages", [])]
            files_reused += 1
            bronze_record = _refresh_metadata(
                cached_bronze,
                row,
                {
                    "raw_text", "content_sha256", "parse_status", "parse_error",
                    "empty_text_pages", "page_quality_status", "extractor_version", "ingested_at",
                },
            )
            bronze_record["content_sha256"] = digest
            bronze_record["extractor_version"] = EXTRACTOR_VERSION
            bronze_record["empty_text_pages"] = empty_text_pages
            bronze_record["page_quality_status"] = (
                str(cached_bronze.get("page_quality_status") or "checked")
                if cached_page_quality else "unknown_legacy_cache"
            )
        else:
            files_reprocessed += 1
            try:
                raw_text, empty_text_pages = extract_text_with_quality(path)
                bronze_record = {
                    **record,
                    "content_sha256": digest,
                    "extractor_version": EXTRACTOR_VERSION,
                    "raw_text": raw_text,
                    "empty_text_pages": empty_text_pages,
                    "page_quality_status": "checked",
                    "parse_status": "success",
                    "parse_error": "",
                }
            except Exception as exc:
                errors.append({
                    "source_document_id": source_id,
                    "source_file": source_file,
                    "code": "extraction_failed",
                    "message": str(exc),
                })
                bronze.append({
                    **record,
                    "content_sha256": digest,
                    "parse_status": "failed",
                    "parse_error": str(exc),
                })
                continue

        if empty_text_pages:
            warnings.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "empty_text_pages",
                "pages": empty_text_pages,
                "message": "Some PDF pages have no selectable text; verify they are intentionally blank rather than scanned.",
            })
        elif bronze_record.get("page_quality_status") == "unknown_legacy_cache":
            warnings.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "page_quality_not_recorded",
                "message": "The unchanged source was reused from an older cache that did not record empty PDF pages.",
            })
        replacement_characters = str(bronze_record.get("raw_text") or "").count("\uFFFD")
        if replacement_characters:
            warnings.append({
                "source_document_id": source_id,
                "source_file": source_file,
                "code": "unmapped_pdf_characters",
                "count": replacement_characters,
                "message": "Some source glyphs could not be mapped to Unicode; verify affected passages against the official PDF.",
            })

        cached_silver_rows = old_silver.get(source_id, [])
        cached_silver = cached_silver_rows[0] if cached_silver_rows else {}
        reuse_silver = (
            cache_has_extraction
            and cached_silver.get("content_sha256") == digest
            and cached_silver.get("normalizer_version") == NORMALIZER_VERSION
            and bool(str(cached_silver.get("text") or "").strip())
        )
        if reuse_silver:
            silver_record = _refresh_metadata(
                cached_silver,
                row,
                {"text", "content_sha256", "quality_status", "normalizer_version"},
            )
            silver_record["content_sha256"] = digest
            silver_text = str(silver_record["text"])
        else:
            silver_text = normalize_text(raw_text)
            if not silver_text:
                errors.append({
                    "source_document_id": source_id,
                    "source_file": source_file,
                    "code": "empty_extracted_text",
                    "message": "No extractable text was found in the source file.",
                })
                bronze.append({**bronze_record, "parse_status": "warning", "parse_error": "No extractable text"})
                continue
            silver_record = {
                **row,
                "content_sha256": digest,
                "text": silver_text,
                "quality_status": "ok",
                "normalizer_version": NORMALIZER_VERSION,
            }

        cached_chunks = old_gold.get(source_id, [])
        reuse_gold = (
            reuse_silver
            and bool(cached_chunks)
            and all(
                chunk.get("content_sha256") == digest
                and (chunk.get("chunking_version") or chunk.get("chunker_version")) == CHUNKING_VERSION
                and bool(str(chunk.get("text") or "").strip())
                for chunk in cached_chunks
            )
        )
        if reuse_gold:
            refreshed_chunks = [
                _refresh_metadata(
                    chunk,
                    row,
                    {
                        "chunk_id", "chunk_index", "heading", "section_number", "text",
                        "word_count", "chunker_version", "chunking_version", "created_at", "content_sha256",
                        "normalizer_version",
                    },
                )
                for chunk in cached_chunks
            ]
            for chunk in refreshed_chunks:
                chunk["chunker_version"] = CHUNKING_VERSION
                chunk["chunking_version"] = CHUNKING_VERSION
            gold.extend(refreshed_chunks)
            chunks_reused += len(refreshed_chunks)
        else:
            if cached_chunks:
                sources_rechunked += 1
            silver_for_chunking = {**silver_record, "text": silver_text}
            generated_chunks = make_chunks(silver_for_chunking)
            if not generated_chunks:
                errors.append({
                    "source_document_id": source_id,
                    "source_file": source_file,
                    "code": "empty_gold_output",
                    "message": "The normalized source produced no gold passages.",
                })
            gold.extend(generated_chunks)
            chunks_rebuilt += len(generated_chunks)

        bronze.append(bronze_record)
        silver.append(silver_record)

    chunk_issues = _chunk_quality_issues(gold)
    errors.extend(chunk_issues)
    removed_sources = sorted(set(old_bronze) - valid_manifest_ids)
    counts = {
        "manifest_rows": len(manifest_rows),
        "sources": len(valid_manifest_ids),
        "files_reprocessed": files_reprocessed,
        "files_reused": files_reused,
        "sources_rechunked": sources_rechunked,
        "removed_sources": len(removed_sources),
        "bronze_documents": len(bronze),
        "silver_documents": len(silver),
        "gold_chunks": len(gold),
        "chunks_reused": chunks_reused,
        "chunks_rebuilt": chunks_rebuilt,
        "empty_text_pages": sum(len(issue.get("pages", [])) for issue in warnings),
        "sources_with_unknown_page_quality": sum(
            1 for issue in warnings if issue.get("code") == "page_quality_not_recorded"
        ),
    }
    report: dict[str, Any] = {
        "status": "failed" if errors else "completed_with_warnings" if warnings else "success",
        "extractor_version": EXTRACTOR_VERSION,
        "chunking_version": CHUNKING_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "counts": counts,
        "removed_source_document_ids": removed_sources,
        "errors": errors,
        "warnings": warnings,
        "outputs_published": not errors,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if not errors:
        write_jsonl(bronze_path, bronze)
        write_jsonl(silver_path, silver)
        write_jsonl(gold_path, gold)
    _write_json(output_dir / QUALITY_REPORT_NAME, report)
    return report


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
    if counts["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
