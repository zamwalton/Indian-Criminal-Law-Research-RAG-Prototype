"""Incremental pipeline tests using isolated temporary files only."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import pipeline


class PipelineIncrementalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.output = self.root / "processed"
        self.manifest = self.root / "manifest.csv"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_manifest(self, rows: list[dict[str, str]]) -> None:
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["source_document_id", "source_file", "document_type", "official_title"])
            writer.writeheader()
            writer.writerows(rows)

    def source(self, name: str, content: str) -> Path:
        path = self.sources / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_pdf_cleaner_removes_running_section_heading_and_separators(self) -> None:
        text = (
            "and for When police\nmay arrest\nwithout\nwarrant.\n"
            "---\n____\nwhich he is, under any law relating to extradition."
        )

        cleaned = pipeline._clean_pdf_page_text(text)

        self.assertNotIn("When police", cleaned)
        self.assertNotIn("---", cleaned)
        self.assertNotIn("____", cleaned)
        self.assertIn("which he is, under any law relating to extradition.", cleaned)

    def test_unchanged_files_are_reused_and_changed_file_reprocessed(self) -> None:
        first = self.source("one.txt", "Section 1\nFirst legal rule.")
        second = self.source("two.txt", "Section 2\nSecond legal rule.")
        rows = [
            {"source_document_id": "one", "source_file": str(first), "document_type": "statute", "official_title": "Test Act"},
            {"source_document_id": "two", "source_file": str(second), "document_type": "statute", "official_title": "Test Act"},
        ]
        self.write_manifest(rows)
        pipeline.build(self.manifest, self.output)
        second.write_text("Section 2\nUpdated legal rule.", encoding="utf-8")
        original_extract = pipeline.extract_text_with_quality
        with patch("src.pipeline.extract_text_with_quality", wraps=original_extract) as extract:
            report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["status"], "success")
        self.assertEqual(report["counts"]["files_reused"], 1)
        self.assertEqual(report["counts"]["files_reprocessed"], 1)
        self.assertEqual(extract.call_count, 1)
        gold = [json.loads(line) for line in (self.output / "gold_chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(row["chunking_version"] == pipeline.CHUNKING_VERSION for row in gold))

    def test_empty_pdf_pages_are_reported_as_warnings(self) -> None:
        pdf = self.source("source.pdf", "placeholder")
        self.write_manifest([{
            "source_document_id": "pdf-source", "source_file": str(pdf),
            "document_type": "judgment", "official_title": "Test Judgment",
        }])
        with patch("src.pipeline.extract_text_with_quality", return_value=("A readable legal passage.", [2])):
            report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["status"], "completed_with_warnings")
        self.assertEqual(report["warnings"][0]["code"], "empty_text_pages")
        self.assertTrue((self.output / pipeline.QUALITY_REPORT_NAME).is_file())

    def test_legacy_extraction_cache_is_reused_with_quality_warning(self) -> None:
        pdf = self.source("legacy.pdf", "placeholder")
        self.write_manifest([{
            "source_document_id": "legacy", "source_file": str(pdf),
            "document_type": "judgment", "official_title": "Test Judgment",
        }])
        with patch("src.pipeline.extract_text_with_quality", return_value=("A readable legal passage.", [])):
            pipeline.build(self.manifest, self.output)
        bronze_path = self.output / "bronze_documents.jsonl"
        legacy_bronze = [json.loads(line) for line in bronze_path.read_text(encoding="utf-8").splitlines()]
        legacy_bronze[0].pop("empty_text_pages")
        legacy_bronze[0].pop("page_quality_status")
        pipeline.write_jsonl(bronze_path, legacy_bronze)

        with patch("src.pipeline.extract_text_with_quality", side_effect=AssertionError("must reuse cached text")):
            report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["counts"]["files_reused"], 1)
        self.assertEqual(report["counts"]["files_reprocessed"], 0)
        self.assertEqual(report["counts"]["sources_with_unknown_page_quality"], 1)
        self.assertEqual(report["warnings"][0]["code"], "page_quality_not_recorded")

    def test_extraction_failure_preserves_previous_outputs_and_writes_report(self) -> None:
        source = self.source("broken.pdf", "placeholder")
        self.write_manifest([{
            "source_document_id": "broken", "source_file": str(source),
            "document_type": "judgment", "official_title": "Test Judgment",
        }])
        self.output.mkdir()
        gold_path = self.output / "gold_chunks.jsonl"
        gold_path.write_text('{"chunk_id":"previous"}\n', encoding="utf-8")
        with patch("src.pipeline.extract_text_with_quality", side_effect=ValueError("bad pdf")):
            report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["outputs_published"])
        self.assertIn('"previous"', gold_path.read_text(encoding="utf-8"))
        saved_report = json.loads((self.output / pipeline.QUALITY_REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(saved_report["errors"][0]["code"], "extraction_failed")

    def test_duplicate_passages_fail_quality_gate(self) -> None:
        repeated = "same " * 560
        source = self.source("duplicate.txt", f"{repeated}\n\n{repeated}")
        self.write_manifest([{
            "source_document_id": "duplicate", "source_file": str(source),
            "document_type": "judgment", "official_title": "Test Judgment",
        }])
        report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["status"], "failed")
        self.assertIn("duplicate_chunk_text", {issue["code"] for issue in report["errors"]})
        self.assertFalse((self.output / "gold_chunks.jsonl").exists())

    def test_statute_schedule_rows_are_not_mistaken_for_section_headings(self) -> None:
        source = self.source(
            "act.txt",
            "1. Short title.\nThis Act has a short title.\n\n"
            "2. Definitions.\nWords have the meanings set out here.\n"
            "section 8, section 9 and section 10 of the Act also apply.\n\n"
            "THE FIRST SCHEDULE\nClassification of offences\n"
            "7 years and fine.\n7 years and fine.\n",
        )
        self.write_manifest([{
            "source_document_id": "act", "source_file": str(source),
            "document_type": "statute", "official_title": "Test Act",
        }])

        report = pipeline.build(self.manifest, self.output)

        self.assertEqual(report["status"], "success")
        chunks = [
            json.loads(line)
            for line in (self.output / "gold_chunks.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([chunk["section_number"] for chunk in chunks[:2]], ["1", "2"])
        self.assertTrue(chunks[-1]["heading"].startswith("Schedule part "))
        self.assertEqual(chunks[-1]["section_number"], "")


if __name__ == "__main__":
    unittest.main()
