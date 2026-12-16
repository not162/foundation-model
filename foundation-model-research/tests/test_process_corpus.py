import json
import tempfile
import unittest
from pathlib import Path

from scripts.process_corpus import (
    DocumentValidationError,
    assign_split,
    clean_text,
    process_corpus,
    validate_record,
)


def valid_document(document_id="doc-1", text="Hello <b>world</b>"):
    return {
        "document_id": document_id,
        "language": "english",
        "source": "unit-test fixture",
        "license": "test fixture; not a corpus source",
        "license_review_status": "approved",
        "license_evidence": "unit-test fixture only",
        "domain": "test",
        "collection_date": "2026-01-01",
        "quality_score": 0.8,
        "processing_status": "pending",
        "text": text,
    }


class CorpusProcessingTests(unittest.TestCase):
    def test_clean_text_normalizes_html_controls_and_whitespace(self):
        self.assertEqual(
            clean_text("  Cafe\u0301 <b>world</b><script>drop()</script>\x00  "),
            "Café world",
        )

    def test_split_is_deterministic_for_document_id_and_seed(self):
        self.assertEqual(assign_split("stable-id", 1729), assign_split("stable-id", 1729))
        self.assertIn(assign_split("stable-id", 1729), {"train", "validation", "test"})

    def test_license_must_be_human_approved(self):
        record = valid_document()
        record["license_review_status"] = "pending"

        with self.assertRaisesRegex(DocumentValidationError, "human-reviewed"):
            validate_record(record, "english", "fixture.jsonl:1")

    def test_language_directory_must_match_document_metadata(self):
        with self.assertRaisesRegex(DocumentValidationError, "does not match directory"):
            validate_record(valid_document(), "indonesia", "fixture.jsonl:1")

    def test_processing_splits_documents_and_removes_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_language = root / "raw" / "english"
            raw_language.mkdir(parents=True)
            records = [
                valid_document("doc-one", "same text"),
                valid_document("doc-two", "same text"),
                valid_document("doc-three", "different text"),
            ]
            (raw_language / "sample.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in records),
                encoding="utf-8",
            )
            output = root / "processed" / "v1"

            report = process_corpus(root / "raw", output, seed=1729)

            self.assertEqual(report["totals"]["raw_documents"], 3)
            self.assertEqual(report["totals"]["valid_unique_documents"], 2)
            self.assertEqual(report["totals"]["exact_duplicates"], 1)
            self.assertEqual(report["totals"]["tokens"], None)
            output_records = [
                json.loads(line)
                for path in (output / "data" / "english").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(output_records), 2)
            self.assertTrue(all(item["processing_status"] == "processed" for item in output_records))
            self.assertEqual(
                {item["split"] for item in output_records},
                {assign_split(item["document_id"], 1729) for item in output_records},
            )

    def test_rejected_record_is_reported_without_becoming_training_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_language = root / "raw" / "english"
            raw_language.mkdir(parents=True)
            record = valid_document()
            record["license_review_status"] = "pending"
            (raw_language / "sample.jsonl").write_text(
                json.dumps(record) + "\n", encoding="utf-8"
            )
            output = root / "processed" / "v1"

            report = process_corpus(root / "raw", output, seed=1729)

            self.assertEqual(report["totals"]["rejected_documents"], 1)
            self.assertEqual(report["totals"]["valid_unique_documents"], 0)
            rejection = json.loads(
                (output / report["rejections_file"]).read_text(
                    encoding="utf-8"
                ).splitlines()[0]
            )
            self.assertIn("human-reviewed", rejection["reason"])
            self.assertFalse((output / "data").exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_language = root / "raw" / "english"
            raw_language.mkdir(parents=True)
            (raw_language / "sample.jsonl").write_text(
                json.dumps(valid_document()) + "\n", encoding="utf-8"
            )
            output = root / "processed" / "v1"
            output.mkdir(parents=True)
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                process_corpus(root / "raw", output, seed=1729)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
