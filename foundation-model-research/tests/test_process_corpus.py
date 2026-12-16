import json
import tempfile
import unittest
from pathlib import Path

from scripts.context_data_builder import (
    _write_dataset,
    build_context01,
    build_context02,
)
from scripts.process_corpus import (
    DocumentValidationError,
    assign_split,
    clean_text,
    process_corpus,
    validate_record,
)


class TwoContextCorpusProcessingTests(unittest.TestCase):
    def test_clean_text_normalizes_html_controls_and_whitespace(self):
        self.assertEqual(
            clean_text("  Cafe\u0301 <b>world</b><script>drop()</script>\x00  "),
            "Café world",
        )

    def test_split_is_deterministic_for_document_id_and_seed(self):
        self.assertEqual(assign_split("stable-id", 1729), assign_split("stable-id", 1729))
        self.assertIn(assign_split("stable-id", 1729), {"train", "validation", "test"})

    def test_context_metadata_is_required(self):
        with self.assertRaisesRegex(DocumentValidationError, "context_id"):
            validate_record(
                {"context_id": "english", "approval_status": "approved"},
                "general",
                "fixture.jsonl:1",
            )

    def test_two_context_datasets_are_processed_with_global_deduplication(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_root = root / "datasets"
            _write_dataset(input_root, "general", build_context01(600, 1729), 1729)
            _write_dataset(input_root, "indonesia", build_context02(600, 1729), 1729)
            output = root / "processed"

            report = process_corpus(input_root, output, seed=1729)

            self.assertEqual(set(report["allowed_context_ids"]), {"general", "indonesia"})
            self.assertGreater(report["contexts"]["general"]["approved_documents"], 0)
            self.assertGreater(report["contexts"]["indonesia"]["approved_documents"], 0)
            for context_id in ("general", "indonesia"):
                split_files = list((output / context_id).glob("*.jsonl"))
                self.assertTrue(split_files)
                records = [
                    json.loads(line)
                    for path in split_files
                    for line in path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertTrue(
                    all(item["context_id"] == context_id for item in records)
                )
                self.assertTrue(
                    all(item["processing_status"] == "processed" for item in records)
                )
            self.assertFalse((output / "data").exists())

    def test_unapproved_dataset_is_audited_but_never_processed(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_root = root / "datasets"
            _write_dataset(input_root, "general", build_context01(20, 7), 7)
            manifest_path = input_root / "general" / "general-synthetic-v1" / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["approval_status"] = "pending"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "processed"

            report = process_corpus(input_root, output, seed=7)

            self.assertEqual(report["contexts"]["general"]["approved_documents"], 0)
            self.assertEqual(report["dataset_audit"][0]["decision"], "DENIED")
            self.assertFalse(any((output / "general").glob("*.jsonl")))
            self.assertNotIn(
                "Jika 8 ditambah 8",
                (output / "dataset_audit.json").read_text(),
            )

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "processed"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                process_corpus(root / "datasets", output, seed=1729)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
