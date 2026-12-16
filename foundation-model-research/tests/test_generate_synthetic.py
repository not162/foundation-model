import json
import tempfile
import unittest
from pathlib import Path

from scripts.context_data_builder import build_context01, build_context02
from scripts.generate_synthetic import generate_synthetic, math_sample


class SyntheticGenerationTests(unittest.TestCase):
    def test_math_template_is_arithmetically_correct(self):
        for index in range(50):
            sample = math_sample(index)
            operands = sample["response"].split()
            self.assertEqual(
                int(operands[0]) + int(operands[2]),
                sample["answer"],
            )

    def test_seed_contexts_have_unique_examples(self):
        for builder in (build_context01, build_context02):
            rows = builder(600, 1729)
            self.assertEqual(len(rows), 600)
            self.assertEqual(len({row["text"] for row in rows}), 600)

    def test_generation_is_deterministic_and_separate_from_human_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report = generate_synthetic(
                root / "synthetic-v1", 12, 1729, context_id="general"
            )
            rows = [
                json.loads(line)
                for line in (
                    root / "synthetic-v1" / "documents.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(report["count"], 12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["document_id"] for row in rows}), 12)
        self.assertTrue(all(row["context_id"] == "general" for row in rows))
        self.assertTrue(all(row["provenance"]["dataset_type"] == "synthetic" for row in rows))

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "synthetic"
            output.mkdir()
            (output / "keep.txt").write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                generate_synthetic(output, 10, 1729, context_id="indonesia")


if __name__ == "__main__":
    unittest.main()
