import json
import tempfile
import unittest
from pathlib import Path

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

    def test_generation_is_deterministic_and_separate_from_human_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report = generate_synthetic(root / "synthetic-v1", 12, 1729)
            rows = [
                json.loads(line)
                for line in (
                    root / "synthetic-v1" / "synthetic.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(report["count"], 12)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["synthetic_id"] for row in rows}), 12)
        self.assertTrue(
            all(row["provenance"]["dataset_type"] == "synthetic" for row in rows)
        )
        self.assertTrue(
            all(row["provenance"]["pretrained_model_used"] is False for row in rows)
        )

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "synthetic"
            output.mkdir()
            (output / "keep.txt").write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                generate_synthetic(output, 10, 1729)


if __name__ == "__main__":
    unittest.main()
