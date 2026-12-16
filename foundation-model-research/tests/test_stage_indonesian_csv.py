import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.stage_indonesian_csv import compose_document, stage_csv


class IndonesianCsvStagingTests(unittest.TestCase):
    def test_compose_document_preserves_available_linguistic_fields(self):
        text = compose_document(
            {
                "key": "rumah",
                "nama": "rumah",
                "kelas": "nomina",
                "submakna": "bangunan untuk tempat tinggal",
                "contoh": "Rumah itu luas.",
            }
        )

        self.assertIn("Lema: rumah", text)
        self.assertIn("kelas: nomina", text)
        self.assertIn("submakna: bangunan untuk tempat tinggal", text)

    def test_csv_is_staged_as_pending_and_not_training_admitted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "data.csv"
            fieldnames = ["key", "nama", "kelas", "submakna", "etimologi"]
            with input_path.open("w", encoding="utf-8", newline="") as source:
                writer = csv.DictWriter(source, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "key": "rumah",
                        "nama": "rumah",
                        "kelas": "nomina",
                        "submakna": "bangunan untuk tempat tinggal",
                        "etimologi": "",
                    }
                )
            output = root / "pending" / "indonesia"

            report = stage_csv(input_path, output)

            self.assertFalse(report["training_admitted"])
            self.assertEqual(report["staged_documents"], 1)
            record = json.loads(
                (
                    output / "indonesia_pending_review.jsonl"
                ).read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(record["language"], "indonesia")
            self.assertEqual(record["license_review_status"], "pending")
            self.assertIsNone(record["quality_score"])
            self.assertIsNone(record["collection_date"])

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_path = root / "data.csv"
            input_path.write_text(
                "key,nama,kelas,submakna\nrumah,rumah,nomina,bangunan\n",
                encoding="utf-8",
            )
            output = root / "pending"
            output.mkdir()
            (output / "keep.txt").write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                stage_csv(input_path, output)


if __name__ == "__main__":
    unittest.main()
