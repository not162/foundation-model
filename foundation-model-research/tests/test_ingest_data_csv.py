import json
import tempfile
import unittest
from pathlib import Path

from scripts.ingest_data_csv import ingest_approved_csv, ingest_provenance_template


class CsvIngestionGateTests(unittest.TestCase):
    def test_pending_template_is_blocked(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            template = Path(temporary_directory) / "provenance.json"
            template.write_text(
                json.dumps(
                    {
                        "training_admitted": False,
                        "license_review_status": "pending",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(PermissionError):
                ingest_provenance_template(template)

    def test_complete_template_is_accepted(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            template = Path(temporary_directory) / "provenance.json"
            template.write_text(
                json.dumps(
                    {
                        "dataset_id": "id",
                        "filename": "data.csv",
                        "source": "verified source",
                        "license": "CC-BY-4.0",
                        "license_url": "https://creativecommons.org/licenses/by/4.0/",
                        "consent_status": "granted",
                        "approval_status": "approved",
                        "approved_by": "reviewer",
                        "approval_timestamp": "2026-01-02T00:00:00Z",
                        "permitted_usage": ["model_training"],
                        "context_id": "indonesia",
                    }
                ),
                encoding="utf-8",
            )
            approved = ingest_provenance_template(template)

        self.assertTrue(approved["training_admitted"])

    def test_approved_csv_is_converted_with_provenance(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "data.csv"
            csv_path.write_text(
                "key,nama,kelas,submakna\nrumah,rumah,nomina,bangunan untuk tempat tinggal\n",
                encoding="utf-8",
            )
            metadata = {
                "dataset_id": "dictionary-v1",
                "filename": "data.csv",
                "source": "verified dictionary source",
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "consent_status": "granted",
                "approval_status": "approved",
                "approved_by": "data steward",
                "approval_timestamp": "2026-01-02T00:00:00Z",
                "permitted_usage": ["model_training"],
                "context_id": "indonesia",
                "collection_date": "2026-01-01",
                "quality_score": 0.9,
                "domain": "vocabulary",
            }
            metadata_path = root / "metadata.json"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            report = ingest_approved_csv(csv_path, metadata_path, root / "datasets")

            self.assertEqual(report["decision"], "APPROVED")
            self.assertFalse(report["raw_csv_copied"])
            dataset_dir = root / "datasets" / "indonesia" / "dictionary-v1"
            manifest = json.loads((dataset_dir / "manifest.json").read_text())
            document = json.loads(
                (dataset_dir / "documents.jsonl").read_text().splitlines()[0]
            )
            self.assertEqual(manifest["context_id"], "indonesia")
            self.assertEqual(document["context_id"], "indonesia")
            self.assertEqual(document["approval_status"], "approved")
            self.assertEqual(document["processing_status"], "pending")

    def test_unapproved_csv_never_creates_dataset_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            csv_path = root / "data.csv"
            csv_path.write_text("key,nama\nrumah,rumah\n", encoding="utf-8")
            metadata_path = root / "metadata.json"
            metadata_path.write_text("{}", encoding="utf-8")
            dataset_root = root / "datasets"

            with self.assertRaises(PermissionError):
                ingest_approved_csv(csv_path, metadata_path, dataset_root)

            self.assertFalse(dataset_root.exists())


if __name__ == "__main__":
    unittest.main()
