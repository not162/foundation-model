import json
import tempfile
import unittest
from pathlib import Path

from scripts.ingest_data_csv import ingest_provenance_template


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
                        "training_admitted": True,
                        "license_review_status": "approved",
                        "source_owner": "verified source owner",
                        "exact_source_attribution": "verified attribution",
                        "exact_license": "verified exact terms",
                        "license_evidence": "local evidence reference",
                        "collection_date": "2026-01-01",
                        "quality_score": 0.8,
                        "reviewer": "reviewer",
                        "review_date": "2026-01-02",
                    }
                ),
                encoding="utf-8",
            )
            approved = ingest_provenance_template(template)

        self.assertTrue(approved["training_admitted"])


if __name__ == "__main__":
    unittest.main()
