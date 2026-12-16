import tempfile
import unittest
from pathlib import Path

from scripts.alignment_gate import dpo_gate, rl_gate, validate_sft_record
from scripts.context_data_builder import build_context01, build_context02
from scripts.safety_benchmark import build_catalog


class ContextAndGateTests(unittest.TestCase):
    def test_general_context_has_expected_context_and_provenance(self):
        rows = build_context01(600, 1729)
        self.assertEqual(len(rows), 600)
        self.assertTrue(all(row["context_id"] == "general" for row in rows))
        self.assertTrue(all(row["language"] == "id" for row in rows))
        self.assertTrue(all(row["provenance"]["dataset_type"] == "synthetic" for row in rows))

    def test_indonesian_context_has_language_and_provenance(self):
        rows = build_context02(600, 1729)
        self.assertEqual(len(rows), 600)
        self.assertTrue(all(row["context_id"] == "indonesia" for row in rows))
        self.assertTrue(all(row["language"] == "id" for row in rows))
        self.assertTrue(all(row["response"] for row in rows))

    def test_sft_record_is_maskable_and_approved(self):
        reasons = validate_sft_record({
            "instruction": "Apa itu inflasi?",
            "response": "Inflasi adalah kenaikan harga.",
            "context_id": "general",
            "language": "id",
            "approval_status": "approved",
            "consent_status": "granted",
            "permitted_usage": ["model_training"],
        })
        self.assertEqual(reasons, [])

    def test_alignment_gates_default_to_insufficient_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dpo = dpo_gate(root / "preferences.jsonl")
            rl = rl_gate(root / "rewards.jsonl")
        self.assertEqual(dpo["status"], "insufficient_data")
        self.assertEqual(rl["status"], "insufficient_data")

    def test_safety_and_benchmark_catalog_requires_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            report = build_catalog(Path(temporary_directory))
        self.assertTrue(report["checkpoint_required"])
        self.assertGreater(report["safety_cases"], 0)
        self.assertGreater(report["benchmark_cases"], 0)


if __name__ == "__main__":
    unittest.main()
