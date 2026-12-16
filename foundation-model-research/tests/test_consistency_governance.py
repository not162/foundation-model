import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.checkpoint_utils import save_checkpoint, verify_checkpoint
from scripts.dataset_license_gate import (
    audit_csv_dataset,
    evaluate_dataset_metadata,
)
from scripts.decoder_model import TwoMillionEmbeddingModel
from scripts.privacy_filter import redact_sensitive_text, safe_log_message


class ConsistencyGovernanceTests(unittest.TestCase):
    def test_parameter_count_and_embedding_dimension(self):
        model = TwoMillionEmbeddingModel(
            vocab_size=128,
            context_length=256,
            hidden_size=765,
            attention_heads=15,
            embedding_dimension=765,
            intermediate_size=64,
            seed=1729,
        )
        count = model.trainable_parameter_count()
        self.assertEqual(model.embedding_dimension, 765)
        self.assertEqual(model.config["head_dim"], 51)
        self.assertGreater(count, 1_500_000)
        self.assertLess(count, 2_700_000)

    def test_random_initialization_gradient_and_forward(self):
        torch.manual_seed(1729)
        model = TwoMillionEmbeddingModel()
        input_ids = torch.randint(0, 128, (2, 16))
        labels = torch.randint(0, 128, (2, 16))
        logits, loss = model(input_ids, labels)
        loss.backward()
        finite = all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )

        self.assertEqual(tuple(logits.shape), (2, 16, 262))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(finite)

    def test_checkpoint_save_resume_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model = TwoMillionEmbeddingModel(seed=1729)
            checkpoint = Path(temporary_directory) / "mini.pt"
            save_checkpoint(
                checkpoint,
                {
                    "initialization": "random",
                    "pretrained_model_used": False,
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                },
            )
            verification = verify_checkpoint(checkpoint)

        self.assertTrue(verification["verified"])

    def test_csv_license_gate_denies_missing_or_unknown_license(self):
        denied = evaluate_dataset_metadata({})
        unknown = evaluate_dataset_metadata(
            {
                "dataset_id": "csv-1",
                "filename": "data.csv",
                "source": "source",
                "license": "unknown",
                "license_url": "https://example.invalid",
                "consent_status": "granted",
                "approval_status": "approved",
                "approved_by": "reviewer",
                "approval_timestamp": "2026-01-01T00:00:00Z",
                "permitted_usage": ["model_training"],
            }
        )

        self.assertEqual(denied["decision"], "DENIED")
        self.assertEqual(unknown["decision"], "DENIED")

    def test_csv_license_gate_accepts_only_approved_training_permission(self):
        approved = evaluate_dataset_metadata(
            {
                "dataset_id": "csv-1",
                "filename": "data.csv",
                "source": "verified source",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "consent_status": "granted",
                "approval_status": "approved",
                "approved_by": "data steward",
                "approval_timestamp": "2026-01-01T00:00:00Z",
                "permitted_usage": ["model_training", "evaluation"],
                "context_id": "indonesia",
            }
        )
        self.assertEqual(approved["decision"], "APPROVED")

    def test_csv_audit_report_contains_hash_and_decision(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / "data.csv"
            dataset.write_text("key,nama\nrumah,rumah\n", encoding="utf-8")
            metadata = root / "license.json"
            metadata.write_text(
                json.dumps({
                    "dataset_id": "csv-1",
                    "filename": "data.csv",
                    "source": "none",
                    "license": "unknown",
                    "license_url": "",
                    "consent_status": "missing",
                    "approval_status": "pending",
                    "approved_by": "",
                    "approval_timestamp": "",
                    "permitted_usage": [],
                }),
                encoding="utf-8",
            )
            report = audit_csv_dataset(dataset, metadata)

        self.assertEqual(report["decision"], "DENIED")
        self.assertEqual(len(report["sha256"]), 64)

    def test_privacy_filter_redacts_pii_secrets_and_paths(self):
        redacted, labels = redact_sensitive_text(
            "Email a@example.com, nomor 081234567890, password=secret"
        )
        safe = safe_log_message("C:\\Users\\private\\data.csv password=secret")

        self.assertIn("[REDACTED]", redacted)
        self.assertIn("email", labels)
        self.assertNotIn("081234567890", redacted)
        self.assertIn("[REDACTED_PATH]", safe)


if __name__ == "__main__":
    unittest.main()
