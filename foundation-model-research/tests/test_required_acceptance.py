import json
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from scripts.api import app
from scripts.checkpoint_utils import save_checkpoint, verify_checkpoint
from scripts.dataset_license_gate import evaluate_dataset_metadata
from scripts.decoder_model import TwoMillionEmbeddingModel


class RequiredAcceptanceTests(unittest.TestCase):
    def test_pretrained_loading_disabled(self):
        model = TwoMillionEmbeddingModel(seed=1729)
        self.assertFalse(model.config["pretrained_model_used"])
        self.assertEqual(model.config["initialization"], "random")

    def test_consent_validation(self):
        metadata = {
            "dataset_id": "d",
            "filename": "data.csv",
            "source": "source",
            "license": "CC BY 4.0",
            "license_url": "https://example.invalid/license",
            "consent_status": "missing",
            "approval_status": "approved",
            "approved_by": "reviewer",
            "approval_timestamp": "2026-01-01T00:00:00Z",
            "permitted_usage": ["model_training"],
            "context_id": "indonesia",
        }
        self.assertEqual(evaluate_dataset_metadata(metadata)["decision"], "DENIED")

    def test_data_provenance(self):
        metadata = {
            "dataset_id": "",
            "filename": "data.csv",
            "source": "",
            "license": "unknown",
            "license_url": "",
            "consent_status": "missing",
            "approval_status": "pending",
            "approved_by": "",
            "approval_timestamp": "",
            "permitted_usage": [],
            "context_id": "general",
        }
        result = evaluate_dataset_metadata(metadata)
        self.assertEqual(result["decision"], "DENIED")
        self.assertGreaterEqual(len(result["reasons"]), 1)

    def test_api_model_consistency(self):
        model = TwoMillionEmbeddingModel()
        config = model.config
        self.assertEqual(config["embedding_dimension"], 765)
        self.assertEqual(config["hidden_size"], 765)
        self.assertEqual(config["attention_heads"], 15)
        self.assertEqual(config["head_dim"], 51)
        client = TestClient(app)
        response = client.get("/health")
        self.assertIn(response.status_code, {200, 503})
        if response.status_code == 503:
            self.assertIn("no_valid_approved_checkpoint", str(response.json()))

    def test_inference_validation(self):
        client = TestClient(app)
        response = client.post("/v1/embeddings", json={"text": ""})
        self.assertEqual(response.status_code, 422)

    def test_gradient_stability(self):
        torch.manual_seed(1729)
        model = TwoMillionEmbeddingModel()
        input_ids = torch.randint(0, 128, (1, 8))
        _, loss = model(input_ids, torch.randint(0, 128, (1, 8)))
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_memory_constraints(self):
        model = TwoMillionEmbeddingModel()
        parameter_count = model.trainable_parameter_count()
        persistent_fp32_adamw_bytes = 16 * parameter_count
        self.assertLess(persistent_fp32_adamw_bytes, 64 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
