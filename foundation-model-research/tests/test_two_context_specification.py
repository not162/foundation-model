import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from scripts.api import app
from scripts.checkpoint_utils import save_checkpoint, verify_checkpoint
from scripts.context_data_builder import (
    _write_dataset,
    build_context01,
    build_context02,
)
from scripts.context_policy import ALLOWED_CONTEXT_IDS, load_research_config, validate_context_id
from scripts.dataset_license_gate import evaluate_dataset_metadata
from scripts.decoder_model import TwoMillionEmbeddingModel
from scripts.model_math import estimate_model_parameters, estimate_training_memory
from scripts.pretrain import iter_training_sequences, iter_validation_sequences
from scripts.process_two_contexts import process_contexts
from scripts.privacy_filter import redact_sensitive_text, safe_log_message
from scripts.train_tokenizer import train_tokenizer
from tokenizers import Tokenizer


def explicit_result(test_name):
    def decorate(test):
        def run(self):
            try:
                test(self)
            except Exception:
                print(f"FAIL {test_name}", flush=True)
                raise
            print(f"PASS {test_name}", flush=True)

        return run

    return decorate


class StubTokenizer:
    def encode(self, text):
        return type("Encoding", (), {"ids": [index % 262 for index in range(300)]})()


def write_processed_record(root: Path, context_id: str, split: str, document_id: str):
    directory = root / context_id
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "document_id": document_id,
        "context_id": context_id,
        "language": "id",
        "approval_status": "approved",
        "consent_status": "not_applicable",
        "processing_status": "processed",
        "text": "Contoh bahasa Indonesia untuk pengujian konteks.",
    }
    with (directory / f"{split}.jsonl").open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_and_process(root: Path, general_count=80, indonesia_count=80) -> Path:
    datasets = root / "datasets"
    _write_dataset(datasets, "general", build_context01(general_count, 1729), 1729)
    _write_dataset(datasets, "indonesia", build_context02(indonesia_count, 1729), 1729)
    output = root / "processed"
    process_contexts(datasets, output, 1729)
    return output


class TwoContextSpecificationTests(unittest.TestCase):
    @explicit_result("test_two_context_only")
    def test_two_context_only(self):
        self.assertEqual(ALLOWED_CONTEXT_IDS, {"general", "indonesia"})
        with self.assertRaises(ValueError):
            validate_context_id("english")

    @explicit_result("test_context_assignment")
    def test_context_assignment(self):
        general = build_context01(8, 11)
        indonesia = build_context02(8, 11)
        self.assertTrue(all(row["context_id"] == "general" for row in general))
        self.assertTrue(all(row["context_id"] == "indonesia" for row in indonesia))
        self.assertTrue(all(row["language"] == "id" for row in general + indonesia))

    @explicit_result("test_document_uniqueness")
    def test_document_uniqueness(self):
        general = build_context01(60, 19)
        indonesia = build_context02(60, 19)
        ids = [row["document_id"] for row in general + indonesia]
        general_texts = {row["text"] for row in general}
        indonesia_texts = {row["text"] for row in indonesia}
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(general_texts.intersection(indonesia_texts))

    @explicit_result("test_csv_license_gate")
    def test_csv_license_gate(self):
        approved = evaluate_dataset_metadata(
            {
                "dataset_id": "fixture",
                "filename": "fixture.csv",
                "source": "verified source",
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "consent_status": "granted",
                "approval_status": "approved",
                "approved_by": "data steward",
                "approval_timestamp": "2026-01-01T00:00:00Z",
                "permitted_usage": ["model_training"],
                "context_id": "indonesia",
            }
        )
        self.assertEqual(approved["decision"], "APPROVED")
        self.assertEqual(evaluate_dataset_metadata({})["decision"], "DENIED")

    @explicit_result("test_unapproved_data_rejection")
    def test_unapproved_data_rejection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            datasets = root / "datasets"
            _write_dataset(datasets, "general", build_context01(20, 7), 7)
            manifest_path = (
                datasets / "general" / "general-synthetic-v1" / "manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["approval_status"] = "pending"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            processed = root / "processed"
            report = process_contexts(datasets, processed, 7)
            self.assertEqual(report["contexts"]["general"]["approved_documents"], 0)
            self.assertFalse((processed / "general").exists())

    @explicit_result("test_embedding_dimension_765")
    def test_embedding_dimension_765(self):
        model = TwoMillionEmbeddingModel()
        self.assertEqual(model.embedding_dimension, 765)
        self.assertEqual(model.config["hidden_size"], 765)

    @explicit_result("test_attention_dimension_compatibility")
    def test_attention_dimension_compatibility(self):
        model = TwoMillionEmbeddingModel()
        self.assertEqual(765 % 15, 0)
        self.assertEqual(model.config["head_dim"], 51)
        logits, _ = model(torch.randint(0, 262, (1, 4)))
        self.assertEqual(tuple(logits.shape), (1, 4, 262))

    @explicit_result("test_parameter_count_2m")
    def test_parameter_count_2m(self):
        config = load_research_config()["model"]
        model = TwoMillionEmbeddingModel()
        actual = model.trainable_parameter_count()
        estimate = estimate_model_parameters(
            config["vocab_size"],
            config["context_length"],
            config["layers"],
            config["hidden_size"],
            config["attention_heads"],
            config["intermediate_size"],
            config["tie_embeddings"],
        )
        self.assertEqual(actual, estimate["trainable"])
        self.assertEqual(actual, 2598705)
        self.assertLessEqual(
            abs(actual - config["target_parameters"]),
            config["target_parameters"] * config["parameter_tolerance_fraction"],
        )

    @explicit_result("test_random_initialization")
    def test_random_initialization(self):
        first = TwoMillionEmbeddingModel(seed=29)
        repeated = TwoMillionEmbeddingModel(seed=29)
        different = TwoMillionEmbeddingModel(seed=30)
        first_parameter = next(first.parameters())
        self.assertTrue(torch.equal(first_parameter, next(repeated.parameters())))
        self.assertFalse(torch.equal(first_parameter, next(different.parameters())))
        self.assertEqual(first.config["initialization"], "random")

    @explicit_result("test_pretrained_loading_disabled")
    def test_pretrained_loading_disabled(self):
        model = TwoMillionEmbeddingModel()
        self.assertFalse(model.config["pretrained_model_used"])
        self.assertEqual(model.config["initialization"], "random")

    @explicit_result("test_tokenizer_compatibility")
    def test_tokenizer_compatibility(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            processed = build_and_process(root, 30, 30)
            report = train_tokenizer(
                processed, root / "tokenizer", vocab_size=262, seed=1729
            )
            tokenizer = Tokenizer.from_file(
                str(root / "tokenizer" / "tokenizer.json")
            )
            for context_id in ALLOWED_CONTEXT_IDS:
                ids = tokenizer.encode(
                    f"<|context_{context_id}|>\nContoh teks."
                ).ids
                self.assertTrue(ids)
            self.assertEqual(report["actual_vocab_size"], 262)

    @explicit_result("test_general_data_pipeline")
    def test_general_data_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            processed = build_and_process(Path(temporary_directory), 24, 0)
            records = [
                json.loads(line)
                for path in (processed / "general").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(records)
            self.assertTrue(all(record["context_id"] == "general" for record in records))

    @explicit_result("test_indonesia_data_pipeline")
    def test_indonesia_data_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            processed = build_and_process(Path(temporary_directory), 0, 24)
            records = [
                json.loads(line)
                for path in (processed / "indonesia").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(records)
            self.assertTrue(all(record["language"] == "id" for record in records))

    @explicit_result("test_train_validation_test_leakage")
    def test_train_validation_test_leakage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            processed = build_and_process(Path(temporary_directory), 600, 600)
            documents_by_split = {split: set() for split in ("train", "validation", "test")}
            for context_id in ALLOWED_CONTEXT_IDS:
                for split in documents_by_split:
                    path = processed / context_id / f"{split}.jsonl"
                    if path.is_file():
                        documents_by_split[split].update(
                            json.loads(line)["document_id"]
                            for line in path.read_text(encoding="utf-8").splitlines()
                        )
            self.assertTrue(documents_by_split["train"])
            self.assertTrue(documents_by_split["validation"])
            self.assertTrue(documents_by_split["test"])
            self.assertFalse(documents_by_split["train"] & documents_by_split["validation"])
            self.assertFalse(documents_by_split["train"] & documents_by_split["test"])
            self.assertFalse(documents_by_split["validation"] & documents_by_split["test"])

    @explicit_result("test_context_sampling")
    def test_context_sampling(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data = Path(temporary_directory)
            write_processed_record(data, "general", "train", "general-1")
            write_processed_record(data, "indonesia", "train", "indonesia-1")
            balanced = list(iter_training_sequences(data, StubTokenizer(), 8, "balanced"))
            general_only = list(
                iter_training_sequences(data, StubTokenizer(), 8, "general_focused")
            )
            self.assertEqual({item[0] for item in balanced}, ALLOWED_CONTEXT_IDS)
            self.assertTrue(general_only)
            self.assertEqual({item[0] for item in general_only}, {"general"})

    @explicit_result("test_loss_tracking")
    def test_loss_tracking(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data = Path(temporary_directory)
            for context_id in ALLOWED_CONTEXT_IDS:
                write_processed_record(data, context_id, "validation", f"{context_id}-v1")
            model = TwoMillionEmbeddingModel()
            losses = {}
            for context_id, inputs, labels in iter_validation_sequences(
                data, StubTokenizer(), 8
            ):
                _, loss = model(inputs, labels)
                self.assertTrue(torch.isfinite(loss))
                losses.setdefault(context_id, []).append(float(loss.item()))
            self.assertEqual(set(losses), ALLOWED_CONTEXT_IDS)
            self.assertTrue(all(losses.values()))

    @explicit_result("test_checkpoint_integrity")
    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "model.pt"
            model = TwoMillionEmbeddingModel()
            save_checkpoint(
                path,
                {
                    "initialization": "random",
                    "pretrained_model_used": False,
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                },
            )
            self.assertTrue(verify_checkpoint(path)["verified"])
            with path.open("ab") as destination:
                destination.write(b"tamper")
            with self.assertRaises(RuntimeError):
                verify_checkpoint(path)

    @explicit_result("test_api_model_consistency")
    def test_api_model_consistency(self):
        config = load_research_config()["model"]
        model = TwoMillionEmbeddingModel()
        self.assertEqual(model.config["vocab_size"], config["vocab_size"])
        self.assertEqual(model.config["embedding_dimension"], config["embedding_dimension"])
        client = TestClient(app)
        with patch.dict(os.environ, {"FOUNDATION_CHECKPOINT": ""}):
            response = client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertIn("no_valid_approved_checkpoint", str(response.json()))

    @explicit_result("test_privacy_leakage")
    def test_privacy_leakage(self):
        redacted, labels = redact_sensitive_text(
            "Email secret@example.com, phone 081234567890, api_key=secret-token"
        )
        safe_path = safe_log_message(r"C:\private\dataset.csv")
        self.assertNotIn("secret@example.com", redacted)
        self.assertNotIn("081234567890", redacted)
        self.assertNotIn("secret-token", redacted)
        self.assertTrue(labels)
        self.assertNotIn("dataset.csv", safe_path)

    @explicit_result("test_memory_constraints")
    def test_memory_constraints(self):
        config = load_research_config()
        model = config["model"]
        estimate = estimate_training_memory(
            2598705,
            1,
            model["context_length"],
            model["hidden_size"],
            model["attention_heads"],
            model["layers"],
        )
        self.assertEqual(config["training"]["physical_batch_size"], 1)
        self.assertEqual(config["training"]["gradient_accumulation"], 16)
        self.assertLess(estimate["estimated_basic_plus_activations_bytes"], 8 * 1024**3)

    @explicit_result("test_cross_context_benchmark")
    def test_cross_context_benchmark(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks"
        general = json.loads((root / "general" / "suite.json").read_text(encoding="utf-8"))
        indonesia = json.loads(
            (root / "indonesia" / "suite.json").read_text(encoding="utf-8")
        )
        cross = json.loads(
            (root / "cross_context" / "suite.json").read_text(encoding="utf-8")
        )
        self.assertEqual(general["context_id"], "general")
        self.assertEqual(indonesia["context_id"], "indonesia")
        self.assertIn("catastrophic_forgetting", cross["metrics"])
        self.assertIsNone(general["results"])
        self.assertIsNone(indonesia["results"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
