import json
import tempfile
import unittest
from pathlib import Path

from scripts.checkpoint_utils import save_checkpoint, verify_checkpoint
from scripts.experiment_registry import register_experiment, utc_timestamp


class CheckpointRegistryTests(unittest.TestCase):
    def test_checkpoint_round_trip_and_sha256_verification(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "base" / "pilot.pt"
            manifest = save_checkpoint(
                checkpoint,
                {
                    "initialization": "random",
                    "step": 1,
                    "values": {"weight": 1.25},
                },
            )
            verification = verify_checkpoint(checkpoint)

            self.assertTrue(verification["verified"])
            self.assertEqual(
                verification["manifest"]["sha256"],
                manifest["sha256"],
            )
            self.assertIn("step", verification["state_keys"])

    def test_checkpoint_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "pilot.pt"
            save_checkpoint(
                checkpoint,
                {"initialization": "random", "step": 1},
            )
            with checkpoint.open("ab") as modified:
                modified.write(b"tamper")

            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                verify_checkpoint(checkpoint)

    def test_experiment_registry_requires_all_fields_and_appends(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            registry = Path(temporary_directory) / "experiments.jsonl"
            experiment = {
                "experiment_id": "phase-0-test",
                "timestamp": utc_timestamp(),
                "model_config": {"initialization": "random"},
                "dataset_version": "none",
                "random_seed": 1729,
                "training_params": {"batch_size": 1},
                "hardware": {"gpu": "none"},
                "validation_metrics": {},
                "checkpoint_location": "none",
            }
            register_experiment(registry, experiment)
            register_experiment(registry, {**experiment, "experiment_id": "phase-0-test-2"})

            rows = [
                json.loads(line)
                for line in registry.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                [row["experiment_id"] for row in rows],
                ["phase-0-test", "phase-0-test-2"],
            )

    def test_experiment_registry_rejects_missing_required_field(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "missing required fields"):
                register_experiment(
                    Path(temporary_directory) / "experiments.jsonl",
                    {"experiment_id": "incomplete"},
                )


if __name__ == "__main__":
    unittest.main()
