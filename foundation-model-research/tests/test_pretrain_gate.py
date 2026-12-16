import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.pretrain import configure_cpu_threads, startup_gate


class PretrainingGateTests(unittest.TestCase):
    def test_cpu_thread_configuration_is_resource_bounded(self):
        threads = configure_cpu_threads()
        self.assertEqual(threads["intraop_threads"], 2)
        self.assertEqual(threads["interop_threads"], 1)

    def test_startup_gate_reports_missing_data_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            gate = startup_gate(
                root,
                root / "data",
                root / "tokenizer.json",
            )

        self.assertFalse(gate["passed"])
        failures = "\n".join(gate["failures"])
        self.assertIn("processed data directory", failures)
        self.assertIn("independent tokenizer", failures)
        if not gate["profile"]["training_resource_gate"]["passed"]:
            self.assertIn("2 GiB", failures)

    @patch(
        "scripts.pretrain.build_profile",
        return_value={"training_resource_gate": {"passed": False}},
    )
    def test_startup_gate_rejects_insufficient_memory(self, _build_profile):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            gate = startup_gate(root, root / "data", root / "tokenizer.json")

        self.assertFalse(gate["passed"])
        self.assertIn(
            "available RAM is below the configured 2 GiB training safety floor",
            gate["failures"],
        )


if __name__ == "__main__":
    unittest.main()
