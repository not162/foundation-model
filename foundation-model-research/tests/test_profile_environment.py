import json
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.profile_environment import (
    LANGUAGES,
    build_profile,
    data_inventory,
    memory_info,
)


class EnvironmentProfileTests(unittest.TestCase):
    def test_inventory_reports_missing_language_directories_as_empty(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            inventory = data_inventory(Path(temporary_directory))

        self.assertEqual(set(inventory), set(LANGUAGES))
        self.assertTrue(
            all(
                item == {"file_count": 0, "total_bytes": 0}
                for item in inventory.values()
            )
        )

    def test_inventory_counts_files_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            language_root = Path(temporary_directory) / "raw" / "english"
            language_root.mkdir(parents=True)
            (language_root / "one.txt").write_text("hello", encoding="utf-8")
            (language_root / "two.txt").write_text("world!", encoding="utf-8")

            inventory = data_inventory(Path(temporary_directory))

        self.assertEqual(inventory["english"], {"file_count": 2, "total_bytes": 11})

    def test_memory_info_returns_positive_available_memory(self):
        memory = memory_info()

        self.assertGreater(memory["total_bytes"], 0)
        self.assertGreater(memory["available_bytes"], 0)
        self.assertLessEqual(memory["available_bytes"], memory["total_bytes"])

    def test_profile_marks_memory_gate_from_available_bytes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch(
                "scripts.profile_environment.memory_info",
                return_value={
                    "total_bytes": 8 * 1024**3,
                    "available_bytes": int(1.5 * 1024**3),
                },
            ), patch(
                "scripts.profile_environment.gpu_info",
                return_value={"status": "not_detected", "devices": []},
            ):
                profile = build_profile(Path(temporary_directory))

        self.assertFalse(profile["training_resource_gate"]["passed"])
        self.assertEqual(
            profile["training_resource_gate"]["available_memory_gib"], 1.5
        )
        self.assertFalse(profile["optional_runtime"]["torch_runtime_imported"])
        self.assertEqual(
            json.loads(json.dumps(profile))["platform"]["system"], platform.system()
        )


if __name__ == "__main__":
    unittest.main()
