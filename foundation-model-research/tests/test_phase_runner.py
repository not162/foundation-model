import tempfile
import unittest
from pathlib import Path

from scripts.phase_runner import phase_report


class PhaseRunnerTests(unittest.TestCase):
    def test_human_data_status_depends_on_actual_jsonl_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project = Path(temporary_directory)
            research_root = project / "foundation-model-research"
            report = phase_report(project)
            self.assertEqual(
                report["phases"]["01_human_data"]["status"],
                "blocked_no_approved_human_data",
            )

            human_data = research_root / "01_human_data" / "general"
            human_data.mkdir(parents=True)
            (human_data / "pending.jsonl").write_text("{}\n", encoding="utf-8")
            report = phase_report(project)
            self.assertEqual(
                report["phases"]["01_human_data"]["status"],
                "ready_for_review",
            )


if __name__ == "__main__":
    unittest.main()
