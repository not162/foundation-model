#!/usr/bin/env python
"""Check and execute the 00-13 pipeline phases within configured gates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PHASES = (
    "00_governance",
    "01_human_data",
    "02_data_processing",
    "03_tokenizer",
    "04_pretraining",
    "05_midtraining",
    "06_synthetic_data",
    "07_alignment",
    "08_sft",
    "09_preference_optimization",
    "10_reinforcement_learning",
    "11_safety",
    "12_benchmark",
    "13_deployment",
)


def phase_report(project_root: Path) -> dict:
    phases: dict[str, dict] = {}
    for phase in PHASES:
        path = project_root / phase
        phases[phase] = {
            "directory_exists": path.is_dir(),
            "status": "implemented" if path.is_dir() and any(path.iterdir()) else "not_started",
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phases": phases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()
    report = phase_report(args.project_root.resolve())
    if args.run_tests:
        tests = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=args.project_root.resolve(),
            text=True,
            capture_output=True,
            check=False,
        )
        report["tests"] = {
            "passed": tests.returncode == 0,
            "exit_code": tests.returncode,
            "stdout": tests.stdout[-4000:],
            "stderr": tests.stderr[-4000:],
        }
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.run_tests and report["tests"]["passed"] is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
