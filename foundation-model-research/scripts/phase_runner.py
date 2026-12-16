#!/usr/bin/env python
"""Check and execute the 00-13 pipeline phases within configured gates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from .checkpoint_utils import verify_checkpoint
from .context_policy import ALLOWED_CONTEXT_IDS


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
    research_root = project_root / "foundation-model-research"
    if not research_root.is_dir():
        research_root = project_root
    scripts = research_root / "scripts"
    processed = research_root / "data" / "processed" / "two-context-v1"
    checkpoint_dir = research_root / "checkpoints"
    trained_checkpoint = False
    if checkpoint_dir.is_dir():
        for checkpoint_path in checkpoint_dir.rglob("pretraining-final.pt"):
            try:
                verify_checkpoint(checkpoint_path)
                state = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
            except (FileNotFoundError, RuntimeError, ValueError):
                continue
            if (
                int(state.get("step", 0)) > 0
                and state.get("pretrained_model_used") is False
                and state.get("initialization") == "random"
            ):
                trained_checkpoint = True
                break
    human_data_present = any(
        path.is_file()
        for context_id in ALLOWED_CONTEXT_IDS
        for path in (research_root / "01_human_data" / context_id).rglob("*.jsonl")
    )
    tokenizer_present = (
        research_root / "03_tokenizer" / "artifacts" / "v1" / "tokenizer.json"
    ).is_file()
    synthetic_data_present = all(
        (
            research_root
            / "datasets"
            / context_id
            / f"{context_id}-synthetic-v1"
            / "manifest.json"
        ).is_file()
        for context_id in ALLOWED_CONTEXT_IDS
    )
    processed_present = (processed / "dataset_audit.json").is_file()
    benchmark_results = any(
        path.name.endswith("_results.json")
        for path in (research_root / "benchmarks").rglob("*")
        if path.is_file()
    ) if (research_root / "benchmarks").is_dir() else False
    checks = {
        "00_governance": (
            (research_root / "configs" / "research.yaml").is_file()
            and (research_root / "00_governance" / "research_protocol.md").is_file(),
            "implemented",
            "central two-context policy and protocol",
        ),
        "01_human_data": (
            human_data_present,
            "ready_for_review" if human_data_present else "blocked_no_approved_human_data",
            "human examples require explicit approval and consent",
        ),
        "02_data_processing": (
            (scripts / "process_two_contexts.py").is_file(),
            "executed" if processed_present else "implemented_not_executed",
            "approval-gated separate context processing",
        ),
        "03_tokenizer": (
            (scripts / "train_tokenizer.py").is_file(),
            "executed" if tokenizer_present else "implemented_not_executed",
            "shared BPE tokenizer trained only from approved train splits",
        ),
        "04_pretraining": (
            (scripts / "pretrain.py").is_file(),
            "checkpoint_available" if trained_checkpoint else "blocked_no_trained_checkpoint",
            "CPU/RAM and dataset provenance gates apply",
        ),
        "05_midtraining": (
            False,
            "blocked_no_in_project_pretraining_checkpoint",
            "continuation training requires a locally trained, provenance-verified base checkpoint",
        ),
        "06_synthetic_data": (
            (scripts / "context_data_builder.py").is_file(),
            "executed" if synthetic_data_present else "implemented_not_executed",
            "project-generated synthetic seeds are not human-quality evidence",
        ),
        "07_alignment": (
            (scripts / "alignment_gate.py").is_file(),
            "blocked_insufficient_approved_records",
            "demonstrations and preference/reward data are not inferred",
        ),
        "08_sft": (
            False,
            "blocked_no_approved_demonstrations",
            "SFT training remains gated",
        ),
        "09_preference_optimization": (
            False,
            "blocked_insufficient_approved_preferences",
            "DPO requires reviewed preference pairs",
        ),
        "10_reinforcement_learning": (
            False,
            "blocked_insufficient_approved_reward_data",
            "RL is not statistically justified without reviewed data",
        ),
        "11_safety": (
            (scripts / "safety_benchmark.py").is_file(),
            "catalog_only_no_checkpoint_evaluation",
            "safety behavior requires an actual checkpoint evaluation",
        ),
        "12_benchmark": (
            (research_root / "benchmarks" / "general" / "suite.json").is_file()
            and (research_root / "benchmarks" / "indonesia" / "suite.json").is_file(),
            "results_available" if benchmark_results else "suite_defined_no_results",
            "synthetic seed cases are not measured model results",
        ),
        "13_deployment": (
            (project_root / "rust-api" / "src" / "main.rs").is_file(),
            "blocked_no_approved_checkpoint",
            "requires trained, provenance-verified, explicitly promoted checkpoint",
        ),
    }
    phases = {
        phase: {
            "directory_exists": (research_root / phase).is_dir(),
            "status": details[1],
            "evidence": details[2],
        }
        for phase, details in checks.items()
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase_order": list(PHASES),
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
