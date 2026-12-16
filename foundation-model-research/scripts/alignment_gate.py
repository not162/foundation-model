"""Validate SFT, preference, and RL data before alignment starts."""

from __future__ import annotations

import json
from pathlib import Path
from .context_policy import ALLOWED_CONTEXT_IDS


def validate_sft_record(record: dict) -> list[str]:
    reasons: list[str] = []
    if record.get("context_id") not in ALLOWED_CONTEXT_IDS:
        reasons.append("context_id")
    if record.get("language") != "id":
        reasons.append("language")
    if not isinstance(record.get("instruction"), str) or not record["instruction"].strip():
        reasons.append("instruction")
    if not isinstance(record.get("response"), str) or not record["response"].strip():
        reasons.append("response")
    if record.get("approval_status") != "approved":
        reasons.append("approval_status")
    if record.get("consent_status") not in {"granted", "not_applicable"}:
        reasons.append("consent_status")
    if "model_training" not in record.get("permitted_usage", []):
        reasons.append("permitted_usage")
    return reasons


def dpo_gate(preference_file: Path, minimum_pairs: int = 100) -> dict:
    if not preference_file.is_file():
        return {
            "status": "insufficient_data",
            "approved_pairs": 0,
            "minimum_pairs": minimum_pairs,
        }
    approved = 0
    rejected = 0
    with preference_file.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("approval_status") != "approved":
                rejected += 1
                continue
            if record.get("context_id") not in ALLOWED_CONTEXT_IDS:
                rejected += 1
                continue
            if record.get("consent_status") != "granted":
                rejected += 1
                continue
            if "model_training" not in record.get("permitted_usage", []):
                rejected += 1
                continue
            if not record.get("chosen") or not record.get("rejected"):
                rejected += 1
                continue
            approved += 1
    return {
        "status": "ready" if approved >= minimum_pairs else "insufficient_data",
        "approved_pairs": approved,
        "rejected_rows": rejected,
        "minimum_pairs": minimum_pairs,
    }


def rl_gate(reward_file: Path, minimum_tasks: int = 50) -> dict:
    if not reward_file.is_file():
        return {
            "status": "insufficient_data",
            "approved_tasks": 0,
            "minimum_tasks": minimum_tasks,
        }
    approved = 0
    with reward_file.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record.get("approval_status") == "approved"
                and record.get("consent_status") == "granted"
                and record.get("context_id") in ALLOWED_CONTEXT_IDS
                and "model_training" in record.get("permitted_usage", [])
                and record.get("reward") is not None
            ):
                approved += 1
    return {
        "status": "ready" if approved >= minimum_tasks else "insufficient_data",
        "approved_tasks": approved,
        "minimum_tasks": minimum_tasks,
    }
