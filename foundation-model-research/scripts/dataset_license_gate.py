"""Mandatory CSV licensing and consent gate. Default decision is DENIED."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


REQUIRED_METADATA = (
    "dataset_id",
    "filename",
    "source",
    "license",
    "license_url",
    "consent_status",
    "approval_status",
    "approved_by",
    "approval_timestamp",
    "permitted_usage",
)


def evaluate_dataset_metadata(metadata: dict) -> dict:
    missing = [
        field
        for field in REQUIRED_METADATA
        if metadata.get(field) in (None, "", [])
    ]
    license_value = str(metadata.get("license") or "").strip().lower()
    consent = str(metadata.get("consent_status") or "").strip().lower()
    approval = str(metadata.get("approval_status") or "").strip().lower()
    permitted = metadata.get("permitted_usage")
    permitted_usage = (
        [str(value).strip().lower() for value in permitted]
        if isinstance(permitted, list)
        else [
            str(value).strip().lower()
            for value in str(permitted or "").split(",")
            if value.strip()
        ]
    )

    reasons = list(missing)
    if license_value in {"", "unknown", "missing", "none", "not recorded"}:
        reasons.append("license")
    if consent != "granted":
        reasons.append("consent_status")
    if approval != "approved":
        reasons.append("approval_status")
    if "model_training" not in permitted_usage:
        reasons.append("permitted_usage")

    approved = not reasons
    return {
        "decision": "APPROVED" if approved else "DENIED",
        "approved": approved,
        "reasons": sorted(set(reasons)),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def audit_csv_dataset(dataset_path: Path, metadata_path: Path) -> dict:
    dataset_path = dataset_path.resolve()
    metadata_path = metadata_path.resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"License metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    evaluation = evaluate_dataset_metadata(metadata)
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    report = {
        "dataset_id": metadata.get("dataset_id"),
        "filename": metadata.get("filename", dataset_path.name),
        "source": metadata.get("source"),
        "license": metadata.get("license"),
        "license_url": metadata.get("license_url"),
        "consent_status": metadata.get("consent_status"),
        "approval_status": metadata.get("approval_status"),
        "approved_by": metadata.get("approved_by"),
        "approval_timestamp": metadata.get("approval_timestamp"),
        "permitted_usage": metadata.get("permitted_usage"),
        "sha256": digest,
        "size_bytes": dataset_path.stat().st_size,
        "decision": evaluation["decision"],
        "approved": evaluation["approved"],
        "reasons": evaluation["reasons"],
        "evaluated_at": evaluation["evaluated_at"],
    }
    return report
