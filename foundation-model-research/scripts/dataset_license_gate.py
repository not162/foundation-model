"""Mandatory CSV licensing and consent gate. Default decision is DENIED."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
    "context_id",
)
KNOWN_LICENSES = {
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "mit",
}
LICENSE_ALIASES = {
    "cc by 4.0": "cc-by-4.0",
    "cc-by 4.0": "cc-by-4.0",
    "cc by-sa 4.0": "cc-by-sa-4.0",
}


def evaluate_dataset_metadata(
    metadata: dict[str, Any], *, allow_synthetic: bool = False
) -> dict:
    if not isinstance(metadata, dict):
        metadata = {}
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
    normalized_license = LICENSE_ALIASES.get(license_value, license_value)
    if normalized_license not in KNOWN_LICENSES:
        reasons.append("license")
    synthetic_exception = (
        allow_synthetic
        and metadata.get("dataset_type") == "synthetic"
        and consent == "not_applicable"
        and metadata.get("source") == "project-generated"
    )
    if consent != "granted" and not synthetic_exception:
        reasons.append("consent_status")
    if approval != "approved":
        reasons.append("approval_status")
    if "model_training" not in permitted_usage:
        reasons.append("permitted_usage")
    if metadata.get("context_id") not in {"general", "indonesia"}:
        reasons.append("context_id")
    timestamp = str(metadata.get("approval_timestamp") or "")
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        reasons.append("approval_timestamp")
    license_url = str(metadata.get("license_url") or "").strip().lower()
    if not license_url.startswith("https://"):
        reasons.append("license_url")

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
    if metadata.get("filename") != dataset_path.name:
        evaluation["approved"] = False
        evaluation["decision"] = "DENIED"
        evaluation["reasons"] = sorted(set(evaluation["reasons"] + ["filename"]))
    digest_builder = hashlib.sha256()
    with dataset_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()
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
