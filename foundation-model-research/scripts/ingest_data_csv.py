#!/usr/bin/env python
"""Admit CSV rows only after the explicit licensing and consent gate passes."""

from __future__ import annotations

import argparse
from datetime import date
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from .context_policy import validate_context_id, load_research_config
from .dataset_license_gate import audit_csv_dataset, evaluate_dataset_metadata
from .privacy_filter import redact_sensitive_text
from .stage_indonesian_csv import compose_document


def ingest_provenance_template(template_path: Path) -> dict:
    template_path = template_path.resolve()
    if not template_path.is_file():
        raise FileNotFoundError("Provenance metadata file not found")
    template = json.loads(template_path.read_text(encoding="utf-8"))
    evaluation = evaluate_dataset_metadata(template)
    if not evaluation["approved"]:
        raise PermissionError(
            "CSV admission denied by licensing policy: "
            + ", ".join(evaluation["reasons"])
        )
    return {**template, "training_admitted": True, "gate": evaluation}


def ingest_approved_csv(
    csv_path: Path,
    metadata_path: Path,
    dataset_root: Path,
) -> dict:
    csv_path = csv_path.resolve()
    metadata_path = metadata_path.resolve()
    dataset_root = dataset_root.resolve()
    audit = audit_csv_dataset(csv_path, metadata_path)
    if not audit["approved"]:
        raise PermissionError(
            "CSV admission denied by licensing policy: "
            + ", ".join(audit["reasons"])
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context_id = validate_context_id(metadata["context_id"])
    if metadata["filename"] != csv_path.name:
        raise PermissionError("CSV filename does not match approved metadata")
    date_value = metadata.get("collection_date")
    try:
        parsed_date = date.fromisoformat(str(date_value))
    except ValueError as error:
        raise PermissionError("reviewed collection_date is required") from error
    if parsed_date.isoformat() != date_value:
        raise PermissionError("collection_date must use YYYY-MM-DD")
    quality_score = metadata.get("quality_score")
    if (
        isinstance(quality_score, bool)
        or not isinstance(quality_score, (int, float))
        or not 0 <= quality_score <= 1
    ):
        raise PermissionError("a human-reviewed quality_score is required")
    domain = metadata.get("domain")
    allowed_domains = load_research_config()["contexts"][context_id]["domains"]
    if not isinstance(domain, str) or domain not in allowed_domains:
        raise PermissionError("reviewed domain is not allowed for this context")

    dataset_id = str(metadata["dataset_id"])
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", dataset_id):
        raise PermissionError("dataset_id is not a safe identifier")
    output_dir = dataset_root / context_id / dataset_id
    if output_dir.exists():
        raise FileExistsError("Dataset output already exists; refusing to overwrite")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    document_count = 0
    redaction_count = 0
    with tempfile.TemporaryDirectory(
        prefix=f".{dataset_id}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        documents_path = staging / "documents.jsonl"
        with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None or "key" not in reader.fieldnames:
                raise ValueError("CSV must have a header containing the key column")
            with documents_path.open("w", encoding="utf-8", newline="\n") as destination:
                for row_number, row in enumerate(reader, start=2):
                    text = compose_document(row)
                    if not text:
                        continue
                    text, redactions = redact_sensitive_text(text)
                    redaction_count += len(redactions)
                    row_id = hashlib.sha256(
                        f"{dataset_id}:{row_number}".encode("utf-8")
                    ).hexdigest()
                    record = {
                        "document_id": f"{dataset_id}-{row_id}",
                        "context_id": context_id,
                        "language": "id",
                        "source": metadata["source"],
                        "license": metadata["license"],
                        "approval_status": "approved",
                        "consent_status": "granted",
                        "domain": domain,
                        "quality_score": float(quality_score),
                        "collection_date": parsed_date.isoformat(),
                        "processing_status": "pending",
                        "text": text,
                        "provenance": {
                            "dataset_id": dataset_id,
                            "source_filename": csv_path.name,
                            "source_sha256": audit["sha256"],
                            "license_url": metadata["license_url"],
                            "source_row": row_number,
                            "redaction_labels": redactions,
                        },
                    }
                    destination.write(
                        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    document_count += 1
        manifest = {
            **metadata,
            "filename": "documents.jsonl",
            "source_filename": csv_path.name,
            "source_sha256": audit["sha256"],
            "dataset_type": "human",
            "document_count": document_count,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report = {
            "dataset_id": dataset_id,
            "context_id": context_id,
            "decision": "APPROVED",
            "source_filename": csv_path.name,
            "source_sha256": audit["sha256"],
            "documents_admitted": document_count,
            "records_redacted": redaction_count,
            "raw_csv_copied": False,
        }
        (staging / "ingestion_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/pending_review/indonesia/csv-v1/provenance_template.json"),
    )
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    if bool(args.csv) != bool(args.metadata):
        parser.error("--csv and --metadata must be provided together")
    try:
        if args.csv:
            report = ingest_approved_csv(args.csv, args.metadata, args.dataset_root)
        else:
            report = ingest_provenance_template(args.template)
    except (
        FileExistsError,
        FileNotFoundError,
        PermissionError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"CSV admission denied: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
