#!/usr/bin/env python
"""Stage a local Indonesian CSV without inventing provenance or license metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


TEXT_FIELDS = (
    "nama",
    "kelas",
    "submakna",
    "info",
    "contoh",
    "etimologi",
    "kata_turunan",
    "gabungan_kata",
    "peribahasa",
    "idiom",
)


def compose_document(row: dict[str, str | None]) -> str:
    parts: list[str] = []
    key = (row.get("key") or "").strip()
    if key:
        parts.append(f"Lema: {key}")
    for field in TEXT_FIELDS:
        value = (row.get(field) or "").strip()
        if value:
            parts.append(f"{field}: {value}")
    return "\n".join(parts).strip()


def stage_csv(input_path: Path, output_dir: Path) -> dict:
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"CSV source not found: {input_path}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        report_path = staging / "staging_report.json"

        total_rows = 0
        staged_documents = 0
        empty_documents = 0
        with input_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None:
                raise ValueError("CSV has no header row")
            if "key" not in reader.fieldnames:
                raise ValueError("CSV missing required document field: key")

            for row in reader:
                total_rows += 1
                if compose_document(row):
                    staged_documents += 1
                else:
                    empty_documents += 1

        digest_builder = hashlib.sha256()
        with input_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest_builder.update(chunk)
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "filename": input_path.name,
            "sha256": digest_builder.hexdigest(),
            "input_size_bytes": input_path.stat().st_size,
            "admission_status": "pending_license_and_provenance_review",
            "training_admitted": False,
            "total_csv_rows": total_rows,
            "rows_with_text": staged_documents,
            "empty_documents": empty_documents,
            "raw_rows_copied": False,
            "missing_required_metadata": [
                "dataset_id",
                "source",
                "license",
                "license_url",
                "consent_status",
                "approval_status",
                "approved_by",
                "approval_timestamp",
                "permitted_usage",
                "context_id",
            ],
        }
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data.csv"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/pending_review/indonesia/csv-v1"),
    )
    args = parser.parse_args()
    try:
        report = stage_csv(args.input, args.output_dir)
    except (FileExistsError, FileNotFoundError, UnicodeDecodeError, ValueError) as error:
        print(f"CSV staging failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
