#!/usr/bin/env python
"""Stage a local Indonesian CSV without inventing provenance or license metadata."""

from __future__ import annotations

import argparse
import csv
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
        staged_file = staging / "indonesia_pending_review.jsonl"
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

            with staged_file.open("w", encoding="utf-8", newline="\n") as destination:
                for row_number, row in enumerate(reader, start=2):
                    total_rows += 1
                    text = compose_document(row)
                    if not text:
                        empty_documents += 1
                        continue
                    stable_input = json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    digest = hashlib.sha256(
                        f"{input_path.name}:{row_number}:{stable_input}".encode("utf-8")
                    ).hexdigest()
                    record = {
                        "document_id": f"local-csv-{digest}",
                        "dataset_id": "data-csv-indonesia-pending",
                        "filename": input_path.name,
                        "language": "indonesia",
                        "source": f"local CSV file: {input_path.name}",
                        "license": "not recorded",
                        "license_url": None,
                        "consent_status": "missing",
                        "approval_status": "denied",
                        "approved_by": None,
                        "approval_timestamp": None,
                        "permitted_usage": [],
                        "license_review_status": "pending",
                        "license_evidence": "not provided",
                        "domain": "dictionary and Indonesian linguistics",
                        "collection_date": None,
                        "quality_score": None,
                        "processing_status": "pending",
                        "text": text,
                        "provenance_note": (
                            "Source owner, license terms, collection date, and "
                            "quality scoring were not present in data.csv."
                        ),
                        "source_row": row_number,
                    }
                    destination.write(
                        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    staged_documents += 1

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_file": str(input_path),
            "input_size_bytes": input_path.stat().st_size,
            "admission_status": "pending_license_and_provenance_review",
            "training_admitted": False,
            "total_csv_rows": total_rows,
            "staged_documents": staged_documents,
            "empty_documents": empty_documents,
            "missing_required_metadata": [
                "source owner",
                "exact license",
                "license review evidence",
                "collection date",
                "document quality score",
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
