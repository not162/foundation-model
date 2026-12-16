#!/usr/bin/env python
"""CSV ingestion gate: refuse real use until source provenance is approved."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ingest_provenance_template(template_path: Path) -> dict:
    template_path = template_path.resolve()
    if not template_path.is_file():
        raise FileNotFoundError(f"Provenance template not found: {template_path}")
    template = json.loads(template_path.read_text(encoding="utf-8"))
    required = (
        "source_owner",
        "exact_source_attribution",
        "exact_license",
        "license_evidence",
        "collection_date",
        "quality_score",
        "reviewer",
        "review_date",
    )
    missing = [
        field
        for field in required
        if template.get(field) in (None, "", [])
    ]
    if (
        template.get("license_review_status") != "approved"
        or template.get("training_admitted") is not True
    ):
        missing.append("human license review and training_admitted=true")
    if missing:
        raise PermissionError(
            "CSV ingestion blocked until provenance is approved. Missing: "
            + ", ".join(missing)
        )
    return template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("data/pending_review/indonesia/csv-v1/provenance_template.json"),
    )
    args = parser.parse_args()
    try:
        approved = ingest_provenance_template(args.template)
    except (FileNotFoundError, json.JSONDecodeError, PermissionError) as error:
        print(f"CSV ingestion blocked: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"approved": True, "template": approved}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
