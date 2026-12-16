#!/usr/bin/env python
"""Generate a separate synthetic dataset for one of the two allowed contexts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .context_data_builder import build_context01, build_context02
from .context_policy import ALLOWED_CONTEXT_IDS, validate_context_id


TEMPLATE_VERSION = "two-context-v1"


def math_sample(index: int) -> dict:
    a = 1 + (index * 7) % 50
    b = 1 + (index * 11) % 25
    return {
        "instruction": "Hitung hasil penjumlahan.",
        "response": f"{a} + {b} = {a + b}.",
        "answer": a + b,
        "validity": "arithmetic_checkable",
    }


def generate_synthetic(
    output_dir: Path,
    count: int,
    seed: int,
    context_id: str = "general",
) -> dict:
    if count <= 0:
        raise ValueError("count must be positive")
    context_id = validate_context_id(context_id)
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )
    rows = (
        build_context01(count, seed)
        if context_id == "general"
        else build_context02(count, seed)
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "dataset_id": f"{context_id}-synthetic-{seed}",
        "filename": "documents.jsonl",
        "source": "project-generated",
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "consent_status": "not_applicable",
        "approval_status": "approved",
        "approved_by": "project-owner",
        "approval_timestamp": created_at,
        "permitted_usage": ["model_training"],
        "context_id": context_id,
        "dataset_type": "synthetic",
        "template_version": TEMPLATE_VERSION,
        "seed": seed,
        "document_count": count,
    }
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        with (staging / "documents.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as destination:
            for row in rows:
                destination.write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                )
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report = {
            "dataset_id": manifest["dataset_id"],
            "context_id": context_id,
            "dataset_type": "synthetic",
            "count": count,
            "seed": seed,
            "pretrained_model_used": False,
            "human_generated": False,
            "training_eligible": True,
            "validity_notice": (
                "Synthetic templates are not evidence of human linguistic quality."
            ),
        }
        (staging / "synthetic_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--context-id", choices=sorted(ALLOWED_CONTEXT_IDS), required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        report = generate_synthetic(
            args.output_dir, args.count, args.seed, args.context_id
        )
    except (FileExistsError, ValueError) as error:
        print(f"Synthetic generation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
