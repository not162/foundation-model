#!/usr/bin/env python
"""Compatibility CLI for the canonical two-context processing pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .process_two_contexts import (
    ContextDataError as DocumentValidationError,
    assign_split,
    process_contexts,
    validate_document,
)
from .text_processing import clean_text


def validate_record(
    record: Any, expected_context: str, location: str
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DocumentValidationError("record must be a JSON object")
    if record.get("context_id") != expected_context:
        raise DocumentValidationError(
            f"context_id does not match directory {expected_context}"
        )
    if record.get("approval_status") != "approved":
        raise DocumentValidationError("approval_status must be approved")
    if not isinstance(record.get("text"), str) or not clean_text(record["text"]):
        raise DocumentValidationError("text is empty after cleaning")
    cleaned = dict(record)
    cleaned["text"] = clean_text(record["text"])
    cleaned["location"] = location
    return cleaned


def process_corpus(input_root: Path, output_root: Path, seed: int) -> dict[str, Any]:
    return process_contexts(input_root, output_root, seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/two-context-v1"),
    )
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        report = process_corpus(args.input_dir, args.output_dir, args.seed)
    except (DocumentValidationError, FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"Two-context corpus processing failed: {error}", file=sys.stderr)
        return 1
    print(
        f"Processed approved documents: "
        f"{sum(item['approved_documents'] for item in report['contexts'].values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
