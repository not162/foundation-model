#!/usr/bin/env python
"""Validate, clean, deduplicate, and document-split approved JSONL text."""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import unicodedata
from datetime import date, datetime, timezone
from typing import Any, TextIO

from .profile_environment import LANGUAGES


SPLITS = ("train", "validation", "test")
SPLIT_BOUNDARIES = (90, 95)


class DocumentValidationError(ValueError):
    """A raw document is missing required or valid metadata."""


class _TextExtractor(HTMLParser):
    _BLOCK_TAGS = {
        "article",
        "blockquote",
        "br",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "ol",
        "p",
        "section",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._suppressed_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._suppressed_tags.append(tag)
        elif tag in self._BLOCK_TAGS and not self._suppressed_tags:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._suppressed_tags:
            reverse_index = self._suppressed_tags[::-1].index(tag)
            del self._suppressed_tags[len(self._suppressed_tags) - reverse_index - 1 :]
        elif tag in self._BLOCK_TAGS and not self._suppressed_tags:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._suppressed_tags:
            self.parts.append(data)


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    extractor = _TextExtractor()
    extractor.feed(normalized)
    extractor.close()
    without_controls = "".join(
        character
        for character in "".join(extractor.parts)
        if character in "\n\r\t"
        or unicodedata.category(character) not in {"Cc", "Cs"}
    )
    lines = [" ".join(line.split()) for line in without_controls.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def assign_split(document_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < SPLIT_BOUNDARIES[0]:
        return "train"
    if bucket < SPLIT_BOUNDARIES[1]:
        return "validation"
    return "test"


def _required_string(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DocumentValidationError(f"{key} must be a non-empty string")
    return value.strip()


def validate_record(
    record: Any, expected_language: str, location: str
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DocumentValidationError("record must be a JSON object")

    required = (
        "document_id",
        "language",
        "source",
        "license",
        "license_review_status",
        "license_evidence",
        "domain",
        "collection_date",
        "processing_status",
    )
    result = {key: _required_string(record, key) for key in required}
    language = result["language"].lower()
    if language not in LANGUAGES:
        raise DocumentValidationError(f"unsupported language: {language}")
    if language != expected_language:
        raise DocumentValidationError(
            f"language {language} does not match directory {expected_language}"
        )
    if result["license_review_status"].lower() != "approved":
        raise DocumentValidationError(
            "license_review_status must be human-reviewed and set to approved"
        )
    if result["processing_status"].lower() != "pending":
        raise DocumentValidationError("processing_status must be pending")

    try:
        parsed_date = date.fromisoformat(result["collection_date"])
    except ValueError as error:
        raise DocumentValidationError("collection_date must be an ISO date") from error
    if parsed_date.isoformat() != result["collection_date"]:
        raise DocumentValidationError("collection_date must use YYYY-MM-DD format")

    quality_score = record.get("quality_score")
    if (
        isinstance(quality_score, bool)
        or not isinstance(quality_score, (int, float))
        or not math.isfinite(quality_score)
        or not 0 <= quality_score <= 1
    ):
        raise DocumentValidationError(
            "quality_score must be a documented number between 0 and 1"
        )
    text = record.get("text")
    if not isinstance(text, str):
        raise DocumentValidationError("text must be a string")
    cleaned = clean_text(text)
    if not cleaned:
        raise DocumentValidationError("text is empty after cleaning")

    result["language"] = language
    result["quality_score"] = float(quality_score)
    result["text"] = cleaned
    result["location"] = location
    return result


def _new_language_report() -> dict[str, Any]:
    return {
        "raw_documents": 0,
        "valid_unique_documents": 0,
        "exact_duplicates": 0,
        "rejected_documents": 0,
        "characters": 0,
        "words": 0,
        "quality_score_histogram": [0] * 10,
        "splits": {split: 0 for split in SPLITS},
    }


def process_corpus(input_root: Path, output_root: Path, seed: int) -> dict[str, Any]:
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_root}"
        )

    raw_files = [
        path
        for language in LANGUAGES
        for path in sorted((input_root / language).rglob("*.jsonl"))
    ]
    if not raw_files:
        raise FileNotFoundError(
            f"No JSONL documents found in language directories under {input_root}"
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    language_reports = {language: _new_language_report() for language in LANGUAGES}
    duplicate_count = 0
    raw_count = 0
    total_characters = 0
    total_words = 0

    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}-staging-", dir=output_root.parent
    ) as staging_name:
        staging = Path(staging_name)
        scratch_db = sqlite3.connect(staging / "dedup.sqlite3")
        scratch_db.execute(
            "CREATE TABLE documents (document_id TEXT PRIMARY KEY, text_hash TEXT NOT NULL)"
        )
        scratch_db.execute(
            "CREATE TABLE unique_text (text_hash TEXT PRIMARY KEY, document_id TEXT NOT NULL)"
        )
        writers: dict[tuple[str, str], TextIO] = {}
        reject_writer: TextIO | None = None
        try:
            for path in raw_files:
                language = path.relative_to(input_root).parts[0]
                report = language_reports[language]
                with path.open("r", encoding="utf-8", newline="") as source_file:
                    for line_number, line in enumerate(source_file, start=1):
                        if not line.strip():
                            continue
                        raw_count += 1
                        report["raw_documents"] += 1
                        location = f"{path}:{line_number}"
                        try:
                            raw_record = json.loads(line)
                            document = validate_record(
                                raw_record, language, location
                            )
                        except (json.JSONDecodeError, DocumentValidationError) as error:
                            report["rejected_documents"] += 1
                            if reject_writer is None:
                                reject_writer = (
                                    staging / "rejections.jsonl"
                                ).open("w", encoding="utf-8", newline="\n")
                            reject_writer.write(
                                json.dumps(
                                    {"location": location, "reason": str(error)},
                                    ensure_ascii=False,
                                    sort_keys=True,
                                )
                                + "\n"
                            )
                            continue

                        document_id = document["document_id"]
                        text_hash = hashlib.sha256(
                            document["text"].encode("utf-8")
                        ).hexdigest()
                        try:
                            scratch_db.execute(
                                "INSERT INTO documents VALUES (?, ?)",
                                (document_id, text_hash),
                            )
                        except sqlite3.IntegrityError as error:
                            raise DocumentValidationError(
                                f"{location}: duplicate document_id {document_id!r}"
                            ) from error
                        duplicate = scratch_db.execute(
                            "SELECT document_id FROM unique_text WHERE text_hash = ?",
                            (text_hash,),
                        ).fetchone()
                        if duplicate is not None:
                            report["exact_duplicates"] += 1
                            duplicate_count += 1
                            continue
                        scratch_db.execute(
                            "INSERT INTO unique_text VALUES (?, ?)",
                            (text_hash, document_id),
                        )

                        split = assign_split(document_id, seed)
                        document["processing_status"] = "processed"
                        document["split"] = split
                        document["text_sha256"] = text_hash
                        document.pop("location")
                        key = (language, split)
                        writer = writers.get(key)
                        if writer is None:
                            destination = staging / "data" / language / f"{split}.jsonl"
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            writer = destination.open("w", encoding="utf-8", newline="\n")
                            writers[key] = writer
                        writer.write(
                            json.dumps(document, ensure_ascii=False, sort_keys=True)
                            + "\n"
                        )

                        words = len(document["text"].split())
                        total_characters += len(document["text"])
                        total_words += words
                        report["valid_unique_documents"] += 1
                        report["characters"] += len(document["text"])
                        report["words"] += words
                        histogram_bucket = min(
                            int(document["quality_score"] * 10), 9
                        )
                        report["quality_score_histogram"][histogram_bucket] += 1
                        report["splits"][split] += 1
            for writer in writers.values():
                writer.close()
            if reject_writer is not None:
                reject_writer.close()
            scratch_db.commit()
        finally:
            for writer in writers.values():
                if not writer.closed:
                    writer.close()
            if reject_writer is not None and not reject_writer.closed:
                reject_writer.close()
            scratch_db.close()

        unique_count = sum(
            item["valid_unique_documents"] for item in language_reports.values()
        )
        rejected_count = sum(
            item["rejected_documents"] for item in language_reports.values()
        )
        report_data = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_seed": seed,
            "split_percentages": {"train": 90, "validation": 5, "test": 5},
            "totals": {
                "raw_documents": raw_count,
                "valid_unique_documents": unique_count,
                "exact_duplicates": duplicate_count,
                "duplicate_ratio": (
                    duplicate_count / raw_count if raw_count else 0.0
                ),
                "rejected_documents": rejected_count,
                "invalid_document_ratio": (
                    rejected_count / raw_count if raw_count else 0.0
                ),
                "characters": total_characters,
                "words": total_words,
                "tokens": None,
            },
            "languages": language_reports,
            "near_duplicate_detection": "not_implemented",
            "independent_language_identification": "not_implemented",
            "rejections_file": (
                "rejections.jsonl" if rejected_count else None
            ),
        }
        (staging / "data_quality_report.json").write_text(
            json.dumps(report_data, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_root)
    return report_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    try:
        report = process_corpus(args.input_dir, args.output_dir, args.seed)
    except (DocumentValidationError, FileExistsError, FileNotFoundError) as error:
        print(f"Corpus processing failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report["totals"], indent=2, sort_keys=True))
    if report["totals"]["valid_unique_documents"] == 0:
        print("No valid unique documents were admitted.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
