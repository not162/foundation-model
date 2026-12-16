#!/usr/bin/env python
"""Govern, clean, deduplicate, and split approved two-context documents."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any
import os
import unicodedata

from .context_policy import ALLOWED_CONTEXT_IDS, context_language_policy, load_research_config
from .dataset_license_gate import evaluate_dataset_metadata
from .privacy_filter import redact_sensitive_text
from .text_processing import clean_text


SPLITS = ("train", "validation", "test")
SPLIT_BOUNDARIES = (90, 95)


class ContextDataError(ValueError):
    """A document or dataset failed governance validation."""


def assign_split(document_id: str, seed: int) -> str:
    bucket = int.from_bytes(
        hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()[:8],
        "big",
    ) % 100
    if bucket < SPLIT_BOUNDARIES[0]:
        return "train"
    if bucket < SPLIT_BOUNDARIES[1]:
        return "validation"
    return "test"


def validate_document(
    record: Any,
    context_id: str,
    dataset: dict[str, Any],
    dataset_type: str,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ContextDataError("record must be a JSON object")
    fields = (
        "document_id",
        "context_id",
        "language",
        "source",
        "license",
        "approval_status",
        "consent_status",
        "domain",
        "quality_score",
        "collection_date",
        "processing_status",
        "text",
    )
    missing = [
        key
        for key in fields
        if record.get(key) is None or record.get(key) == ""
    ]
    if missing:
        raise ContextDataError(f"missing required document fields: {', '.join(missing)}")
    if record["context_id"] != context_id:
        raise ContextDataError("document context_id does not match its dataset directory")
    if record["context_id"] not in ALLOWED_CONTEXT_IDS:
        raise ContextDataError("document context_id is not allowed")
    config = load_research_config()
    allowed_domains = config["contexts"][context_id]["domains"]
    if record["domain"] not in allowed_domains:
        raise ContextDataError("document domain is not allowed for this context")
    language = str(record["language"]).strip().lower()
    if language not in context_language_policy(context_id):
        raise ContextDataError("document language is not permitted for this context")
    if str(record["approval_status"]).strip().lower() != "approved":
        raise ContextDataError("document approval_status must be approved")
    consent = str(record["consent_status"]).strip().lower()
    if consent != "granted" and not (
        dataset_type == "synthetic" and consent == "not_applicable"
    ):
        raise ContextDataError("document consent_status is not valid for training")
    if str(record["license"]).strip().lower() != str(dataset["license"]).strip().lower():
        raise ContextDataError("document license does not match approved dataset metadata")
    if str(record["source"]).strip() != str(dataset["source"]).strip():
        raise ContextDataError("document source does not match approved dataset metadata")
    if str(record["processing_status"]).strip().lower() != "pending":
        raise ContextDataError("document processing_status must be pending")
    try:
        collected = date.fromisoformat(str(record["collection_date"]))
    except ValueError as error:
        raise ContextDataError("collection_date must be YYYY-MM-DD") from error
    if collected.isoformat() != record["collection_date"]:
        raise ContextDataError("collection_date must be YYYY-MM-DD")
    score = record["quality_score"]
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ContextDataError("quality_score must be between 0 and 1")
    if not isinstance(record["text"], str):
        raise ContextDataError("text must be a string")
    normalized = unicodedata.normalize("NFC", record["text"])
    cleaned = clean_text(normalized)
    cleaned, redactions = redact_sensitive_text(cleaned)
    if not cleaned:
        raise ContextDataError("text is empty after cleaning and privacy filtering")
    result = dict(record)
    result["language"] = language
    result["text"] = cleaned
    result["quality_score"] = float(score)
    result["provenance"] = {
        "dataset_id": dataset["dataset_id"],
        "dataset_type": dataset_type,
        "source": dataset["source"],
        "license": dataset["license"],
        "license_url": dataset["license_url"],
        "text_sha256": hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
    }
    result["privacy_redactions"] = redactions
    return result


def _dataset_sources(input_root: Path, context_id: str) -> list[tuple[Path, Path]]:
    context_root = input_root / context_id
    if not context_root.is_dir():
        return []
    return [
        (directory / "manifest.json", directory)
        for directory in sorted(context_root.iterdir())
        if directory.is_dir() and (directory / "manifest.json").is_file()
    ]


def process_contexts(input_root: Path, output_root: Path, seed: int) -> dict[str, Any]:
    config = load_research_config()
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite processed data: {output_root}")
    if not input_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {input_root}")

    sources = {
        context: _dataset_sources(input_root, context)
        for context in sorted(ALLOWED_CONTEXT_IDS)
    }
    if not any(sources.values()):
        raise FileNotFoundError(
            "No context dataset manifests found under datasets/general or datasets/indonesia"
        )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    report_contexts: dict[str, dict[str, Any]] = {
        context: {
            "datasets_seen": 0,
            "datasets_approved": 0,
            "raw_documents": 0,
            "approved_documents": 0,
            "rejected_documents": 0,
            "duplicate_documents": 0,
            "privacy_redactions": 0,
            "splits": {split: 0 for split in SPLITS},
        }
        for context in sorted(ALLOWED_CONTEXT_IDS)
    }
    audit: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}-staging-", dir=output_root.parent
    ) as staging_name:
        staging = Path(staging_name)
        connection = sqlite3.connect(staging / "dedup.sqlite3")
        connection.execute("CREATE TABLE document_ids (id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE text_hashes (hash TEXT PRIMARY KEY)")
        writers: dict[tuple[str, str], Any] = {}
        try:
            for context_id, datasets in sources.items():
                for manifest_path, dataset_dir in datasets:
                    summary = report_contexts[context_id]
                    summary["datasets_seen"] += 1
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if not isinstance(manifest, dict):
                        raise ContextDataError("dataset manifest must be a JSON object")
                    metadata = dict(manifest)
                    synthetic = metadata.get("dataset_type") == "synthetic"
                    evaluation = evaluate_dataset_metadata(
                        metadata, allow_synthetic=synthetic
                    )
                    audit_entry = {
                        "dataset_id": metadata.get("dataset_id"),
                        "context_id": context_id,
                        "decision": evaluation["decision"],
                        "reasons": evaluation["reasons"],
                        "document_count": 0,
                    }
                    audit.append(audit_entry)
                    if metadata.get("context_id") != context_id:
                        audit_entry["decision"] = "DENIED"
                        audit_entry["reasons"] = ["context_id"]
                        continue
                    usage = metadata.get("permitted_usage", [])
                    if isinstance(usage, str):
                        usage = [item.strip() for item in usage.split(",")]
                    if not evaluation["approved"] or "model_training" not in usage:
                        continue
                    filename = metadata.get("filename")
                    if (
                        not isinstance(filename, str)
                        or not filename
                        or Path(filename).name != filename
                    ):
                        audit_entry["decision"] = "DENIED"
                        audit_entry["reasons"] = ["invalid_filename"]
                        continue
                    documents_path = dataset_dir / filename
                    if not documents_path.is_file():
                        audit_entry["decision"] = "DENIED"
                        audit_entry["reasons"] = ["dataset_file_missing"]
                        continue
                    digest_builder = hashlib.sha256()
                    with documents_path.open("rb") as dataset_bytes:
                        for chunk in iter(
                            lambda: dataset_bytes.read(1024 * 1024), b""
                        ):
                            digest_builder.update(chunk)
                    audit_entry["sha256"] = digest_builder.hexdigest()
                    summary["datasets_approved"] += 1
                    audit_entry["decision"] = "APPROVED"
                    with documents_path.open("r", encoding="utf-8") as source:
                        for line_number, line in enumerate(source, start=1):
                            if not line.strip():
                                continue
                            summary["raw_documents"] += 1
                            audit_entry["document_count"] += 1
                            try:
                                record = json.loads(line)
                                document = validate_document(
                                    record, context_id, metadata,
                                    str(metadata.get("dataset_type", "human")),
                                )
                                document_id = str(document["document_id"]).strip()
                                text_hash = document["provenance"]["text_sha256"]
                                try:
                                    connection.execute(
                                        "INSERT INTO document_ids VALUES (?)",
                                        (document_id,),
                                    )
                                except sqlite3.IntegrityError as error:
                                    raise ContextDataError(
                                        "duplicate_document_id"
                                    ) from error
                                try:
                                    connection.execute(
                                        "INSERT INTO text_hashes VALUES (?)",
                                        (text_hash,),
                                    )
                                except sqlite3.IntegrityError:
                                    summary["duplicate_documents"] += 1
                                    continue
                            except (json.JSONDecodeError, ContextDataError) as error:
                                summary["rejected_documents"] += 1
                                audit_entry.setdefault("rejection_counts", {})
                                reason = str(error).split(":", 1)[0][:120]
                                audit_entry["rejection_counts"][reason] = (
                                    audit_entry["rejection_counts"].get(reason, 0) + 1
                                )
                                continue
                            summary["approved_documents"] += 1
                            summary["privacy_redactions"] += len(
                                document["privacy_redactions"]
                            )
                            split = assign_split(document_id, seed)
                            document["processing_status"] = "processed"
                            document["split"] = split
                            key = (context_id, split)
                            writer = writers.get(key)
                            if writer is None:
                                destination = (
                                    staging / context_id / f"{split}.jsonl"
                                )
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                writer = destination.open(
                                    "w", encoding="utf-8", newline="\n"
                                )
                                writers[key] = writer
                            writer.write(
                                json.dumps(document, ensure_ascii=False, sort_keys=True)
                                + "\n"
                            )
                            summary["splits"][split] += 1
            for writer in writers.values():
                writer.close()
            connection.commit()
        finally:
            for writer in writers.values():
                if not writer.closed:
                    writer.close()
            connection.close()

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "allowed_context_ids": sorted(ALLOWED_CONTEXT_IDS),
            "language_policy": {
                context: sorted(context_language_policy(context))
                for context in sorted(ALLOWED_CONTEXT_IDS)
            },
            "split_percentages": {"train": 90, "validation": 5, "test": 5},
            "contexts": report_contexts,
            "dataset_audit": audit,
            "private_document_contents_in_report": False,
            "deduplication_scope": "global_across_both_contexts",
        }
        (staging / "dataset_audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (staging / "dedup.sqlite3").unlink()
        os.replace(staging, output_root)
    return report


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
        report = process_contexts(args.input_dir, args.output_dir, args.seed)
    except (ContextDataError, FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"Two-context processing failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
