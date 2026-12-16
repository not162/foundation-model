#!/usr/bin/env python
"""Train one shared byte-level BPE tokenizer from both approved contexts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from .context_policy import ALLOWED_CONTEXT_IDS


SPECIAL_TOKENS = (
    "<unk>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<|context_general|>",
    "<|context_indonesia|>",
)
SPLITS = ("train", "validation", "test")


def _read_context_records(input_dir: Path, context_id: str, split: str) -> Iterator[dict]:
    path = input_dir / context_id / f"{split}.jsonl"
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number} is not valid JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path.name}:{line_number} must be a JSON object")
            if record.get("context_id") != context_id:
                raise ValueError(f"{path.name}:{line_number} has mismatched context_id")
            if record.get("approval_status") != "approved":
                raise PermissionError(f"{path.name}:{line_number} is not approved")
            if record.get("consent_status") not in {"granted", "not_applicable"}:
                raise PermissionError(f"{path.name}:{line_number} lacks valid consent")
            if record.get("language") != "id":
                raise PermissionError(f"{path.name}:{line_number} violates language policy")
            if record.get("processing_status") != "processed":
                raise ValueError(f"{path.name}:{line_number} is not processed")
            if not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"{path.name}:{line_number} has no usable text")
            yield record


def discover_split_files(input_dir: Path, split: str) -> dict[str, list[Path]]:
    if split not in SPLITS:
        raise ValueError(f"unsupported data split: {split}")
    unknown = {
        entry.name
        for entry in input_dir.iterdir()
        if entry.is_dir() and entry.name not in ALLOWED_CONTEXT_IDS
    } if input_dir.is_dir() else set()
    if unknown:
        raise ValueError(f"unexpected context directories: {sorted(unknown)}")
    return {
        context_id: [input_dir / context_id / f"{split}.jsonl"]
        for context_id in sorted(ALLOWED_CONTEXT_IDS)
        if (input_dir / context_id / f"{split}.jsonl").is_file()
    }


def _training_texts(input_dir: Path) -> Iterable[str]:
    for context_id in sorted(ALLOWED_CONTEXT_IDS):
        for record in _read_context_records(input_dir, context_id, "train"):
            yield f"<|context_{context_id}|>\n{record['text']}"


def train_tokenizer(
    input_dir: Path,
    output_dir: Path,
    vocab_size: int,
    seed: int,
) -> dict:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Processed data directory does not exist: {input_dir}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )
    if vocab_size < 262:
        raise ValueError("vocab_size must be at least 262 for byte-level BPE and context tokens")
    train_files = [
        path
        for paths in discover_split_files(input_dir, "train").values()
        for path in paths
    ]
    if not train_files:
        raise FileNotFoundError("No approved context train.jsonl files were found")

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(_training_texts(input_dir), trainer=trainer)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        tokenizer.save(str(staging / "tokenizer.json"), pretty=True)
        trained = Tokenizer.from_file(str(staging / "tokenizer.json"))
        vocabulary = trained.get_vocab()
        vocab = {
            token: token_id
            for token, token_id in sorted(vocabulary.items(), key=lambda item: item[1])
        }
        (staging / "vocab.json").write_text(
            json.dumps(vocab, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        serialized = json.loads(
            (staging / "tokenizer.json").read_text(encoding="utf-8")
        )
        merges: list[tuple[str, str]] = []
        for merge in serialized.get("model", {}).get("merges", []):
            if isinstance(merge, str):
                left, separator, right = merge.partition(" ")
                if separator:
                    merges.append((left, right))
            elif isinstance(merge, dict):
                left, right = merge.get("left"), merge.get("right")
                if isinstance(left, str) and isinstance(right, str):
                    merges.append((left, right))
            elif isinstance(merge, list) and len(merge) == 2:
                if isinstance(merge[0], str) and isinstance(merge[1], str):
                    merges.append((merge[0], merge[1]))
        (staging / "merges.txt").write_text(
            "#version: 0.2\n"
            + "".join(f"{left} {right}\n" for left, right in merges),
            encoding="utf-8",
        )
        (staging / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "ByteLevelBPE",
                    "tokenizer_version": "two-context-bpe-v1",
                    "model_type": "bpe",
                    "unk_token": "<unk>",
                    "bos_token": "<bos>",
                    "eos_token": "<eos>",
                    "pad_token": "<pad>",
                    "vocab_size": len(vocabulary),
                    "seed": seed,
                    "source": "locally trained from approved context train splits",
                    "pretrained_model": None,
                    "pretokenizer": "byte_level",
                    "context_ids": sorted(ALLOWED_CONTEXT_IDS),
                },
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )

        context_metrics: dict[str, dict] = {}
        for context_id in sorted(ALLOWED_CONTEXT_IDS):
            split_metrics: dict[str, dict] = {}
            for split in SPLITS:
                documents = characters = token_count = unknown_count = 0
                ids_seen: set[int] = set()
                frequencies: Counter[int] = Counter()
                for record in _read_context_records(input_dir, context_id, split):
                    text = record["text"]
                    encoded_ids = trained.encode(
                        f"<|context_{context_id}|>\n{text}"
                    ).ids
                    documents += 1
                    characters += len(text)
                    token_count += len(encoded_ids)
                    unknown_id = trained.token_to_id("<unk>")
                    unknown_count += sum(token_id == unknown_id for token_id in encoded_ids)
                    ids_seen.update(encoded_ids)
                    frequencies.update(encoded_ids)
                if documents:
                    split_metrics[split] = {
                        "documents": documents,
                        "characters": characters,
                        "tokens": token_count,
                        "unknown_tokens": unknown_count,
                        "unknown_token_rate": unknown_count / token_count if token_count else 0.0,
                        "vocabulary_coverage": len(ids_seen) / len(vocabulary),
                        "compression_ratio_characters_per_token": (
                            characters / token_count if token_count else 0.0
                        ),
                        "top_token_frequencies": [
                            {"token_id": token_id, "count": count}
                            for token_id, count in frequencies.most_common(20)
                        ],
                    }
            context_metrics[context_id] = split_metrics

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": seed,
            "training_files": [
                path.relative_to(input_dir).as_posix() for path in train_files
            ],
            "training_source": "approved train text only",
            "pretrained_tokenizer_loaded": False,
            "target_vocab_size": vocab_size,
            "actual_vocab_size": len(vocabulary),
            "special_tokens": list(SPECIAL_TOKENS),
            "context_metrics": context_metrics,
            "reload_and_round_trip": {
                "passed": trained.decode(
                    trained.encode("Bahasa Indonesia dan pengetahuan umum.").ids
                ).strip() == "Bahasa Indonesia dan pengetahuan umum."
            },
        }
        (staging / "tokenizer_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=260)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        report = train_tokenizer(
            args.input_dir, args.output_dir, args.vocab_size, args.seed
        )
    except (
        FileExistsError,
        FileNotFoundError,
        PermissionError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"Tokenizer training failed: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "actual_vocab_size": report["actual_vocab_size"],
                "target_vocab_size": report["target_vocab_size"],
                "round_trip_passed": report["reload_and_round_trip"]["passed"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
