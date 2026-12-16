#!/usr/bin/env python
"""Train an independent Byte-Level BPE tokenizer from processed JSONL text."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


LANGUAGES = ("indonesia", "english", "sunda", "jawa")
SPECIAL_TOKENS = ("<unk>", "<bos>", "<eos>", "<pad>")


def iter_records(training_files: Iterable[Path]) -> Iterable[tuple[str, dict]]:
    for path in training_files:
        language = path.parts[-2]
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                record_language = record.get("language", language)
                yield record_language, record


def discover_split_files(input_dir: Path, split: str) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for language in LANGUAGES:
        language_dir = input_dir / language
        if not language_dir.is_dir():
            continue
        files = sorted(language_dir.glob(f"{split}.jsonl"))
        if files:
            result[language] = files
    return result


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
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256")

    train_files_by_language = discover_split_files(input_dir, "train")
    train_files = [
        path
        for language_files in train_files_by_language.values()
        for path in language_files
    ]
    if not train_files:
        raise FileNotFoundError(
            "No processed train.jsonl files were found under "
            f"{input_dir}/<language>/train.jsonl"
        )

    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train([str(path) for path in train_files], trainer)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        tokenizer.save(str(staging / "tokenizer.json"), pretty=True)
        staging_tokenizer = Tokenizer.from_file(str(staging / "tokenizer.json"))

        vocab = {
            token: token_id
            for token, token_id in sorted(
                staging_tokenizer.get_vocab().items(), key=lambda item: item[1]
            )
        }
        (staging / "vocab.json").write_text(
            json.dumps(vocab, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        merges: list[str] = []
        serialized = json.loads(
            (staging / "tokenizer.json").read_text(encoding="utf-8")
        )
        raw_merges = serialized.get("model", {}).get("merges", [])
        if isinstance(raw_merges, list):
            for merge in raw_merges:
                if isinstance(merge, str):
                    parts = merge.split(" ", 1)
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))
                elif isinstance(merge, dict):
                    left = merge.get("left")
                    right = merge.get("right")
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
                    "model_type": "bpe",
                    "unk_token": "<unk>",
                    "bos_token": "<bos>",
                    "eos_token": "<eos>",
                    "pad_token": "<pad>",
                    "vocab_size": vocab_size,
                    "seed": seed,
                    "source": "locally trained",
                    "pretrained_model": None,
                    "pretokenizer": "byte_level",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        language_metrics: dict[str, dict] = {}
        all_metrics: list[dict] = []
        for language in LANGUAGES:
            for split in ("train", "validation", "test"):
                files = discover_split_files(input_dir, split).get(language, [])
                documents = 0
                characters = 0
                tokens = 0
                unknown_tokens = 0
                for _record_language, record in iter_records(files):
                    text = record.get("text")
                    if not isinstance(text, str):
                        continue
                    documents += 1
                    characters += len(text)
                    encoded = staging_tokenizer.encode(text)
                    tokens += len(encoded.ids)
                    unknown_tokens += sum(
                        token_id == staging_tokenizer.token_to_id("<unk>")
                        for token_id in encoded.ids
                    )
                if documents:
                    metrics = {
                        "documents": documents,
                        "characters": characters,
                        "tokens": tokens,
                        "unknown_tokens": unknown_tokens,
                        "compression_ratio_characters_per_token": (
                            characters / tokens if tokens else 0.0
                        ),
                        "unknown_token_rate": (
                            unknown_tokens / tokens if tokens else 0.0
                        ),
                    }
                    all_metrics.append({**metrics, "language": language, "split": split})
                    language_metrics.setdefault(language, {})[split] = metrics

        vocabulary = staging_tokenizer.get_vocab()
        used_ids = [
            frequency
            for frequency in vocabulary.values()
            if isinstance(frequency, int)
        ]
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": seed,
            "input_directory": str(input_dir),
            "training_files": [str(path) for path in train_files],
            "training_source": "processed local corpus",
            "pretrained_tokenizer_loaded": False,
            "target_vocab_size": vocab_size,
            "actual_vocab_size": len(vocabulary),
            "special_tokens": list(SPECIAL_TOKENS),
            "language_metrics": language_metrics,
            "vocabulary_id_range": {
                "minimum": min(used_ids) if used_ids else None,
                "maximum": max(used_ids) if used_ids else None,
            },
            "reload_and_round_trip": {
                "passed": staging_tokenizer.decode(
                    staging_tokenizer.encode("test Indonesian: bahasa").ids
                ).strip()
                == "test Indonesian: bahasa"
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
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        report = train_tokenizer(
            args.input_dir,
            args.output_dir,
            args.vocab_size,
            args.seed,
        )
    except (FileExistsError, FileNotFoundError, ValueError, json.JSONDecodeError) as error:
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
