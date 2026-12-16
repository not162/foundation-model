#!/usr/bin/env python
"""Generate deterministic, provenance-bearing synthetic text examples."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .profile_environment import LANGUAGES


TEMPLATE_VERSION = "v1"


def math_sample(index: int) -> dict:
    a = 1 + (index * 7) % 50
    b = 1 + (index * 11) % 25
    return {
        "instruction": "Hitung hasil penjumlahan.",
        "response": f"{a} + {b} = {a + b}.",
        "answer": a + b,
        "validity": "arithmetic_checkable",
    }


def grammar_sample(index: int) -> dict:
    templates = (
        ("indonesia", "Anak itu membaca buku di perpustakaan."),
        ("english", "The child is reading a book in the library."),
        ("sunda", "Budak éta maca buku di perpustakaan."),
        ("jawa", "Bocah iku maca buku ing perpustakaan."),
    )
    language, text = templates[index % len(templates)]
    return {
        "instruction": "Tulis kembali kalimat dengan bentuk yang benar.",
        "response": text,
        "language": language,
        "validity": "template_review_required",
    }


def qa_sample(index: int) -> dict:
    questions = (
        ("Apa fungsi akar pada tumbuhan?", "Akar menyerap air dan mineral serta menopang tumbuhan."),
        ("What is the purpose of an instruction?", "An instruction tells someone how to perform a task."),
        ("Apa fungsi jaringan pada komputer?", "Jaringan memungkinkan komputer saling bertukar data."),
    )
    question, answer = questions[index % len(questions)]
    return {
        "instruction": question,
        "response": answer,
        "validity": "human_review_required",
    }


def iter_samples(count: int) -> Iterable[dict]:
    for index in range(count):
        kind = index % 3
        if kind == 0:
            sample = math_sample(index)
            sample["task_type"] = "mathematics"
        elif kind == 1:
            sample = grammar_sample(index)
            sample["task_type"] = "grammar"
        else:
            sample = qa_sample(index)
            sample["task_type"] = "general_qa"
        yield sample


def generate_synthetic(output_dir: Path, count: int, seed: int) -> dict:
    if count <= 0:
        raise ValueError("count must be positive")
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )
    random.seed(seed)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        destination = staging / "synthetic.jsonl"
        provenance = {
            "dataset_type": "synthetic",
            "template_version": TEMPLATE_VERSION,
            "seed": seed,
            "source": "deterministic local templates",
            "pretrained_model_used": False,
            "human_generated": False,
        }
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            for index, sample in enumerate(iter_samples(count)):
                row = {
                    "synthetic_id": f"synthetic-{index:08d}",
                    "text": f"{sample['instruction']} {sample['response']}",
                    **sample,
                    "provenance": {
                        **provenance,
                        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "template_index": index,
                    },
                }
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_type": "synthetic",
            "count": count,
            "seed": seed,
            "template_version": TEMPLATE_VERSION,
            "pretrained_model_used": False,
            "provenance_file": "synthetic.jsonl",
            "validity_notice": (
                "Samples require their stated validity review before training use."
            ),
        }
        (staging / "synthetic_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        report = generate_synthetic(args.output_dir, args.count, args.seed)
    except (FileExistsError, ValueError) as error:
        print(f"Synthetic generation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
