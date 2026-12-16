#!/usr/bin/env python
"""Build deterministic, licensed-by-project context datasets for phases 00-13."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


GENERAL_TEMPLATES = (
    ("mathematics", "If {a} + {b} = {c}, what is {b}?", "Use subtraction: {b} = {c} - {a}."),
    ("science", "What is the primary role of {organ} in {system}?", "{organ} supports {system} through its biological function."),
    ("history", "Why is {event} historically significant?", "{event} matters because it changed {outcome}."),
    ("geography", "Where is {place} located?", "{place} is located in {region}."),
    ("economics", "What does {term} mean?", "{term} describes {definition}."),
    ("technology", "What is {technology} used for?", "{technology} is used to {purpose}."),
)

INDONESIAN_TEMPLATES = (
    ("tata_bahasa", "{subject} adalah kalimat yang menyatakan {meaning}."),
    ("morfologi", "Awalan {prefix} pada kata dasar {base} membentuk makna {meaning}."),
    ("semantik", "Makna kata {word} dalam konteks ini adalah {meaning}."),
    ("pragmatik", "Ucapan “{utterance}” dapat berarti {meaning} sesuai konteks."),
    ("kosakata", "Sinonim {word} dalam konteks ini adalah {synonym}."),
    ("percakapan", "Jawaban yang tepat untuk “{question}” dalam percakapan ini adalah “{answer}”."),
)


def build_context01(count: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    values = [
        (12, 7, 19),
        ("jantung", "sistem peredaran darah"),
        ("Revolusi Industri", "produksi, ekonomi, dan kehidupan perkotaan"),
        ("Pulau Jawa", "Indonesia"),
        ("inflasi", "kenaikan tingkat harga secara umum"),
        ("algoritma pencarian", "menemukan item yang relevan"),
    ]
    for index in range(count):
        kind, question, answer_template = GENERAL_TEMPLATES[index % len(GENERAL_TEMPLATES)]
        value = values[index % len(values)]
        if kind == "mathematics":
            a, b, c = value
            question = question.format(a=a, b=b, c=c)
            answer = answer_template.format(a=a, b=b, c=c)
        elif kind == "science":
            organ, system = value
            question = question.format(organ=organ, system=system)
            answer = answer_template.format(organ=organ, system=system)
        elif kind == "history":
            event, outcome = value
            question = question.format(event=event)
            answer = answer_template.format(event=event, outcome=outcome)
        elif kind == "geography":
            place, region = value
            question = question.format(place=place)
            answer = answer_template.format(place=place, region=region)
        elif kind == "economics":
            term, definition = value
            question = question.format(term=term)
            answer = answer_template.format(term=term, definition=definition)
        else:
            technology, purpose = value
            question = question.format(technology=technology)
            answer = answer_template.format(technology=technology, purpose=purpose)
        rows.append({
            "id": f"context01-{index:06d}",
            "context": "general",
            "domain": kind,
            "instruction": question,
            "response": answer,
            "text": f"{question}\n{answer}",
            "license": "project-generated synthetic template",
            "consent_status": "not_applicable",
            "approval_status": "approved",
            "permitted_usage": ["model_training", "evaluation"],
            "provenance": {
                "dataset_type": "synthetic",
                "generator": "deterministic_context_template",
                "seed": seed,
            },
        })
    return rows


def build_context02(count: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    examples = (
        ("tata_bahasa", "Kalimat transitif", "subjek melakukan tindakan kepada objek"),
        ("morfologi", "ber-", "jalan", "memiliki makna melakukan jalan"),
        ("semantik", "keras", "keras", "dengan ciri keras"),
        ("pragmatik", "Silakan masuk!", "permintaan atau izin"),
        ("kosakata", "cepat", "laras"),
        ("percakapan", "Apa kabar?", "Kabarku baik."),
    )
    for index in range(count):
        kind = INDONESIAN_TEMPLATES[index % len(INDONESIAN_TEMPLATES)][0]
        example = examples[index % len(examples)]
        if kind == "tata_bahasa":
            subject, meaning = example[1], example[2]
            template = INDONESIAN_TEMPLATES[0][1]
            text = template.format(subject=subject, meaning=meaning)
            instruction = "Jelaskan ciri kalimat berikut."
        elif kind == "morfologi":
            prefix, base, meaning = example[1], example[2], example[3]
            template = INDONESIAN_TEMPLATES[1][1]
            text = template.format(prefix=prefix, base=base, meaning=meaning)
            instruction = "Analisis pembentukan kata."
        elif kind == "semantik":
            word = example[1]
            meaning = example[3]
            template = INDONESIAN_TEMPLATES[2][1]
            text = template.format(word=word, meaning=meaning)
            instruction = "Tentukan makna kata dalam konteks."
        elif kind == "pragmatik":
            utterance, meaning = example[1], example[2]
            template = INDONESIAN_TEMPLATES[3][1]
            text = template.format(utterance=utterance, meaning=meaning)
            instruction = "Tafsirkan makna pragmatik."
        elif kind == "kosakata":
            word, synonym = example[1], example[2]
            template = INDONESIAN_TEMPLATES[4][1]
            text = template.format(word=word, synonym=synonym)
            instruction = "Temukan padanan kata."
        else:
            question, answer = example[1], example[2]
            template = INDONESIAN_TEMPLATES[5][1]
            text = template.format(question=question, answer=answer)
            instruction = "Berikan respons percakapan yang tepat."
        rows.append({
            "id": f"context02-{index:06d}",
            "context": "indonesia",
            "domain": kind,
            "instruction": instruction,
            "response": text,
            "text": f"{instruction}\n{text}",
            "license": "project-generated synthetic template",
            "consent_status": "not_applicable",
            "approval_status": "approved",
            "permitted_usage": ["model_training", "evaluation"],
            "provenance": {
                "dataset_type": "synthetic",
                "generator": "deterministic_indonesian_template",
                "seed": seed,
            },
        })
    return rows


def write_atomic(output_dir: Path, rows: list[dict], name: str) -> dict:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
    ) as staging_name:
        staging = Path(staging_name)
        path = staging / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as destination:
            for row in rows:
                row["generated_at"] = datetime.now(timezone.utc).isoformat()
                destination.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "count": len(rows),
            "dataset_type": "synthetic",
        }
        (staging / f"{name}_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_dir)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/context"))
    parser.add_argument("--general-count", type=int, default=600)
    parser.add_argument("--indonesian-count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    try:
        c1 = build_context01(args.general_count, args.seed)
        c2 = build_context02(args.indonesian_count, args.seed)
        r1 = write_atomic(args.output_dir / "context01_general", c1, "context01_general")
        r2 = write_atomic(args.output_dir / "context02_indonesia", c2, "context02_indonesia")
    except (FileExistsError, ValueError) as error:
        print(f"Context data build failed: {error}", file=__import__("sys").stderr)
        return 1
    print(json.dumps({"context01": r1, "context02": r2}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
