#!/usr/bin/env python
"""Resource-gated random-initialization pretraining executable."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import torch
from tokenizers import Tokenizer

from .checkpoint_utils import save_checkpoint, verify_checkpoint
from .decoder_model import TwoMillionEmbeddingModel
from .experiment_registry import register_experiment, utc_timestamp
from .model_math import dense_transformer_training_flops, training_tokens
from .profile_environment import build_profile


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)


def configure_cpu_threads() -> dict[str, int]:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return {
        "intraop_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }


def iter_training_sequences(
    processed_data: Path,
    tokenizer: Tokenizer,
    context_length: int,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    token_buffer: list[int] = []
    for language_dir in sorted(processed_data.iterdir()):
        if not language_dir.is_dir():
            continue
        train_file = language_dir / "train.jsonl"
        if not train_file.is_file():
            continue
        with train_file.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                if not isinstance(text, str):
                    continue
                token_buffer.extend(tokenizer.encode(text).ids)
                while len(token_buffer) >= context_length + 1:
                    sequence = token_buffer[: context_length + 1]
                    del token_buffer[: context_length]
                    yield (
                        torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0),
                        torch.tensor(sequence[1:], dtype=torch.long).unsqueeze(0),
                    )


def iter_validation_sequences(
    processed_data: Path,
    tokenizer: Tokenizer,
    context_length: int,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    token_buffer: list[int] = []
    for language_dir in sorted(processed_data.iterdir()):
        if not language_dir.is_dir():
            continue
        validation_file = language_dir / "validation.jsonl"
        if not validation_file.is_file():
            continue
        with validation_file.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                text = record.get("text")
                if not isinstance(text, str):
                    continue
                token_buffer.extend(tokenizer.encode(text).ids)
                while len(token_buffer) >= context_length + 1:
                    sequence = token_buffer[: context_length + 1]
                    del token_buffer[: context_length]
                    yield (
                        torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0),
                        torch.tensor(sequence[1:], dtype=torch.long).unsqueeze(0),
                    )


def serializable_training_params(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def startup_gate(
    project_root: Path,
    processed_data: Path,
    tokenizer_path: Path,
) -> dict:
    profile = build_profile(project_root)
    failures: list[str] = []
    if not profile["training_resource_gate"]["passed"]:
        failures.append(
            "available RAM is below the configured 2 GiB training safety floor"
        )
    if not processed_data.is_dir():
        failures.append(f"processed data directory not found: {processed_data}")
    else:
        train_files = sorted(processed_data.glob("*/train.jsonl"))
        validation_files = sorted(processed_data.glob("*/validation.jsonl"))
        if not train_files:
            failures.append("no processed train.jsonl files found")
        if not validation_files:
            failures.append("no processed validation.jsonl files found")
        for train_file in train_files:
            with train_file.open("r", encoding="utf-8") as source:
                first_line = source.readline()
                if first_line:
                    record = json.loads(first_line)
                    if record.get("license_review_status") != "approved":
                        failures.append(
                            f"unapproved training data: {train_file}"
                        )
                    permitted = record.get("permitted_usage", [])
                    if isinstance(permitted, list) and "model_training" not in permitted:
                        failures.append(
                            f"model_training not permitted: {train_file}"
                        )
    if not tokenizer_path.is_file():
        failures.append(f"independent tokenizer not found: {tokenizer_path}")
    else:
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            if tokenizer.get_vocab_size() <= 0:
                failures.append("tokenizer vocabulary is empty")
        except Exception as error:
            failures.append(f"tokenizer reload failed: {error}")
    return {
        "passed": not failures,
        "failures": failures,
        "profile": profile,
    }


def run_training(args: argparse.Namespace) -> int:
    project_root = Path(__file__).resolve().parents[1]
    processed_data = args.processed_data.resolve()
    tokenizer_path = args.tokenizer.resolve()
    gate = startup_gate(project_root, processed_data, tokenizer_path)
    if not gate["passed"]:
        report = {
            "executed": False,
            "phase": "pretraining",
            "gate": gate,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "startup_gate.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        return 2

    configure_cpu_threads()
    set_deterministic_seed(args.seed)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    model = TwoMillionEmbeddingModel(
        vocab_size=tokenizer.get_vocab_size(),
        context_length=args.context_length,
        hidden_size=args.hidden_size,
        attention_heads=args.attention_heads,
        intermediate_size=args.intermediate_size,
        seed=args.seed,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    warmup_steps = max(1, args.max_micro_steps // args.gradient_accumulation)

    def learning_rate_multiplier(step: int) -> float:
        warmup = min(1.0, (step + 1) / warmup_steps)
        if step < warmup_steps:
            return warmup
        decay_denominator = max(
            1,
            args.max_micro_steps // args.gradient_accumulation - warmup_steps,
        )
        progress = min(
            1.0,
            (step - warmup_steps) / decay_denominator,
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_multiplier,
    )
    initial_loss = None
    optimizer_steps = 0
    best_validation_loss = math.inf
    no_improvement_steps = 0
    model.train()

    try:
        from psutil import Process
    except Exception:
        Process = None
    process = Process() if Process is not None else None
    start_time = time.monotonic()
    sequence_stream = iter_training_sequences(
        processed_data,
        tokenizer,
        args.context_length,
    )

    for micro_step in range(args.max_micro_steps):
        try:
            input_ids, labels = next(sequence_stream)
        except StopIteration:
            break
        _, loss = model(input_ids, labels)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("pretraining loss is non-finite")
        scaled_loss = loss / args.gradient_accumulation
        scaled_loss.backward()

        if (micro_step + 1) % args.gradient_accumulation == 0:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if initial_loss is None:
                initial_loss = loss.item()

            if optimizer_steps % args.validation_interval == 0:
                model.eval()
                validation_losses: list[float] = []
                validation_count = 0
                for input_ids, labels in iter_validation_sequences(
                    processed_data,
                    tokenizer,
                    args.context_length,
                ):
                    if validation_count >= args.max_validation_sequences:
                        break
                    with torch.no_grad():
                        _, validation_loss = model(input_ids, labels)
                    if validation_loss is not None:
                        validation_losses.append(validation_loss.item())
                    validation_count += 1
                model.train()
                if validation_losses:
                    validation_loss = sum(validation_losses) / len(validation_losses)
                    if validation_loss < best_validation_loss:
                        best_validation_loss = validation_loss
                        no_improvement_steps = 0
                    else:
                        no_improvement_steps += 1

            if optimizer_steps % args.checkpoint_interval == 0:
                checkpoint_path = (
                    args.output_dir
                    / f"optimizer-step-{optimizer_steps:08d}.pt"
                )
                save_checkpoint(
                    checkpoint_path,
                    {
                        "initialization": "random",
                        "pretrained_model_used": False,
                        "approved_for_deployment": False,
                        "model_id": "foundation-mini-random-v1",
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "step": optimizer_steps,
                        "model_config": model.config,
                        "seed": args.seed,
                        "training_params": serializable_training_params(args),
                    },
                )
                verify_checkpoint(checkpoint_path)

            if no_improvement_steps >= args.early_stopping_patience:
                break

    elapsed_seconds = time.monotonic() - start_time
    tokens = training_tokens(
        optimizer_steps,
        batch_size=1,
        gradient_accumulation=args.gradient_accumulation,
        sequence_length=args.context_length,
    )
    training_parameters = model.trainable_parameter_count()
    final_checkpoint = args.output_dir / "pretraining-final.pt"
    save_checkpoint(
        final_checkpoint,
        {
            "initialization": "random",
            "pretrained_model_used": False,
            "approved_for_deployment": False,
            "model_id": "foundation-mini-random-v1",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "step": optimizer_steps,
            "model_config": model.config,
            "seed": args.seed,
            "training_params": serializable_training_params(args),
            "initial_loss": initial_loss,
            "best_validation_loss": (
                best_validation_loss if math.isfinite(best_validation_loss) else None
            ),
        },
    )
    final_verification = verify_checkpoint(final_checkpoint)
    report = {
        "executed": True,
        "phase": "pretraining",
        "seed": args.seed,
        "model_config": model.config,
        "trainable_parameters": training_parameters,
        "optimizer_steps": optimizer_steps,
        "training_tokens": tokens,
        "estimated_dense_training_flops": dense_transformer_training_flops(
            training_parameters,
            tokens,
        ),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "checkpoint": str(final_checkpoint),
        "checkpoint_verified": final_verification["verified"],
        "initial_loss": initial_loss,
        "best_validation_loss": (
            best_validation_loss if math.isfinite(best_validation_loss) else None
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pretraining_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    register_experiment(
        project_root / "experiments" / "experiments.jsonl",
        {
            "experiment_id": f"pretraining-{args.seed}-{optimizer_steps}",
            "timestamp": utc_timestamp(),
            "model_config": model.config,
            "dataset_version": str(processed_data.resolve()),
            "random_seed": args.seed,
            "training_params": serializable_training_params(args),
            "hardware": gate["profile"],
            "validation_metrics": {
                "initial_loss": initial_loss,
                "best_validation_loss": report["best_validation_loss"],
            },
            "checkpoint_location": str(final_checkpoint),
        },
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--processed-data",
        type=Path,
        default=Path("data/processed/corpus-v1/data"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("03_tokenizer/artifacts/v1/tokenizer.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/pretraining"),
    )
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=765)
    parser.add_argument("--attention-heads", type=int, default=15)
    parser.add_argument("--intermediate-size", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-micro-steps", type=int, default=16)
    parser.add_argument("--validation-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--max-validation-sequences", type=int, default=16)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    processed_data = args.processed_data.resolve()
    tokenizer_path = args.tokenizer.resolve()
    if args.check_only:
        gate = startup_gate(project_root, processed_data, tokenizer_path)
        print(json.dumps(gate, indent=2, sort_keys=True))
        return 0 if gate["passed"] else 2
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
