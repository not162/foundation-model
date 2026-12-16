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

from .checkpoint_utils import save_checkpoint, sha256_file, verify_checkpoint
from .context_policy import ALLOWED_CONTEXT_IDS, load_research_config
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
    sampling_mode: str = "balanced",
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    config = load_research_config()
    mode_weights = config["experiments"].get(sampling_mode)
    if mode_weights is None:
        if sampling_mode == "balanced":
            mode_weights = {"general": 0.5, "indonesia": 0.5}
        else:
            raise ValueError(f"unknown context sampling mode: {sampling_mode}")
    schedule = [
        context_id
        for context_id in sorted(ALLOWED_CONTEXT_IDS)
        for _ in range(round(float(mode_weights.get(context_id, 0.0)) * 100))
    ]
    if not schedule:
        raise ValueError("context sampling mode must give a positive weight")
    streams = {
        context_id: iter_context_sequences(
            processed_data, tokenizer, context_length, context_id, "train"
        )
        for context_id in sorted(ALLOWED_CONTEXT_IDS)
        if mode_weights.get(context_id, 0.0) > 0
    }
    active = set(streams)
    while active:
        made_progress = False
        for context_id in schedule:
            if context_id not in active:
                continue
            try:
                inputs, labels = next(streams[context_id])
            except StopIteration:
                active.remove(context_id)
                continue
            made_progress = True
            yield context_id, inputs, labels
        if not made_progress and active:
            active.clear()


def iter_context_sequences(
    processed_data: Path,
    tokenizer: Tokenizer,
    context_length: int,
    context_id: str,
    split: str,
) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    if context_id not in ALLOWED_CONTEXT_IDS:
        raise ValueError(f"unknown context_id: {context_id}")
    token_buffer: list[int] = []
    data_file = processed_data / context_id / f"{split}.jsonl"
    if not data_file.is_file():
        return
    with data_file.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record.get("context_id") != context_id
                or record.get("approval_status") != "approved"
                or record.get("consent_status")
                not in {"granted", "not_applicable"}
                or record.get("language") != "id"
                or record.get("processing_status") != "processed"
            ):
                raise PermissionError(
                    f"{context_id}/{split}.jsonl:{line_number} failed training eligibility"
                )
            text = record.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{context_id}/{split}.jsonl:{line_number} has no text")
            token_buffer.extend(
                tokenizer.encode(f"<|context_{context_id}|>\n{text}").ids
            )
            while len(token_buffer) >= context_length + 1:
                sequence = token_buffer[: context_length + 1]
                del token_buffer[:context_length]
                yield (
                    torch.tensor(sequence[:-1], dtype=torch.long).unsqueeze(0),
                    torch.tensor(sequence[1:], dtype=torch.long).unsqueeze(0),
                )


def iter_validation_sequences(
    processed_data: Path,
    tokenizer: Tokenizer,
    context_length: int,
    context_id: str | None = None,
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    context_ids = [context_id] if context_id else sorted(ALLOWED_CONTEXT_IDS)
    for selected_context in context_ids:
        if selected_context not in ALLOWED_CONTEXT_IDS:
            raise ValueError(f"unknown context_id: {selected_context}")
        for input_ids, labels in iter_context_sequences(
            processed_data, tokenizer, context_length, selected_context, "validation"
        ):
            yield selected_context, input_ids, labels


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
    tokenizer_digest: str | None = None
    tokenizer_version: str | None = None
    dataset_audit_digest: str | None = None
    if not profile["training_resource_gate"]["passed"]:
        failures.append(
            "available RAM is below the configured 2 GiB training safety floor"
        )
    if not processed_data.is_dir():
        failures.append(f"processed data directory not found: {processed_data}")
    else:
        audit_path = processed_data / "dataset_audit.json"
        if not audit_path.is_file():
            failures.append("processed dataset audit report is missing")
        else:
            try:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                if set(audit.get("allowed_context_ids", [])) != ALLOWED_CONTEXT_IDS:
                    failures.append("dataset audit context set does not match policy")
            except (OSError, json.JSONDecodeError):
                failures.append("processed dataset audit report is invalid")
        unexpected = {
            entry.name
            for entry in processed_data.iterdir()
            if entry.is_dir() and entry.name not in ALLOWED_CONTEXT_IDS
        }
        if unexpected:
            failures.append(f"unexpected context directories: {sorted(unexpected)}")
        for context_id in sorted(ALLOWED_CONTEXT_IDS):
            for split in ("train", "validation"):
                context_file = processed_data / context_id / f"{split}.jsonl"
                if not context_file.is_file():
                    failures.append(f"missing {context_id}/{split}.jsonl")
                    continue
                with context_file.open("r", encoding="utf-8") as source:
                    if not any(line.strip() for line in source):
                        failures.append(f"empty {context_id}/{split}.jsonl")
            for split in ("train", "validation"):
                context_file = processed_data / context_id / f"{split}.jsonl"
                if not context_file.is_file():
                    continue
                with context_file.open("r", encoding="utf-8") as source:
                    for line_number, line in enumerate(source, start=1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            failures.append(
                                f"invalid JSON in {context_id}/{split}.jsonl:{line_number}"
                            )
                            break
                        if (
                            record.get("context_id") != context_id
                            or record.get("approval_status") != "approved"
                            or record.get("consent_status") not in {"granted", "not_applicable"}
                            or record.get("language") != "id"
                            or record.get("processing_status") != "processed"
                        ):
                            failures.append(
                                f"ineligible record in {context_id}/{split}.jsonl:{line_number}"
                            )
                            break
    if not tokenizer_path.is_file():
        failures.append(f"independent tokenizer not found: {tokenizer_path}")
    else:
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            tokenizer_config_path = tokenizer_path.with_name("tokenizer_config.json")
            tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
            tokenizer_digest = sha256_file(tokenizer_path)
            tokenizer_version = tokenizer_config["tokenizer_version"]
            dataset_audit_digest = sha256_file(processed_data / "dataset_audit.json")
            if tokenizer.get_vocab_size() != load_research_config()["model"]["vocab_size"]:
                failures.append(
                    "tokenizer vocabulary size does not match research.yaml"
                )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            failures.append(f"tokenizer reload failed: {error}")
    return {
        "passed": not failures,
        "failures": failures,
        "profile": profile,
        "tokenizer_sha256": tokenizer_digest,
        "tokenizer_version": tokenizer_version,
        "dataset_audit_sha256": dataset_audit_digest,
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
    tokenizer_digest = gate["tokenizer_sha256"]
    tokenizer_version = gate["tokenizer_version"]
    dataset_audit_digest = gate["dataset_audit_sha256"]
    expected_model = load_research_config()["model"]
    if (
        args.vocab_size != expected_model["vocab_size"]
        or args.layers != expected_model["layers"]
        or args.hidden_size != expected_model["hidden_size"]
        or args.attention_heads != expected_model["attention_heads"]
        or args.intermediate_size != expected_model["intermediate_size"]
        or args.context_length != expected_model["context_length"]
    ):
        raise ValueError("training arguments must match configs/research.yaml")

    model = TwoMillionEmbeddingModel(
        vocab_size=tokenizer.get_vocab_size(),
        context_length=args.context_length,
        hidden_size=args.hidden_size,
        attention_heads=args.attention_heads,
        intermediate_size=args.intermediate_size,
        seed=args.seed,
    )
    initialization_statistics = {
        name: {
            "mean": float(parameter.detach().mean().item()),
            "std": float(parameter.detach().std().item()),
        }
        for name, parameter in model.named_parameters()
    }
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
    if args.resume_checkpoint is not None:
        resume_path = args.resume_checkpoint.resolve()
        verify_checkpoint(resume_path)
        resume_state = torch.load(
            resume_path, map_location="cpu", weights_only=True
        )
        if (
            resume_state.get("model_config") != model.config
            or resume_state.get("tokenizer_sha256") != tokenizer_digest
            or resume_state.get("dataset_audit_sha256") != dataset_audit_digest
            or resume_state.get("pretrained_model_used") is not False
            or resume_state.get("initialization") != "random"
        ):
            raise PermissionError(
                "resume checkpoint provenance does not match the current run"
            )
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        optimizer_steps = int(resume_state["step"])
        initial_loss = resume_state.get("initial_loss")
        previous_best = resume_state.get("best_validation_loss")
        if isinstance(previous_best, (int, float)):
            best_validation_loss = float(previous_best)
        initialization_statistics = resume_state.get(
            "initialization_statistics", initialization_statistics
        )
    model.train()

    try:
        from psutil import Process
    except Exception:
        Process = None
    process = Process() if Process is not None else None
    if process is not None:
        process.cpu_percent(interval=None)
    peak_rss_bytes = 0
    peak_cpu_percent = 0.0
    memory_limit_bytes = int(
        gate["profile"]["memory"]["total_bytes"]
        * load_research_config()["training"]["maximum_ram_fraction"]
    )
    start_time = time.monotonic()
    sequence_stream = iter_training_sequences(
        processed_data,
        tokenizer,
        args.context_length,
        args.sampling_mode,
    )
    training_losses: dict[str, list[float]] = {
        context_id: [] for context_id in sorted(ALLOWED_CONTEXT_IDS)
    }
    validation_losses_by_context: dict[str, list[float]] = {
        context_id: [] for context_id in sorted(ALLOWED_CONTEXT_IDS)
    }

    start_micro_step = optimizer_steps * args.gradient_accumulation
    for micro_step in range(start_micro_step, args.max_micro_steps):
        try:
            context_id, input_ids, labels = next(sequence_stream)
        except StopIteration:
            break
        _, loss = model(input_ids, labels)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("pretraining loss is non-finite")
        if process is not None:
            peak_rss_bytes = max(peak_rss_bytes, process.memory_info().rss)
            peak_cpu_percent = max(
                peak_cpu_percent, process.cpu_percent(interval=0.05)
            )
            if process.memory_info().rss > memory_limit_bytes:
                raise MemoryError(
                    "training stopped after process RSS exceeded the configured RAM fraction"
                )
        training_losses[context_id].append(loss.item())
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
                for context_id in sorted(ALLOWED_CONTEXT_IDS):
                    context_losses: list[float] = []
                    for _selected_context, input_ids, labels in iter_validation_sequences(
                        processed_data,
                        tokenizer,
                        args.context_length,
                        context_id,
                    ):
                        if len(context_losses) >= args.max_validation_sequences:
                            break
                        with torch.no_grad():
                            _, validation_loss = model(input_ids, labels)
                        if validation_loss is not None:
                            context_losses.append(validation_loss.item())
                    validation_losses_by_context[context_id] = context_losses
                    validation_losses.extend(context_losses)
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
                        "model_id": "foundation-mini-two-context-v1",
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "step": optimizer_steps,
                        "model_config": model.config,
                        "trainable_parameters": model.trainable_parameter_count(),
                        "initial_loss": initial_loss,
                        "initialization_statistics": initialization_statistics,
                        "seed": args.seed,
                        "model_version": "foundation-mini-two-context-v1",
                        "tokenizer_version": tokenizer_version,
                        "tokenizer_sha256": tokenizer_digest,
                        "dataset_audit_sha256": dataset_audit_digest,
                        "training_params": serializable_training_params(args),
                        "context_sampling_mode": args.sampling_mode,
                    },
                )
                verify_checkpoint(checkpoint_path)

            if no_improvement_steps >= args.early_stopping_patience:
                break

    elapsed_seconds = time.monotonic() - start_time
    if optimizer_steps == 0:
        raise RuntimeError(
            "no complete optimizer step completed; refusing to write a trained checkpoint"
        )
    model.eval()
    for context_id in sorted(ALLOWED_CONTEXT_IDS):
        context_losses: list[float] = []
        for _selected_context, input_ids, labels in iter_validation_sequences(
            processed_data,
            tokenizer,
            args.context_length,
            context_id,
        ):
            if len(context_losses) >= args.max_validation_sequences:
                break
            with torch.no_grad():
                _, validation_loss = model(input_ids, labels)
            if validation_loss is not None:
                context_losses.append(validation_loss.item())
        validation_losses_by_context[context_id] = context_losses
    model.train()
    final_validation_losses = [
        loss
        for losses in validation_losses_by_context.values()
        for loss in losses
    ]
    if final_validation_losses:
        best_validation_loss = sum(final_validation_losses) / len(final_validation_losses)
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
            "model_id": "foundation-mini-two-context-v1",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "step": optimizer_steps,
            "model_config": model.config,
            "trainable_parameters": training_parameters,
            "seed": args.seed,
            "model_version": "foundation-mini-two-context-v1",
            "tokenizer_version": tokenizer_version,
            "tokenizer_sha256": tokenizer_digest,
            "dataset_audit_sha256": dataset_audit_digest,
            "training_params": serializable_training_params(args),
            "context_sampling_mode": args.sampling_mode,
            "initial_loss": initial_loss,
            "context_loss": {
                context_id: {
                    "training_loss": (
                        sum(training_losses[context_id]) / len(training_losses[context_id])
                        if training_losses[context_id]
                        else None
                    ),
                    "validation_loss": (
                        sum(validation_losses_by_context[context_id])
                        / len(validation_losses_by_context[context_id])
                        if validation_losses_by_context[context_id]
                        else None
                    ),
                }
                for context_id in sorted(ALLOWED_CONTEXT_IDS)
            },
            "initialization_statistics": initialization_statistics,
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
        "context_sampling_mode": args.sampling_mode,
        "context_loss": {
            context_id: {
                "training_loss": (
                    sum(training_losses[context_id]) / len(training_losses[context_id])
                    if training_losses[context_id]
                    else None
                ),
                "validation_loss": (
                    sum(validation_losses_by_context[context_id])
                    / len(validation_losses_by_context[context_id])
                    if validation_losses_by_context[context_id]
                    else None
                ),
                "validation_perplexity": (
                    math.exp(
                        sum(validation_losses_by_context[context_id])
                        / len(validation_losses_by_context[context_id])
                    )
                    if validation_losses_by_context[context_id]
                    else None
                ),
            }
            for context_id in sorted(ALLOWED_CONTEXT_IDS)
        },
        "hardware_measurements": {
            "peak_process_rss_bytes": peak_rss_bytes if process is not None else None,
            "peak_process_cpu_percent": peak_cpu_percent if process is not None else None,
            "monitor_available": process is not None,
        },
        "initial_loss": initial_loss,
        "best_validation_loss": (
            best_validation_loss if math.isfinite(best_validation_loss) else None
        ),
        "validation_perplexity": (
            math.exp(best_validation_loss)
            if math.isfinite(best_validation_loss)
            else None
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
            "dataset_version": f"dataset-audit-sha256:{dataset_audit_digest}",
            "random_seed": args.seed,
            "training_params": serializable_training_params(args),
            "hardware": gate["profile"],
            "validation_metrics": {
                "initial_loss": initial_loss,
                "best_validation_loss": report["best_validation_loss"],
                "context_loss": report["context_loss"],
                "hardware_measurements": report["hardware_measurements"],
            },
            "checkpoint_location": final_checkpoint.name,
        },
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    config = load_research_config()
    model_config = config["model"]
    training_config = config["training"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--processed-data",
        type=Path,
        default=Path("data/processed/two-context-v1"),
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
    parser.add_argument("--seed", type=int, default=config["project"]["seed"])
    parser.add_argument("--vocab-size", type=int, default=model_config["vocab_size"])
    parser.add_argument("--layers", type=int, default=model_config["layers"])
    parser.add_argument("--hidden-size", type=int, default=model_config["hidden_size"])
    parser.add_argument(
        "--attention-heads", type=int, default=model_config["attention_heads"]
    )
    parser.add_argument(
        "--intermediate-size", type=int, default=model_config["intermediate_size"]
    )
    parser.add_argument(
        "--context-length", type=int, default=model_config["context_length"]
    )
    parser.add_argument(
        "--learning-rate", type=float, default=training_config["learning_rate"]
    )
    parser.add_argument(
        "--weight-decay", type=float, default=training_config["weight_decay"]
    )
    parser.add_argument(
        "--max-grad-norm", type=float, default=training_config["max_grad_norm"]
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=training_config["gradient_accumulation"],
    )
    parser.add_argument("--max-micro-steps", type=int, default=16)
    parser.add_argument("--validation-interval", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--max-validation-sequences", type=int, default=16)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--sampling-mode",
        choices=(
            "general_focused",
            "indonesia_focused",
            "combined_balanced",
            "combined_general_heavy",
            "combined_indonesia_heavy",
            "balanced",
        ),
        default=training_config["context_sampling"]["mode"],
    )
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
