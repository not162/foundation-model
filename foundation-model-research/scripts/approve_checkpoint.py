#!/usr/bin/env python
"""Promote a trained checkpoint only after an explicit deployment approval."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch

from .checkpoint_utils import save_checkpoint, verify_checkpoint
from .context_policy import ALLOWED_CONTEXT_IDS, load_research_config
from .decoder_model import TwoMillionEmbeddingModel


def approve_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    approved_by: str,
    approval_reason: str,
) -> dict:
    if not approved_by.strip() or not approval_reason.strip():
        raise ValueError("approver and approval reason are required")
    verification = verify_checkpoint(checkpoint_path)
    if output_path.resolve() == checkpoint_path.resolve():
        raise ValueError("approved output must be a separate checkpoint file")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = load_research_config()["model"]
    expected_config = {
        "vocab_size": config["vocab_size"],
        "context_length": config["context_length"],
        "layers": config["layers"],
        "hidden_size": config["hidden_size"],
        "attention_heads": config["attention_heads"],
        "head_dim": config["head_dimension"],
        "intermediate_size": config["intermediate_size"],
        "embedding_dimension": config["embedding_dimension"],
        "tie_embeddings": config["tie_embeddings"],
        "pretrained_model_used": False,
        "initialization": "random",
    }
    if (
        state.get("initialization") != "random"
        or state.get("pretrained_model_used") is not False
        or int(state.get("step", 0)) <= 0
    ):
        raise PermissionError("checkpoint is not a trained random-initialized model")
    model_config = state.get("model_config")
    if not isinstance(model_config, dict) or any(
        model_config.get(key) != value
        for key, value in expected_config.items()
    ):
        raise PermissionError("checkpoint configuration does not match research.yaml")
    if state.get("model_version") != "foundation-mini-two-context-v1":
        raise PermissionError("checkpoint model version is not supported")
    model = TwoMillionEmbeddingModel(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        hidden_size=config["hidden_size"],
        attention_heads=config["attention_heads"],
        embedding_dimension=config["embedding_dimension"],
        intermediate_size=config["intermediate_size"],
        seed=int(state.get("seed", 1729)),
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    target_parameters = config["target_parameters"]
    tolerance = config["parameter_tolerance_fraction"]
    parameter_count = model.trainable_parameter_count()
    if abs(parameter_count - target_parameters) > target_parameters * tolerance:
        raise PermissionError("checkpoint parameter count is outside target tolerance")
    if state.get("trainable_parameters") != parameter_count:
        raise PermissionError("checkpoint parameter-count provenance does not match")
    losses = state.get("context_loss", {})
    if any(
        not isinstance(losses.get(context, {}).get("validation_loss"), (int, float))
        for context in ALLOWED_CONTEXT_IDS
    ):
        raise PermissionError("checkpoint lacks validation loss for both contexts")
    if (
        not isinstance(state.get("tokenizer_sha256"), str)
        or not state["tokenizer_sha256"]
        or not isinstance(state.get("tokenizer_version"), str)
    ):
        raise PermissionError("checkpoint tokenizer provenance is missing")
    if not isinstance(state.get("dataset_audit_sha256"), str):
        raise PermissionError("checkpoint dataset audit provenance is missing")

    promoted = dict(state)
    promoted["approved_for_deployment"] = True
    promoted["deployment_approval"] = {
        "approved_by": approved_by.strip(),
        "reason": approval_reason.strip(),
        "approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint_sha256": verification["manifest"]["sha256"],
    }
    manifest = save_checkpoint(output_path, promoted)
    return {
        "approved": True,
        "checkpoint_sha256": manifest["sha256"],
        "trainable_parameters": parameter_count,
        "approved_by": approved_by.strip(),
        "output_filename": output_path.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    try:
        report = approve_checkpoint(
            args.checkpoint, args.output, args.approved_by, args.reason
        )
    except (FileNotFoundError, PermissionError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"Checkpoint approval denied: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
