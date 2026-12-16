#!/usr/bin/env python
"""Create and verify a random, untrained, deployment-denied mini checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checkpoint_utils import save_checkpoint, verify_checkpoint
from .decoder_model import TwoMillionEmbeddingModel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/initial/random-mini-v1.pt"),
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        print(
            f"Initial checkpoint already exists: {args.output}",
            file=sys.stderr,
        )
        return 1
    model = TwoMillionEmbeddingModel(seed=args.seed)
    state = {
        "initialization": "random",
        "pretrained_model_used": False,
        "training_completed": False,
        "approved_for_deployment": False,
        "model_id": "foundation-mini-random-v1",
        "seed": args.seed,
        "model_config": model.config,
        "model_state_dict": model.state_dict(),
    }
    manifest = save_checkpoint(args.output, state)
    verification = verify_checkpoint(args.output)
    report = {
        "checkpoint": str(args.output),
        "verified": verification["verified"],
        "sha256": manifest["sha256"],
        "initialization": "random",
        "pretrained_model_used": False,
        "training_completed": False,
        "approved_for_deployment": False,
        "parameter_count": model.trainable_parameter_count(),
        "model_config": model.config,
    }
    report_path = args.output.with_name("initial_checkpoint_report.json")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
