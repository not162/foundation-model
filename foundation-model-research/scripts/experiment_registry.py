"""Append-only experiment registry in NDJSON format."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def register_experiment(registry_path: Path, experiment: dict[str, Any]) -> None:
    registry_path = registry_path.resolve()
    required = (
        "experiment_id",
        "timestamp",
        "model_config",
        "dataset_version",
        "random_seed",
        "training_params",
        "hardware",
        "validation_metrics",
        "checkpoint_location",
    )
    missing = [key for key in required if key not in experiment]
    if missing:
        raise ValueError(f"experiment is missing required fields: {missing}")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8", newline="\n") as registry:
        registry.write(
            json.dumps(experiment, ensure_ascii=False, sort_keys=True) + "\n"
        )


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
