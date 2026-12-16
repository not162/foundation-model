"""Load and validate the repository's two-context research policy."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "research.yaml"
ALLOWED_CONTEXT_IDS = frozenset({"general", "indonesia"})


@lru_cache(maxsize=1)
def load_research_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("research.yaml must contain a YAML mapping")
    contexts = config.get("contexts")
    if not isinstance(contexts, dict):
        raise ValueError("research.yaml must define contexts")
    if set(contexts.get("allowed_ids", [])) != ALLOWED_CONTEXT_IDS:
        raise ValueError("only the general and indonesia context IDs are allowed")
    for context_id in ALLOWED_CONTEXT_IDS:
        context = contexts.get(context_id)
        if not isinstance(context, dict) or context.get("context_id") != context_id:
            raise ValueError(f"invalid configuration for context {context_id}")
        allowed_languages = context.get("allowed_languages")
        if allowed_languages != ["id"]:
            raise ValueError(
                f"context {context_id} must follow the configured Indonesian-only language policy"
            )
    return config


def validate_context_id(context_id: object) -> str:
    if not isinstance(context_id, str) or context_id not in ALLOWED_CONTEXT_IDS:
        raise ValueError(
            "context_id must be one of the configured values: general, indonesia"
        )
    return context_id


def context_language_policy(context_id: str) -> frozenset[str]:
    context_id = validate_context_id(context_id)
    config = load_research_config()
    return frozenset(config["contexts"][context_id]["allowed_languages"])
