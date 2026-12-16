"""Atomic checkpoint writing and SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(
    checkpoint_path: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.resolve()
    if checkpoint_path.suffix != ".pt":
        raise ValueError("checkpoint_path must end in .pt")
    if checkpoint_path.exists():
        raise FileExistsError(
            f"checkpoint already exists; refusing to overwrite: {checkpoint_path}"
        )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f".{checkpoint_path.stem}-staging-",
        dir=checkpoint_path.parent,
    ) as staging_name:
        staging = Path(staging_name)
        state_path = staging / checkpoint_path.name
        torch.save(state, state_path)
        digest = sha256_file(state_path)
        manifest = {
            "checkpoint": checkpoint_path.name,
            "sha256": digest,
            "size_bytes": state_path.stat().st_size,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "initialization": state.get("initialization", "unknown"),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(state_path, checkpoint_path)
        manifest_path = checkpoint_path.with_name(
            f"{checkpoint_path.stem}.manifest.json"
        )
        os.replace(staging / "manifest.json", manifest_path)

    return manifest


def verify_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    manifest_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}.manifest.json"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"checkpoint manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_digest = sha256_file(checkpoint_path)
    if actual_digest != manifest["sha256"]:
        raise RuntimeError(
            "checkpoint SHA-256 mismatch: "
            f"expected {manifest['sha256']}, actual {actual_digest}"
        )
    if checkpoint_path.stat().st_size != manifest["size_bytes"]:
        raise RuntimeError("checkpoint size mismatch")
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint payload must be a dictionary")
    return {
        "checkpoint": str(checkpoint_path),
        "verified": True,
        "manifest": manifest,
        "state_keys": sorted(state.keys()),
    }
