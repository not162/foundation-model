#!/usr/bin/env python
"""Collect a lightweight, local environment and raw-data inventory."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .context_policy import load_research_config

CONTEXT_IDS = ("general", "indonesia")


def _windows_memory() -> dict[str, int]:
    from ctypes import wintypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    global_memory_status = kernel32.GlobalMemoryStatusEx
    global_memory_status.argtypes = [ctypes.POINTER(MemoryStatusEx)]
    global_memory_status.restype = wintypes.BOOL
    if not global_memory_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "total_bytes": status.ullTotalPhys,
        "available_bytes": status.ullAvailPhys,
    }


def _proc_memory() -> dict[str, int]:
    values: dict[str, int] = {}
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            key, value = line.split(":", maxsplit=1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(value.strip().split()[0]) * 1024
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise RuntimeError("/proc/meminfo is missing required memory fields")
    return {
        "total_bytes": values["MemTotal"],
        "available_bytes": values["MemAvailable"],
    }


def memory_info() -> dict[str, int]:
    if os.name == "nt":
        return _windows_memory()
    if sys.platform.startswith("linux") and Path("/proc/meminfo").is_file():
        return _proc_memory()
    raise NotImplementedError(
        f"Memory profiling is not implemented for {platform.system()}"
    )


def data_inventory(data_root: Path) -> dict[str, dict[str, int]]:
    inventory: dict[str, dict[str, int]] = {}
    for context_id in CONTEXT_IDS:
        roots = (
            data_root / "raw" / context_id,
            data_root.parent / "datasets" / context_id,
        )
        file_count = 0
        total_bytes = 0
        for context_root in roots:
            if context_root.is_dir():
                for path in context_root.rglob("*"):
                    if path.is_file():
                        file_count += 1
                        total_bytes += path.stat().st_size
        inventory[context_id] = {
            "file_count": file_count,
            "total_bytes": total_bytes,
        }
    return inventory


def gpu_info() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"status": "not_detected", "devices": []}
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "probe_failed",
            "error": "nvidia-smi timed out after 3 seconds",
            "devices": [],
        }
    if result.returncode != 0:
        return {
            "status": "probe_failed",
            "error": result.stderr.strip() or f"exit code {result.returncode}",
            "devices": [],
        }
    devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return {
        "status": "detected" if devices else "not_detected",
        "devices": devices,
    }


def build_profile(project_root: Path) -> dict[str, Any]:
    memory = memory_info()
    disk = shutil.disk_usage(project_root)
    available_gib = memory["available_bytes"] / (1024**3)
    resource_config = load_research_config()["training"]
    minimum_free_memory_gib = resource_config["minimum_free_memory_gib"]
    maximum_ram_fraction = resource_config["maximum_ram_fraction"]
    return {
        "profiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "cpu": {"logical_cpu_count": os.cpu_count()},
        "memory": memory,
        "memory_limits": {
            "minimum_free_memory_gib": minimum_free_memory_gib,
            "maximum_process_ram_fraction": maximum_ram_fraction,
        },
        "disk": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "optional_runtime": {
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "gpu": gpu_info(),
            "torch_runtime_imported": False,
        },
        "data_inventory": data_inventory(project_root / "data"),
        "training_resource_gate": {
            "minimum_free_memory_gib": minimum_free_memory_gib,
            "maximum_process_ram_fraction": maximum_ram_fraction,
            "available_memory_gib": round(available_gib, 3),
            "passed": available_gib >= minimum_free_memory_gib,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing data/ and reports/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path; omitted means print to stdout.",
    )
    args = parser.parse_args()

    profile = build_profile(args.project_root.resolve())
    rendered = json.dumps(profile, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Environment profile written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
