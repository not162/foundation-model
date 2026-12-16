#!/usr/bin/env python
"""Optional MCP search acquisition adapter; never used by model inference."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable


class MCPSearchUnavailable(RuntimeError):
    pass


class MCPSearchAdapter:
    def __init__(self, command: str | None = None, timeout_seconds: int = 30) -> None:
        if command is None:
            command = os.environ.get("MCP_SEARCH_COMMAND")
        if not command:
            raise MCPSearchUnavailable(
                "MCP_SEARCH_COMMAND is not configured; search remains disabled"
            )
        self.command = shlex.split(command, posix=os.name != "nt")
        self.timeout_seconds = timeout_seconds

    def _rpc(self, process: subprocess.Popen[str], request_id: int, method: str, params: dict) -> dict:
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
        }
        if process.stdin is None or process.stdout is None:
            raise MCPSearchUnavailable("MCP process has no stdio")
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()
        while True:
            line = process.stdout.readline()
            if not line:
                raise MCPSearchUnavailable("MCP process closed before responding")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") == request_id:
                if "error" in message:
                    raise MCPSearchUnavailable(str(message["error"]))
                return message.get("result", {})

    def search(self, query: str, limit: int = 10) -> dict:
        if not query.strip():
            raise ValueError("query must be non-empty")
        if limit < 1 or limit > 50:
            raise ValueError("limit must be between 1 and 50")
        process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            initialized = self._rpc(
                process,
                1,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "foundation-model-data-acquisition",
                        "version": "1.0",
                    },
                },
            )
            process.stdin.write(
                json.dumps({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                }) + "\n"
            )
            process.stdin.flush()
            tools = self._rpc(process, 2, "tools/list", {})
            candidates = []
            for tool in tools.get("tools", []):
                name = str(tool.get("name", "")).lower()
                if any(token in name for token in ("search", "query", "web")):
                    candidates.append(tool)
            if not candidates:
                raise MCPSearchUnavailable("MCP server exposes no search tool")
            tool_name = candidates[0]["name"]
            result = self._rpc(
                process,
                3,
                "tools/call",
                {
                    "name": tool_name,
                    "arguments": {
                        "query": query,
                        "limit": limit,
                    },
                },
            )
            return {
                "initialized": initialized,
                "tool": tool_name,
                "query": query,
                "result": result,
                "usage": "data_acquisition_only",
            }
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = MCPSearchAdapter().search(args.query, args.limit)
    except (MCPSearchUnavailable, ValueError) as error:
        print(f"MCP search disabled or failed: {error}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
