"""Zero-dependency stdio JSON-RPC 2.0 MCP client for ./kvops_mcp."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class KvopsMcpClient:
    """Drives the compiled C11 ./kvops_mcp binary over stdin/stdout JSON-RPC."""

    def __init__(self, binary_path: str | Path = "./kvops_mcp") -> None:
        self.binary_path = str(binary_path)
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self.tools: list[dict[str, Any]] = []

    def __enter__(self) -> "KvopsMcpClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        self._proc = subprocess.Popen(
            [self.binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        init = self._rpc("initialize", {"protocolVersion": "2024-11-05"})
        if init.get("serverInfo", {}).get("name") != "kvops-mcp":
            raise RuntimeError(f"Unexpected MCP server info: {init}")
        self._notify("notifications/initialized")
        self.tools = self._rpc("tools/list").get("tools", [])

    def close(self) -> None:
        if not self._proc:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)
        finally:
            self._proc = None

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc and self._proc.stdin
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._req_id += 1
        req_id = self._req_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"EOF from kvops_mcp on {method}: {stderr}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"MCP RPC error on {method}: {resp['error']}")
        return resp["result"]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
        """Invoke an MCP tool; returns (parsed_json_payload, is_error)."""
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        text = res["content"][0]["text"]
        return json.loads(text), bool(res.get("isError", False))
