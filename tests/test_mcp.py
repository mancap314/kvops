#!/usr/bin/env python3
"""End-to-end MCP JSON-RPC 2.0 protocol & deterministic replay verification test."""

import json
import os
import subprocess
import tempfile


def rpc(proc, req_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"EOF waiting for response to {method}"
    resp = json.loads(line)
    assert resp.get("id") == req_id, f"ID mismatch: {resp}"
    assert "error" not in resp, f"Unexpected RPC error: {resp}"
    return resp["result"]


def call_tool(proc, req_id, name, arguments=None):
    res = rpc(
        proc,
        req_id,
        "tools/call",
        {"name": name, "arguments": arguments or {}},
    )
    assert not res.get("isError"), f"Tool {name} returned error: {res}"
    return json.loads(res["content"][0]["text"])


def main():
    print("Running KVOPS MCP JSON-RPC & Deterministic Replay E2E Tests...")
    with tempfile.TemporaryDirectory() as td:
        replay_path = os.path.join(td, "xid_test.jsonl")
        proc = subprocess.Popen(
            ["./kvops_mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # 1. MCP Handshake
        init = rpc(proc, 1, "initialize", {"protocolVersion": "2024-11-05"})
        assert init["serverInfo"]["name"] == "kvops-mcp"
        # Notification (must produce no response)
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        # 2. List tools & scenarios
        tools = rpc(proc, 2, "tools/list")["tools"]
        tool_names = {t["name"] for t in tools}
        assert tool_names == {"list_scenarios", "start_episode", "get_telemetry", "apply_action", "step"}
        scenarios = call_tool(proc, 3, "list_scenarios")["scenarios"]
        assert len(scenarios) == 6

        # 3. Run full xid_node_death episode via MCP with string enum args
        tel = call_tool(
            proc,
            4,
            "start_episode",
            {
                "scenario": "xid_node_death",
                "seed": 42,
                "agent_name": "mcp-e2e-bot",
                "replay_path": replay_path,
            },
        )
        assert tel["scenario"] == "xid_node_death"

        req_id = 10
        act = call_tool(
            proc,
            req_id,
            "apply_action",
            {
                "action": "SET_ROUTER",
                "arg0": "PREFIX_AWARE",
                "reason": "Route shared prefixes to warm GPUs",
            },
        )
        assert act["applied"] is True
        req_id += 1

        rebooted = False
        while not tel["done"]:
            tel = call_tool(proc, req_id, "step", {"ticks": 20})
            req_id += 1
            for node in tel["nodes"]:
                if node["state"] == "CRASHED":
                    res = call_tool(
                        proc,
                        req_id,
                        "apply_action",
                        {
                            "action": "REBOOT_NODE",
                            "arg0": node["id"],
                            "reason": f"Recover crashed GPU {node['id']}",
                        },
                    )
                    assert res["applied"] is True
                    rebooted = True
                    req_id += 1

        assert rebooted, "Expected GPU 1 Xid crash to be detected and rebooted via MCP"
        mcp_score = tel["metrics"]["score"]
        assert mcp_score > 700.0, f"Expected strong score after MCP recovery, got {mcp_score}"

        proc.stdin.close()
        proc.wait(timeout=5)
        assert proc.returncode == 0

        # 4. Verify replay file reproduces exact deterministic score via ./kvops replay
        assert os.path.exists(replay_path)
        size_bytes = os.path.getsize(replay_path)
        check = subprocess.run(
            ["./kvops", "replay", replay_path],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[VERIFIED]" in check.stdout, check.stdout
        print(f"  [PASS] MCP handshake, 5 tools, Xid recovery (score={mcp_score:.1f})")
        print(f"  [PASS] Deterministic JSONL replay verified ({size_bytes} bytes)")


if __name__ == "__main__":
    main()
