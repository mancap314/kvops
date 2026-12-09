#!/usr/bin/env python3
"""Unit & integration tests for multi-provider adapters (Gemini, Qwen, Anthropic) and MCP eval runner."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from mcp_client import KvopsMcpClient
from providers import AnthropicProvider, GeminiProvider, OpenAICompatProvider


def test_provider_schemas_and_parsers():
    with KvopsMcpClient("./kvops_mcp") as mcp:
        runtime_tools = [t for t in mcp.tools if t["name"] in ("get_telemetry", "apply_action", "step")]

    # 1. Google Gemini native REST format
    gem = GeminiProvider("gemini-2.5-flash", "sys", runtime_tools, api_key="test-key")
    gem.contents.append({"role": "user", "parts": [{"text": "start"}]})
    payload = gem.build_payload()
    assert payload["tools"][0]["functionDeclarations"][0]["name"] in ("get_telemetry", "apply_action", "step")
    for fn in payload["tools"][0]["functionDeclarations"]:
        for _, prop in fn["parameters"].get("properties", {}).items():
            assert "type" in prop, f"Gemini strict schema missing type in {fn['name']}"
    turn = gem.parse_response(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Disaggregating cluster"},
                            {
                                "functionCall": {
                                    "name": "apply_action",
                                    "args": {"action": "SET_ROUTER", "arg0": "DISAGGREGATED", "reason": "isolate TPOT"},
                                }
                            },
                        ],
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 512, "candidatesTokenCount": 48, "cachedContentTokenCount": 256},
        },
        123.4,
    )
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "apply_action"
    assert turn.tool_calls[0].arguments["arg0"] == "DISAGGREGATED"
    assert turn.input_tokens == 512 and turn.cached_tokens == 256

    # 2. Qwen (DashScope OpenAI-compatible) format
    qwen = OpenAICompatProvider("qwen", "qwen-plus", "sys", runtime_tools, api_key="test-key")
    assert "dashscope" in qwen.base_url
    qpayload = qwen.build_payload()
    assert qpayload["model"] == "qwen-plus"
    assert len(qpayload["tools"]) == 3
    qturn = qwen.parse_response(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "apply_action",
                                    "arguments": json.dumps({"action": "REBOOT_NODE", "arg0": "1", "reason": "Xid"}),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 400, "completion_tokens": 30},
        },
        95.0,
    )
    assert qturn.tool_calls[0].arguments["arg0"] == "1"

    # 3. Anthropic Messages format + rolling prefix-cache breakpoint immutability
    anth = AnthropicProvider("claude-sonnet-4-6", "sys", runtime_tools, api_key="test-key")
    anth.messages.append({"role": "user", "content": "turn 1 telemetry"})
    p1 = anth.build_payload()
    assert p1["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p1["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert p1["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    aturn = anth.parse_response(
        {
            "content": [
                {"type": "text", "text": "Checking telemetry"},
                {"type": "tool_use", "id": "tu_1", "name": "step", "input": {"ticks": 40}},
            ],
            "usage": {"input_tokens": 600, "output_tokens": 40, "cache_read_input_tokens": 300},
        },
        110.0,
    )
    assert aturn.tool_calls[0].name == "step"
    assert aturn.cached_tokens == 300

    anth.messages.append(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "{\"tick\":40}"}],
        }
    )
    p2 = anth.build_payload()
    # Prior user message stays immutable without extra cache_control; rolling breakpoint moves to latest user turn
    assert p2["messages"][0] == {"role": "user", "content": "turn 1 telemetry"}
    assert p2["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    anth.reset_history()
    assert anth.messages == []
    print("  [PASS] Provider payload, rolling prefix-cache breakpoint & stateless reset (Gemini, Qwen, Anthropic)")


def test_mcp_numeric_string_args():
    """Verify ./kvops_mcp accepts numeric strings (e.g. arg0='1', arg1='768') from strict-schema models."""
    with KvopsMcpClient("./kvops_mcp") as mcp:
        mcp.call_tool("start_episode", {"scenario": "steady_mixed", "seed": 42})
        res, is_err = mcp.call_tool(
            "apply_action",
            {"action": "SET_BATCH_CAP", "arg0": "0", "arg1": "768", "reason": "string numeric test"},
        )
        assert not is_err and res["applied"] is True
        assert res["telemetry"]["nodes"][0]["chunk_cap"] == 768
    print("  [PASS] MCP server accepts string-encoded numeric arguments (Gemini/strict JSON Schema)")


def test_adaptive_harness_e2e():
    with tempfile.TemporaryDirectory() as td:
        proc = subprocess.run(
            [
                sys.executable,
                "eval/run_agent.py",
                "--provider",
                "adaptive",
                "--scenario",
                "kv_oom_cascade",
                "--seed",
                "42",
                "--out-dir",
                td,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[VERIFIED]" in proc.stdout, proc.stdout
        meta = json.loads((Path(td) / "adaptive-v2" / "kv_oom_cascade_seed42.meta.json").read_text())
        assert meta["verified"] is True
        assert meta["metrics"]["score"] > 600.0, f"Expected adaptive-v2 > 600 on kv_oom_cascade, got {meta['metrics']['score']}"
        print(f"  [PASS] Adaptive MCP harness E2E verified (kv_oom_cascade score={meta['metrics']['score']:.1f})")


if __name__ == "__main__":
    print("Running KVOPS Multi-Provider Eval Harness Tests...")
    test_provider_schemas_and_parsers()
    test_mcp_numeric_string_args()
    test_adaptive_harness_e2e()
    print("All eval tests passed!")
