"""Zero-dependency multi-provider LLM adapters + adaptive SRE baseline.

Supported providers:
  - gemini     : Google Gemini native REST API (GEMINI_API_KEY)
  - qwen       : Alibaba Cloud DashScope OpenAI-compatible API (DASHSCOPE_API_KEY)
  - openai     : OpenAI Chat Completions API (OPENAI_API_KEY)
  - openrouter : OpenRouter Chat Completions API (OPENROUTER_API_KEY)
  - local      : Local llama.cpp / vLLM / Ollama OpenAI-compatible server
  - anthropic  : Anthropic Messages API (ANTHROPIC_API_KEY)
  - adaptive   : Built-in algorithmic SRE operator (runs via ./kvops_mcp, no API key)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LlmTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    raw_assistant_msg: Any = None


import re


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float = 120.0,
    max_retries: int = 5,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw), (time.perf_counter() - t0) * 1000.0
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 503) and attempt < max_retries:
                wait_s = min(60.0, 5.0 * (2**attempt))
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.isdigit():
                    wait_s = max(wait_s, float(ra))
                m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", detail, re.IGNORECASE)
                if m:
                    wait_s = float(m.group(1)) + 1.5
                print(f"    [rate-limit HTTP {e.code}] waiting {wait_s:.1f}s before retry {attempt + 1}/{max_retries}...", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {detail[:600]}") from e
    raise RuntimeError(f"Exhausted retries posting to {url}")


def _normalize_schema_for_strict_provider(schema: dict[str, Any]) -> dict[str, Any]:
    """Ensure every property has an explicit JSON Schema type (required by Gemini)."""
    out = dict(schema)
    if "properties" in out and isinstance(out["properties"], dict):
        props = {}
        for k, v in out["properties"].items():
            pv = dict(v)
            if "type" not in pv:
                pv["type"] = "string"
            props[k] = pv
        out["properties"] = props
    return out


class BaseProvider:
    """Common conversation interface across all LLM providers."""

    def __init__(self, model: str, system_prompt: str, mcp_tools: list[dict[str, Any]]) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.mcp_tools = mcp_tools

    def send_user(self, content: str) -> LlmTurn:
        raise NotImplementedError

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> LlmTurn:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# OpenAI-Compatible Provider (OpenAI, Qwen DashScope, OpenRouter, Local)
# ---------------------------------------------------------------------------

OPENAI_PRESETS: dict[str, tuple[str, str | None, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "grok": ("https://api.x.ai/v1", "XAI_API_KEY", "grok-4.7"),
    "qwen": (
        os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
        "DASHSCOPE_API_KEY",
        "qwen-plus",
    ),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "qwen/qwen3-coder"),
    "local": ("http://127.0.0.1:8080/v1", None, "local-model"),
}


class OpenAICompatProvider(BaseProvider):
    def __init__(
        self,
        provider_name: str,
        model: str | None,
        system_prompt: str,
        mcp_tools: list[dict[str, Any]],
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        preset_url, env_var, default_model = OPENAI_PRESETS[provider_name]
        super().__init__(model or default_model, system_prompt, mcp_tools)
        self.provider_name = provider_name
        self.base_url = (base_url or preset_url).rstrip("/")
        if api_key:
            self.api_key = api_key
        elif provider_name == "grok":
            self.api_key = os.environ.get("XAI_GROK_KEY") or os.environ.get("XAI_API_KEY", "")
        else:
            self.api_key = os.environ.get(env_var, "") if env_var else "local-no-key"
        if env_var and not self.api_key:
            raise RuntimeError(f"Missing API key: set {env_var} environment variable")

        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self.tool_defs = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": _normalize_schema_for_strict_provider(t.get("inputSchema", {"type": "object", "properties": {}})),
                },
            }
            for t in mcp_tools
        ]

    def _compact_old_telemetry(self) -> None:
        if len(self.messages) <= 8:
            return
        for msg in self.messages[1:-5]:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > 350:
                try:
                    d = json.loads(msg["content"])
                    tel = d.get("telemetry", d)
                    m = tel.get("metrics", {})
                    msg["content"] = json.dumps(
                        {
                            "compacted": True,
                            "tick": tel.get("tick"),
                            "score": m.get("score"),
                            "slo_pct": m.get("slo_pct"),
                            "preemptions": m.get("preemptions"),
                            "applied": d.get("applied"),
                        }
                    )
                except Exception:
                    pass

    def build_payload(self) -> dict[str, Any]:
        self._compact_old_telemetry()
        return {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tool_defs,
            "tool_choice": "auto",
            "temperature": 0.2,
        }

    def parse_response(self, data: dict[str, Any], latency_ms: float) -> LlmTurn:
        choice = data["choices"][0]["message"]
        self.messages.append(choice)
        calls: list[ToolCall] = []
        for tc in choice.get("tool_calls") or []:
            fn = tc["function"]
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            calls.append(ToolCall(call_id=tc["id"], name=fn["name"], arguments=args or {}))

        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return LlmTurn(
            text=choice.get("content") or "",
            tool_calls=calls,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            cached_tokens=int(prompt_details.get("cached_tokens", 0)),
            latency_ms=latency_ms,
            raw_assistant_msg=choice,
        )

    def _call(self) -> LlmTurn:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/mancap314/kvops"
            headers["X-Title"] = "kvops"
        data, ms = _http_post_json(f"{self.base_url}/chat/completions", headers, self.build_payload())
        return self.parse_response(data, ms)

    def send_user(self, content: str) -> LlmTurn:
        self.messages.append({"role": "user", "content": content})
        return self._call()

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> LlmTurn:
        for tc, payload in results:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.call_id,
                    "content": json.dumps(payload),
                }
            )
        return self._call()


# ---------------------------------------------------------------------------
# Google Gemini Native REST Provider (GEMINI_API_KEY)
# ---------------------------------------------------------------------------


class GeminiProvider(BaseProvider):
    def __init__(
        self,
        model: str | None,
        system_prompt: str,
        mcp_tools: list[dict[str, Any]],
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(model or "gemini-2.5-flash", system_prompt, mcp_tools)
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing API key: set GEMINI_API_KEY environment variable")

        self.contents: list[dict[str, Any]] = []
        self.function_declarations = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": _normalize_schema_for_strict_provider(
                    t.get("inputSchema", {"type": "object", "properties": {}})
                ),
            }
            for t in mcp_tools
        ]

    def build_payload(self) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "contents": self.contents,
            "tools": [{"functionDeclarations": self.function_declarations}],
            "generationConfig": {"temperature": 0.2},
        }

    def parse_response(self, data: dict[str, Any], latency_ms: float) -> LlmTurn:
        cand = data["candidates"][0]
        content = cand.get("content", {"role": "model", "parts": []})
        self.contents.append(content)

        texts: list[str] = []
        calls: list[ToolCall] = []
        for idx, part in enumerate(content.get("parts") or []):
            if "text" in part:
                texts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        call_id=f"gemini_{len(self.contents)}_{idx}",
                        name=fc["name"],
                        arguments=fc.get("args") or {},
                    )
                )

        usage = data.get("usageMetadata") or {}
        return LlmTurn(
            text="\n".join(texts),
            tool_calls=calls,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            cached_tokens=int(usage.get("cachedContentTokenCount", 0)),
            latency_ms=latency_ms,
            raw_assistant_msg=content,
        )

    def _call(self) -> LlmTurn:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        data, ms = _http_post_json(url, headers, self.build_payload())
        return self.parse_response(data, ms)

    def send_user(self, content: str) -> LlmTurn:
        self.contents.append({"role": "user", "parts": [{"text": content}]})
        return self._call()

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> LlmTurn:
        parts = [
            {
                "functionResponse": {
                    "name": tc.name,
                    "response": {"result": payload},
                }
            }
            for tc, payload in results
        ]
        self.contents.append({"role": "user", "parts": parts})
        return self._call()


# ---------------------------------------------------------------------------
# Anthropic Messages API Provider (ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------


class AnthropicProvider(BaseProvider):
    def __init__(
        self,
        model: str | None,
        system_prompt: str,
        mcp_tools: list[dict[str, Any]],
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(model or "claude-sonnet-4-20250514", system_prompt, mcp_tools)
        self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Missing API key: set ANTHROPIC_API_KEY environment variable")

        self.messages: list[dict[str, Any]] = []
        self.tool_defs = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": _normalize_schema_for_strict_provider(
                    t.get("inputSchema", {"type": "object", "properties": {}})
                ),
            }
            for t in mcp_tools
        ]
        if self.tool_defs:
            self.tool_defs[-1]["cache_control"] = {"type": "ephemeral"}

    def _compact_old_telemetry(self) -> None:
        """Keep the last 4 messages verbatim; summarize older bulky telemetry tool_results."""
        if len(self.messages) <= 6:
            return
        for msg in self.messages[:-4]:
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for block in msg["content"]:
                if block.get("type") == "tool_result" and isinstance(block.get("content"), str) and len(block["content"]) > 350:
                    try:
                        d = json.loads(block["content"])
                        tel = d.get("telemetry", d)
                        m = tel.get("metrics", {})
                        block["content"] = json.dumps(
                            {
                                "compacted": True,
                                "tick": tel.get("tick"),
                                "score": m.get("score"),
                                "slo_pct": m.get("slo_pct"),
                                "preemptions": m.get("preemptions"),
                                "applied": d.get("applied"),
                            }
                        )
                    except Exception:
                        pass

    def build_payload(self) -> dict[str, Any]:
        self._compact_old_telemetry()
        return {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.2,
            "system": [{"type": "text", "text": self.system_prompt, "cache_control": {"type": "ephemeral"}}],
            "tools": self.tool_defs,
            "messages": self.messages,
        }

    def parse_response(self, data: dict[str, Any], latency_ms: float) -> LlmTurn:
        blocks = data.get("content") or []
        self.messages.append({"role": "assistant", "content": blocks})

        texts: list[str] = []
        calls: list[ToolCall] = []
        for b in blocks:
            if b.get("type") == "text":
                texts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        call_id=b["id"],
                        name=b["name"],
                        arguments=b.get("input") or {},
                    )
                )

        usage = data.get("usage") or {}
        return LlmTurn(
            text="\n".join(texts),
            tool_calls=calls,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
            latency_ms=latency_ms,
            raw_assistant_msg=blocks,
        )

    def _call(self) -> LlmTurn:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "anthropic-version": "2023-06-01",
        }
        data, ms = _http_post_json(f"{self.base_url}/messages", headers, self.build_payload())
        return self.parse_response(data, ms)

    def send_user(self, content: str) -> LlmTurn:
        self.messages.append({"role": "user", "content": content})
        return self._call()

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> LlmTurn:
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": tc.call_id,
                "content": json.dumps(payload),
            }
            for tc, payload in results
        ]
        self.messages.append({"role": "user", "content": blocks})
        return self._call()


# ---------------------------------------------------------------------------
# Adaptive-v2 Algorithmic SRE Operator (drives ./kvops_mcp directly!)
# ---------------------------------------------------------------------------


def decide_adaptive_actions(tel: dict[str, Any]) -> list[dict[str, Any]]:
    """Smart reactive SRE controller operating purely from MCP telemetry."""
    actions: list[dict[str, Any]] = []
    tick = int(tel["tick"])
    nodes = tel["nodes"]
    m = tel["metrics"]
    router = tel["router"]
    shed = tel["shed_policy"]
    n_nodes = len(nodes)

    # 1. Immediate crash recovery has top priority
    crashed = [n for n in nodes if n["state"] == "CRASHED"]
    for n in crashed:
        actions.append(
            {
                "action": "REBOOT_NODE",
                "arg0": n["id"],
                "reason": f"GPU {n['id']} Xid crash detected -> immediate reboot",
            }
        )

    # 2. Initial topology optimization at tick 0 based on VRAM budget & cluster size
    if tick == 0:
        total_blocks_per_gpu = nodes[0]["kv_total"] if nodes else 256
        # Disaggregate P/D on 4+ GPU clusters: 1 PREFILL on 4 GPUs (2 on 6+ GPUs)
        prefill_count = 2 if n_nodes >= 6 else 1
        actions.append(
            {
                "action": "SET_ROUTER",
                "arg0": "DISAGGREGATED",
                "reason": "Disaggregate prefill/decode pools to isolate interactive TPOT",
            }
        )
        for n in nodes:
            role = "PREFILL" if n["id"] < prefill_count else "DECODE"
            actions.append(
                {
                    "action": "SET_NODE_ROLE",
                    "arg0": n["id"],
                    "arg1": role,
                    "reason": f"Assign GPU {n['id']} -> {role} pool",
                }
            )
        # If VRAM is very tight (< 140 blocks/GPU), preemptively shed P2 batch traffic
        if total_blocks_per_gpu <= 140:
            actions.append(
                {
                    "action": "SET_LOAD_SHED",
                    "arg0": "SHED_P2",
                    "reason": f"Tight VRAM ({total_blocks_per_gpu} blk/GPU) -> proactively shed P2 batch",
                }
            )
        return actions

    # 3. Dynamic P/D rebalancing when a PREFILL node dies/reboots or queues back up
    healthy_prefills = [n for n in nodes if n["role"] == "PREFILL" and n["state"] in ("HEALTHY", "THROTTLED")]
    healthy_decodes = [n for n in nodes if n["role"] == "DECODE" and n["state"] in ("HEALTHY", "THROTTLED")]
    prefill_q = sum(n["prefill_reqs"] for n in nodes)

    if router == "DISAGGREGATED":
        # Never allow 0 healthy prefill nodes (promote healthiest decode temporarily)
        if len(healthy_prefills) == 0 and len(healthy_decodes) >= 2:
            cand = min(healthy_decodes, key=lambda n: n["kv_active"])
            actions.append(
                {
                    "action": "SET_NODE_ROLE",
                    "arg0": cand["id"],
                    "arg1": "PREFILL",
                    "reason": "All PREFILL GPUs down -> temporarily promote decode GPU to PREFILL",
                }
            )
        # If prefill queue backs up heavily and decode headroom is plentiful, expand prefill pool
        elif prefill_q >= 8 and len(healthy_prefills) == 1 and len(healthy_decodes) >= 3:
            cand = min(healthy_decodes, key=lambda n: n["kv_active"])
            actions.append(
                {
                    "action": "SET_NODE_ROLE",
                    "arg0": cand["id"],
                    "arg1": "PREFILL",
                    "reason": f"Prefill queue spike ({prefill_q} reqs) -> expand PREFILL pool",
                }
            )
        # Restore balanced pool once extra prefill nodes are idle
        elif prefill_q <= 1 and len(healthy_prefills) >= 2 and n_nodes <= 4:
            cand = max(healthy_prefills, key=lambda n: n["id"])
            actions.append(
                {
                    "action": "SET_NODE_ROLE",
                    "arg0": cand["id"],
                    "arg1": "DECODE",
                    "reason": "Prefill spike subsided -> return extra GPU to DECODE pool",
                }
            )

    # 4. VRAM pressure & OOM protection: proactive P2 shedding + decode KV migration
    decode_nodes = [n for n in nodes if n["role"] != "PREFILL" and n["state"] in ("HEALTHY", "THROTTLED")]
    if decode_nodes:
        avg_active_ratio = sum(n["kv_active"] / max(1, n["kv_total"]) for n in decode_nodes) / len(decode_nodes)
        max_node = max(decode_nodes, key=lambda n: n["kv_active"] / max(1, n["kv_total"]))
        min_node = min(decode_nodes, key=lambda n: n["kv_active"] / max(1, n["kv_total"]))
        max_r = max_node["kv_active"] / max(1, max_node["kv_total"])
        min_r = min_node["kv_active"] / max(1, min_node["kv_total"])

        if (avg_active_ratio > 0.62 or max_r > 0.78 or m["preemptions"] > 0) and shed == "NONE":
            actions.append(
                {
                    "action": "SET_LOAD_SHED",
                    "arg0": "SHED_P2",
                    "reason": f"Decode KV pressure high (max {max_r*100:.0f}%) -> shed P2 batch load",
                }
            )
        elif avg_active_ratio < 0.35 and max_r < 0.50 and shed == "SHED_P2" and m["preemptions"] == 0:
            actions.append(
                {
                    "action": "SET_LOAD_SHED",
                    "arg0": "NONE",
                    "reason": f"Decode KV headroom healthy (avg {avg_active_ratio*100:.0f}%) -> restore P2",
                }
            )

        if max_node["id"] != min_node["id"] and max_r > 0.72 and min_r < 0.45:
            actions.append(
                {
                    "action": "MIGRATE_HEAVIEST",
                    "arg0": max_node["id"],
                    "arg1": min_node["id"],
                    "reason": f"Rebalance KV GPU {max_node['id']} ({max_r*100:.0f}%) -> GPU {min_node['id']} ({min_r*100:.0f}%)",
                }
            )

    return actions
