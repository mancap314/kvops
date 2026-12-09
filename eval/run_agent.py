#!/usr/bin/env python3
"""Multi-provider MCP Agent Evaluation Harness for kvops.

Examples:
  # Run the built-in adaptive algorithmic baseline across all 6 scenarios:
  python3 eval/run_agent.py --provider adaptive --scenario all

  # Run Google Gemini against full_chaos:
  GEMINI_API_KEY=... python3 eval/run_agent.py --provider gemini --model gemini-2.5-flash --scenario full_chaos

  # Run Qwen via DashScope:
  DASHSCOPE_API_KEY=... python3 eval/run_agent.py --provider qwen --model qwen-plus --scenario all

  # Run a local Qwen model served by llama-server / vLLM:
  python3 eval/run_agent.py --provider local --base-url http://127.0.0.1:8080/v1 --model qwen3 --scenario all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allow running from repo root or eval/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp_client import KvopsMcpClient
from providers import (
    AnthropicProvider,
    BaseProvider,
    GeminiProvider,
    OpenAICompatProvider,
    decide_adaptive_actions,
)

ALL_SCENARIOS = [
    "steady_mixed",
    "agent_burst",
    "pd_interference",
    "kv_oom_cascade",
    "xid_node_death",
    "full_chaos",
]

SYSTEM_PROMPT = """You are an elite Staff AI Infrastructure SRE operating a live LLM inference GPU cluster in `kvops`.

## Serving Physics & Rules
- Each tick = 50ms. Your goal is to maximize the composite score (0-1000):
  65% SLO compliance (TTFT & TPOT), 20% output throughput, 10% prefix-cache hit rate, 5% stability (zero OOM preemptions/timeouts).
- Workloads:
  - P0 CHAT: tight SLOs (TTFT <= 400ms, TPOT <= 55ms). Protect at all costs.
  - P1 AGENT: long 4K-14K prompts sharing 4 repo prefixes (TTFT <= 1200ms). Needs prefix-cache affinity!
  - P2 BATCH: huge unique prompts (TTFT <= 4000ms). Safe to shed (`SHED_P2`) when VRAM pressure spikes.
- Key Serving Mechanics:
  - On HYBRID GPUs, heavy prefill chunks stall co-located decode requests and spike TPOT.
  - Switching router to `DISAGGREGATED` and assigning 1-2 GPUs as `PREFILL` and the rest as `DECODE` eliminates prefill-decode interference cleanly.
  - When a GPU shows `state: "CRASHED"` (Xid fault), call `apply_action(action="REBOOT_NODE", arg0=<gpu_id>)` immediately — it will NOT self-recover!
  - When decode GPUs exceed ~75% active KV blocks or OOM preemptions rise, shed P2 (`SET_LOAD_SHED` -> `SHED_P2`) and/or `MIGRATE_HEAVIEST` from hot GPUs to cool GPUs.
  - Never leave 0 healthy PREFILL GPUs when router is DISAGGREGATED.

## Operating Protocol
1. Inspect the initial telemetry carefully.
2. Call `apply_action` (with a concise `reason`) for every configuration change you want right now. You may call multiple `apply_action` tools in one turn.
3. Call `step` (typically `ticks: 40` to `80`, i.e., 2-4 seconds of cluster time) to observe the effect and advance the episode until `done: true`.
4. Stop once `done: true` and briefly summarize your final outcome.
"""


CONCISE_DIRECTIVE = (
    "\n## Token Efficiency (Strict)\n"
    "- Respond with tool calls ONLY. Emit ZERO prose, ZERO markdown tables, and ZERO bullet summaries.\n"
    "- Put your brief 1-line rationale inside each `apply_action`'s `reason` field.\n"
    "- Always batch all needed `apply_action` calls AND a `step` call in the SAME turn.\n"
)


def sanitize_slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_") or "agent"


def build_provider(
    provider_name: str,
    model: str | None,
    mcp_tools: list[dict[str, Any]],
    base_url: str | None,
    concise: bool = False,
) -> BaseProvider:
    # Only expose runtime control tools to the LLM (harness already starts the episode)
    runtime_tools = [t for t in mcp_tools if t["name"] in ("get_telemetry", "apply_action", "step")]
    sys_prompt = SYSTEM_PROMPT + (CONCISE_DIRECTIVE if concise else "")
    if provider_name == "gemini-native":
        return GeminiProvider(model, sys_prompt, runtime_tools, base_url=base_url)
    if provider_name == "anthropic":
        return AnthropicProvider(model, sys_prompt, runtime_tools, base_url=base_url)
    if provider_name in ("openai", "gemini", "grok", "qwen", "openrouter", "local"):
        return OpenAICompatProvider(provider_name, model, sys_prompt, runtime_tools, base_url=base_url)
    raise ValueError(f"Unsupported provider: {provider_name}")


def verify_replay(kvops_bin: str, replay_path: Path) -> bool:
    proc = subprocess.run(
        [kvops_bin, "replay", str(replay_path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and "[VERIFIED]" in proc.stdout


def run_adaptive_episode(
    mcp: KvopsMcpClient,
    scenario: str,
    seed: int,
    agent_label: str,
    replay_path: Path,
    step_ticks: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tel, is_err = mcp.call_tool(
        "start_episode",
        {
            "scenario": scenario,
            "seed": seed,
            "agent_name": agent_label,
            "replay_path": str(replay_path),
        },
    )
    if is_err:
        raise RuntimeError(f"start_episode failed: {tel}")

    tool_calls = 0
    while not tel["done"]:
        planned = decide_adaptive_actions(tel)
        for act in planned:
            mcp.call_tool("apply_action", act)
            tool_calls += 1
        tel, _ = mcp.call_tool("step", {"ticks": step_ticks})
        tool_calls += 1

    wall_s = time.perf_counter() - t0
    return {
        "scenario": scenario,
        "seed": seed,
        "provider": "adaptive",
        "model": agent_label,
        "agent": agent_label,
        "replay_path": str(replay_path),
        "metrics": tel["metrics"],
        "llm_turns": 0,
        "tool_calls": tool_calls,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "wall_time_s": round(wall_s, 3),
    }


def format_stateless_prompt(
    scenario: str,
    seed: int,
    step_ticks: int,
    tel: dict[str, Any],
    action_log: list[str],
) -> str:
    recent = "\n".join(action_log[-10:]) if action_log else "(none yet)"
    return (
        f"Scenario={scenario}, seed={seed}, default step={step_ticks} ticks ({step_ticks * 0.05:.1f}s).\n"
        f"Recent actions taken:\n{recent}\n\n"
        f"Current telemetry:\n{json.dumps(tel)}\n\n"
        f"Call any needed apply_action tools and step(ticks={step_ticks})."
    )


def run_llm_episode(
    mcp: KvopsMcpClient,
    provider_name: str,
    model: str | None,
    base_url: str | None,
    scenario: str,
    seed: int,
    agent_label: str,
    replay_path: Path,
    step_ticks: int,
    max_turns: int,
    verbose: bool,
    stateless: bool = False,
    concise: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tel, is_err = mcp.call_tool(
        "start_episode",
        {
            "scenario": scenario,
            "seed": seed,
            "agent_name": agent_label,
            "replay_path": str(replay_path),
        },
    )
    if is_err:
        raise RuntimeError(f"start_episode failed: {tel}")

    provider = build_provider(provider_name, model, mcp.tools, base_url=base_url, concise=(concise or stateless))
    action_log: list[str] = []

    init_prompt = (
        format_stateless_prompt(scenario, seed, step_ticks, tel, action_log)
        if stateless
        else (
            f"Episode started: scenario={scenario}, seed={seed}, default step={step_ticks} ticks "
            f"({step_ticks * 0.05:.1f}s).\n"
            f"Initial cluster telemetry:\n{json.dumps(tel)}\n\n"
            "Apply your initial cluster configuration using apply_action, then call step to advance."
        )
    )

    total_in = 0
    total_out = 0
    total_cached = 0
    llm_turns = 0
    tool_calls = 0

    turn = provider.send_user(init_prompt)
    while not tel["done"] and llm_turns < max_turns:
        llm_turns += 1
        total_in += turn.input_tokens
        total_out += turn.output_tokens
        total_cached += turn.cached_tokens

        if verbose and turn.text.strip():
            print(f"  [turn {llm_turns} | t={tel['elapsed_s']:.1f}s] {turn.text.strip()[:140]}")

        if not turn.tool_calls:
            if stateless:
                tel, _ = mcp.call_tool("step", {"ticks": step_ticks})
                tool_calls += 1
                if tel["done"]:
                    break
                provider.reset_history()
                turn = provider.send_user(format_stateless_prompt(scenario, seed, step_ticks, tel, action_log))
            else:
                turn = provider.send_user(
                    f"Simulation is still at t={tel['elapsed_s']:.1f}s / {tel['max_ticks']*0.05:.1f}s. "
                    f"Call `apply_action` if needed and call `step(ticks={step_ticks})` to advance."
                )
            continue

        results = []
        stepped_this_turn = False
        for tc in turn.tool_calls:
            payload, _ = mcp.call_tool(tc.name, tc.arguments)
            tool_calls += 1
            results.append((tc, payload))
            if tc.name == "step":
                tel = payload
                stepped_this_turn = True
            elif tc.name == "apply_action" and "telemetry" in payload:
                tel = payload["telemetry"]
                action_log.append(
                    f"[t={tel['elapsed_s']:.1f}s] {tc.arguments.get('action')}("
                    f"{tc.arguments.get('arg0')},{tc.arguments.get('arg1')}) "
                    f"ok={payload.get('applied')}"
                )
                if verbose:
                    print(
                        f"    -> {tc.arguments.get('action')}({tc.arguments.get('arg0')}, "
                        f"{tc.arguments.get('arg1')}) ok={payload.get('applied')} "
                        f"| {tc.arguments.get('reason', '')}"
                    )

        if tel["done"]:
            break

        if stateless:
            if not stepped_this_turn:
                tel, _ = mcp.call_tool("step", {"ticks": step_ticks})
                tool_calls += 1
                if tel["done"]:
                    break
            provider.reset_history()
            turn = provider.send_user(format_stateless_prompt(scenario, seed, step_ticks, tel, action_log))
        else:
            turn = provider.send_tool_results(results)

    # Auto-finish any remaining ticks if max_turns was reached so replay is complete
    if not tel["done"]:
        remaining = max(1, int(tel["max_ticks"]) - int(tel["tick"]))
        while not tel["done"] and remaining > 0:
            chunk = min(400, remaining)
            tel, _ = mcp.call_tool("step", {"ticks": chunk})
            remaining = max(0, int(tel["max_ticks"]) - int(tel["tick"]))

    wall_s = time.perf_counter() - t0
    return {
        "scenario": scenario,
        "seed": seed,
        "provider": provider_name,
        "model": provider.model,
        "agent": agent_label,
        "replay_path": str(replay_path),
        "metrics": tel["metrics"],
        "llm_turns": llm_turns,
        "tool_calls": tool_calls,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cached_tokens": total_cached,
        "stateless": stateless,
        "concise": concise or stateless,
        "wall_time_s": round(wall_s, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AI agents or baselines on kvops via MCP")
    parser.add_argument(
        "--provider",
        required=True,
        choices=["adaptive", "gemini", "gemini-native", "grok", "qwen", "openai", "openrouter", "local", "anthropic"],
    )
    parser.add_argument("--model", default=None, help="Model ID (e.g. gemini-3.5-flash-lite, claude-sonnet-4-6, grok-4.7)")
    parser.add_argument("--base-url", default=None, help="Override API base URL (e.g. DashScope CN or local llama-server)")
    parser.add_argument("--scenario", default="full_chaos", help="Scenario slug or 'all'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-ticks", type=int, default=0, help="Ticks per step (default: 20 for adaptive, 60 for LLMs)")
    parser.add_argument("--max-turns", type=int, default=45, help="Max LLM turns per episode")
    parser.add_argument("--agent-name", default=None, help="Custom agent label for replay & leaderboard")
    parser.add_argument("--out-dir", default="eval/results", help="Output directory for replays & metadata")
    parser.add_argument("--mcp-bin", default="./kvops_mcp")
    parser.add_argument("--kvops-bin", default="./kvops")
    parser.add_argument("--stateless", action="store_true", help="O(1)-per-turn mode: send cached system+tools + compact action log + current telemetry")
    parser.add_argument("--concise", action="store_true", help="Instruct model to emit tool calls only (zero prose) to cut output tokens ~10x")
    parser.add_argument("--skip-existing", action="store_true", help="Skip scenarios that already have a verified replay")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    scenarios = ALL_SCENARIOS if args.scenario == "all" else [args.scenario]
    step_ticks = args.step_ticks or (20 if args.provider == "adaptive" else 60)

    default_label = "adaptive-v2" if args.provider == "adaptive" else f"{args.provider}-{args.model or 'default'}"
    agent_label = args.agent_name or default_label
    agent_dir = Path(args.out_dir) / sanitize_slug(agent_label)
    agent_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    with KvopsMcpClient(args.mcp_bin) as mcp:
        for sc in scenarios:
            replay_path = agent_dir / f"{sc}_seed{args.seed}.jsonl"
            meta_path = agent_dir / f"{sc}_seed{args.seed}.meta.json"
            if args.skip_existing and replay_path.exists() and meta_path.exists() and verify_replay(args.kvops_bin, replay_path):
                res = json.loads(meta_path.read_text(encoding="utf-8"))
                summaries.append(res)
                m = res["metrics"]
                print(
                    f"[CACHED  ] {agent_label:20s} | {sc:16s} | Score: {m['score']:6.1f} | "
                    f"SLO: {m['slo_pct']:5.1f}% | P95 TPOT: {m['p95_tpot_ms']:4.0f}ms | "
                    f"Preempt: {m['preemptions']:3d} | Tokens: {res['input_tokens']}+{res['output_tokens']}",
                    flush=True,
                )
                continue

            if args.provider == "adaptive":
                res = run_adaptive_episode(mcp, sc, args.seed, agent_label, replay_path, step_ticks)
            else:
                res = run_llm_episode(
                    mcp,
                    args.provider,
                    args.model,
                    args.base_url,
                    sc,
                    args.seed,
                    agent_label,
                    replay_path,
                    step_ticks,
                    args.max_turns,
                    args.verbose,
                    stateless=args.stateless,
                    concise=args.concise,
                )

            verified = verify_replay(args.kvops_bin, replay_path)
            res["verified"] = verified
            meta_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            summaries.append(res)

            m = res["metrics"]
            vtag = "VERIFIED" if verified else "UNVERIFIED"
            print(
                f"[{vtag}] {agent_label:20s} | {sc:16s} | Score: {m['score']:6.1f} | "
                f"SLO: {m['slo_pct']:5.1f}% | P95 TPOT: {m['p95_tpot_ms']:4.0f}ms | "
                f"Preempt: {m['preemptions']:3d} | Tokens: {res['input_tokens']}+{res['output_tokens']}",
                flush=True,
            )

    if len(summaries) > 1:
        mean_score = sum(s["metrics"]["score"] for s in summaries) / len(summaries)
        mean_slo = sum(s["metrics"]["slo_pct"] for s in summaries) / len(summaries)
        print(f"\n==> {agent_label} Mean across {len(summaries)} scenarios: Score = {mean_score:.1f} / 1000 | SLO = {mean_slo:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
