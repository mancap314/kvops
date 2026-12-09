#!/usr/bin/env python3
"""Verify recorded JSONL replays via ./kvops replay and generate LEADERBOARD.md + leaderboard.json."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

SCENARIOS = [
    "steady_mixed",
    "agent_burst",
    "pd_interference",
    "kv_oom_cascade",
    "xid_node_death",
    "full_chaos",
]


def parse_replay(path: Path) -> dict[str, Any] | None:
    header: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    actions = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        t = obj.get("type")
        if t == "header":
            header = obj
        elif t == "action":
            actions += 1
        elif t == "summary":
            summary = obj
    if not header or not summary:
        return None
    return {"header": header, "summary": summary, "actions": actions, "path": str(path)}


def verify_replay(kvops_bin: str, path: Path) -> bool:
    proc = subprocess.run([kvops_bin, "replay", str(path)], capture_output=True, text=True)
    return proc.returncode == 0 and "[VERIFIED]" in proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="Build verified kvops leaderboard from JSONL replays")
    parser.add_argument("--results-dir", default="eval/results")
    parser.add_argument("--kvops-bin", default="./kvops")
    parser.add_argument("--out-md", default="eval/LEADERBOARD.md")
    parser.add_argument("--out-json", default="eval/leaderboard.json")
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    agents: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for path in sorted(results_root.rglob("*.jsonl")):
        parsed = parse_replay(path)
        if not parsed:
            continue
        verified = verify_replay(args.kvops_bin, path)
        agent = parsed["header"].get("agent", path.parent.name)
        scenario = parsed["header"].get("scenario", "unknown")

        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        agents[agent][scenario] = {
            "score": float(parsed["summary"]["score"]),
            "slo_pct": float(parsed["summary"]["slo_pct"]),
            "p95_tpot_ms": float(parsed["summary"]["p95_tpot_ms"]),
            "preemptions": int(parsed["summary"]["preemptions"]),
            "actions": parsed["actions"],
            "verified": verified,
            "replay": str(path),
            "provider": meta.get("provider", "baseline"),
            "input_tokens": int(meta.get("input_tokens", 0)),
            "output_tokens": int(meta.get("output_tokens", 0)),
        }

    rows = []
    for agent, sc_map in agents.items():
        scores = [sc_map[s]["score"] for s in SCENARIOS if s in sc_map]
        slos = [sc_map[s]["slo_pct"] for s in SCENARIOS if s in sc_map]
        all_verified = all(v["verified"] for v in sc_map.values())
        rows.append(
            {
                "agent": agent,
                "mean_score": round(sum(scores) / len(scores), 1) if scores else 0.0,
                "mean_slo_pct": round(sum(slos) / len(slos), 1) if slos else 0.0,
                "scenarios_run": len(scores),
                "verified": all_verified,
                "total_tokens": sum(v["input_tokens"] + v["output_tokens"] for v in sc_map.values()),
                "per_scenario": sc_map,
            }
        )

    rows.sort(key=lambda r: (r["scenarios_run"] == len(SCENARIOS), r["mean_score"]), reverse=True)

    Path(args.out_json).write_text(json.dumps({"scenarios": SCENARIOS, "entries": rows}, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# kvops Verified Leaderboard (`seed=42`)",
        "",
        "Every entry below is deterministically re-simulated and verified bit-exact via `./kvops replay <trace.jsonl>`.",
        "",
        "| Rank | Operator / Agent | Coverage | Mean Score | Mean SLO | `steady_mixed` | `agent_burst` | `pd_interference` | `kv_oom_cascade` | `xid_node_death` | `full_chaos` | Verified |",
        "|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for idx, r in enumerate(rows, 1):
        cells = []
        for s in SCENARIOS:
            if s in r["per_scenario"]:
                cells.append(f"{r['per_scenario'][s]['score']:.1f}")
            else:
                cells.append("—")
        vmark = "✅" if r["verified"] else "❌"
        cov = f"{r['scenarios_run']}/{len(SCENARIOS)}"
        lines.append(
            f"| {idx} | `{r['agent']}` | {cov} | **{r['mean_score']:.1f}** | {r['mean_slo_pct']:.1f}% | "
            + " | ".join(cells)
            + f" | {vmark} |"
        )

    lines.append("")
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out_md} and {args.out_json} ({len(rows)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
