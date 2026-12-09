# kvops — Playable C11 + WebAssembly LLM Inference Cluster Arena

> **Humans vs. AI Agents operating a live GPU serving fleet under production chaos.**

`kvops` is a zero-dependency C11 discrete-event simulator of an LLM inference cluster modeling real serving physics — **paged KV-cache blocks, automatic prefix caching, chunked prefill-decode interference, disaggregated Prefill/Decode pools, KV-cache OOM preemptions, thermal throttling, NVLink congestion, and GPU Xid faults**.

The exact same deterministic C11 core compiles to:
1. **Native CLI** (`~36,000+ ticks/sec` single-threaded for sweeps & RL/evals)
2. **MCP Server (C stdio JSON-RPC)** *(Step 2)* — plug any frontier or local AI agent directly into the cluster
3. **WebAssembly Live Arena** *(Step 3)* — zero-install browser game & side-by-side agent replay viewer

---

## Quick Start (Native C11)

```bash
make test    # Build & run deterministic unit tests (-std=c11 -Wall -Wextra -Werror -pedantic)
make bench   # Compare naive vs. heuristic operator baselines across all 6 scenarios
./kvops list
./kvops run full_chaos --policy heuristic --seed 42
```

## Scenarios & Baseline Benchmarks (`seed=42`)

| Scenario | GPUs | Naive Score (SLO) | Heuristic Score (SLO) | Key Serving Challenge |
|---|---:|---:|---:|---|
| `steady_mixed` | 4 | 858.0 (100.0%) | 868.9 (100.0%) | Warmup: Chat + shared-prefix Coding Agents |
| `agent_burst` | 4 | 192.9 (13.2%) | 434.5 (35.8%) | Long-context prefix storm & cache affinity |
| `pd_interference` | 4 | 192.9 (13.9%) | 831.1 (94.9%) | Prefill-decode head-of-line blocking -> Disaggregation |
| `kv_oom_cascade` | 4 | 98.0 (4.0%) | 402.5 (34.2%) | VRAM saturation, OOM preemptions & P2 shedding |
| `xid_node_death` | 4 | 387.5 (43.5%) | 816.3 (91.7%) | GPU Xid fatal crash + thermal throttle recovery |
| `full_chaos` | 6 | 202.2 (18.9%) | 723.2 (85.5%) | Boss level: multi-incident production nightmare |

## Architecture

- [`include/kvops_sim.h`](include/kvops_sim.h) / [`src/kvops_sim.c`](src/kvops_sim.c) — Pure C11 deterministic simulation core (`xoshiro128++` PRNG, paged KV block allocator, roofline prefill/decode model, disaggregated KV handoff, latency ring buffers).
- [`include/kvops_scenarios.h`](include/kvops_scenarios.h) / [`src/kvops_scenarios.c`](src/kvops_scenarios.c) — 6 deterministic incident scenarios.
- [`src/cli.c`](src/cli.c) — Native CLI runner & baseline benchmark harness.
- [`tests/test_sim.c`](tests/test_sim.c) — Determinism, KV block accounting invariants, prefix cache, disaggregation, and Xid recovery tests.
