# kvops — Playable C11 + WebAssembly LLM Inference Cluster Arena

**Humans vs. AI Agents operating a live GPU serving fleet under production chaos — compiled from one zero-dependency C11 core to a `55 KB` native CLI, a `71 KB` MCP server, and a `43 KB` WebAssembly arena.**

![kvops C11 WebAssembly Replay Arena — Naive vs Grok 4.7 under Full Chaos](assets/kvops_demo.gif)

> **Live Playable Arena & Side-by-Side Replays:** `https://mancap314.github.io/kvops/` *(auto-deployed via GitHub Actions on push to `main`)* · Also see [Claude Sonnet 4.6 vs. Gemini 3.5 Flash-Lite animated replay](assets/claude_vs_gemini.gif)

---

## Why `kvops`?

Most AI agent benchmarks test static single-turn puzzles or toy APIs. Real production AI infrastructure fails dynamically: **long-context coding agents blow up KV-cache VRAM, batch prefills stall interactive chat TPOT on hybrid GPUs, NVLink fabrics congest, and GPUs die mid-wave with Xid faults.**

`kvops` is a deterministic, discrete-event LLM serving simulator written from scratch in strict **ISO C11 (`-std=c11 -O3 -Wall -Wextra -Werror -pedantic`)** with **zero external C dependencies**:

| Target | Binary Size | Speed / Highlights |
|---|---:|---|
| **Native CLI + Replay Verifier** (`kvops`) | **55 KB** | `~36,000 ticks/sec` single-threaded for sweeps & RLVR |
| **Pure C11 MCP Server** (`kvops_mcp`) | **71 KB** | Zero-dep stdio JSON-RPC 2.0 server — plug in any LLM agent |
| **WebAssembly Arena** (`kvops_wasm.wasm`) | **43 KB** | `~11,400 ticks/sec` in browser, dual-slot zero-copy `HEAPU8` VRAM heatmaps |

Every single leaderboard score is **bit-exact reproducible** across x86-64 GCC and browser WebAssembly (`./kvops replay <trace.jsonl>`).

---

## Verified Leaderboard (`seed=42`)

All 36 replays below live in [`eval/results/`](eval/results) and are independently verified by [`./kvops replay`](src/cli.c). Full machine-readable data: [`eval/LEADERBOARD.md`](eval/LEADERBOARD.md) · [`eval/leaderboard.json`](eval/leaderboard.json).

| Rank | Operator / Agent | Coverage | Mean Score | Mean SLO | `steady_mixed` | `agent_burst` | `pd_interference` | `kv_oom_cascade` | `xid_node_death` | `full_chaos` | Verified |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `adaptive-v2` *(SRE code via MCP)* | 6/6 | **732.5** | 81.5% | 858.9 | 637.8 | 646.4 | 687.8 | **849.0** | 715.0 | ✅ |
| 2 | **`gemini-3.5-flash-lite`** | 6/6 | **718.8** | **81.1%** | **858.9** | 567.2 | **786.5** | **692.6** | 728.2 | 679.2 | ✅ |
| 3 | **`claude-sonnet-4-6`** | 6/6 | **704.6** | **79.1%** | 821.5 | **658.7** | 670.4 | 596.7 | 802.9 | 677.5 | ✅ |
| 4 | `heuristic-v1` *(baseline)* | 6/6 | **679.4** | 73.7% | **868.9** | 434.5 | **831.1** | 402.5 | 816.3 | **723.2** | ✅ |
| 5 | **`grok-4.7`** | 6/6 | **679.1** | **75.7%** | 854.5 | 446.6 | 644.1 | 625.1 | **816.8** | **687.5** | ✅ |
| 6 | `naive-baseline` *(round-robin)* | 6/6 | **321.9** | 32.3% | 858.0 | 192.8 | 192.9 | 98.0 | 387.5 | 202.2 | ✅ |

### Empirical Findings (3-Way Frontier Showdown: Gemini vs. Claude vs. Grok)

Every frontier lab **won at least one major incident scenario** — and all three beat `naive-baseline` (`321.9`) by **+357 to +397 points** purely through zero-shot MCP tool calls:

* **`gemini-3.5-flash-lite` (718.8 mean, #1 LLM):** Calm, token-frugal minimalist — won `steady_mixed` (**858.9**, `100%` SLO), `pd_interference` (**786.5**), and `kv_oom_cascade` (**692.6**, only `2` preemptions) while using **~6×–10× fewer total tokens** (~292K vs. ~1.78M Grok / ~2.8M Claude).
* **`claude-sonnet-4-6` (704.6 mean, #2 LLM):** Aggressive, hands-on incident commander — beat **everyone (including `adaptive-v2`)** on `agent_burst` (**658.7** vs. Gemini `567.2` / Grok `446.6`), cutting preemptions down to `77`. Showed strong *"action bias"* on calmer workloads (micro-managing prefix evictions and hitting turn budgets early in `full_chaos`).
* **`grok-4.7` (679.1 mean, #3 LLM):** Strongest crisis responder — **beat both Claude and Gemini** on **`xid_node_death` (`816.8`, `92.5%` SLO, `2` preemptions)** AND on the 6-GPU boss scenario **`full_chaos` (`687.5`, `83.0%` SLO)**, while also outscoring Claude on `steady_mixed` (`854.5`) and `kv_oom_cascade` (`625.1`), pulled down in the mean solely by a rough `agent_burst` (`446.6`).
* **Prompt caching & telemetry compaction mattered immediately:** Enabling Anthropic `cache_control: {"type": "ephemeral"}` + sliding-window compaction of older telemetry payloads in [`eval/providers.py`](eval/providers.py) cut per-scenario input tokens by **~6.7×** (`1.27M → ~190K`).

---

## Serving Physics Modeled in C11

Every tick represents `50 ms` of cluster time driven by an embedded, zero-global-state `xoshiro128++` PRNG ([`src/kvops_sim.c`](src/kvops_sim.c)):

* **Paged KV-Cache Pool (`256` blocks/GPU = 16×16 live heatmap):** Tracks `FREE`, `ACTIVE`, and `CACHED_PREFIX` blocks with LRU prefix eviction and OOM preemption (preempting lowest-priority sequences back to queue when VRAM exhausts).
* **Automatic Prefix Caching:** Shared repo/system prompt hashes skip prefill computation on warm GPUs — making `PREFIX_AWARE` and `DISAGGREGATED` routing dramatically cut TTFT during coding-agent bursts.
* **Roofline Prefill vs. Decode Interference:** On `HYBRID` GPUs, large prefill chunks directly stall co-located decode steps and spike TPOT. Assigning dedicated `PREFILL` and `DECODE` nodes with `DISAGGREGATED` routing moves KV blocks over simulated NVLink (`TRANSFERRING_KV`) and isolates interactive P0 chat TPOT.
* **Production Chaos Incidents ([`src/kvops_scenarios.c`](src/kvops_scenarios.c)):** 6 seeded scenarios (`steady_mixed`, `agent_burst`, `pd_interference`, `kv_oom_cascade`, `xid_node_death`, `full_chaos`) injecting 100K-style coding bursts, VRAM saturation cascades, thermal throttling (60% speed), NVLink congestion, and fatal GPU Xid crashes requiring explicit `REBOOT_NODE`.
* **Unified 7-Action Control Space (identical for Humans, CLI, and MCP Agents):** `SET_ROUTER`, `SET_NODE_ROLE`, `SET_BATCH_CAP`, `SET_LOAD_SHED`, `EVICT_PREFIX`, `MIGRATE_HEAVIEST`, `REBOOT_NODE`.

---

## Quick Start

### 1. Build & Verify Everything (Native C11 + MCP + WebAssembly + Eval Tests)

```bash
make all          # Builds ./kvops (55 KB) and ./kvops_mcp (71 KB)
make bench        # Runs native baseline benchmark across all 6 scenarios
make wasm         # Compiles web/kvops_wasm.wasm (43 KB) via Emscripten
make test         # Runs all 4 suites: C11 invariants, MCP E2E, WASM parity, Eval tests
```

### 2. Verify Any Recorded Replay Bit-Exact

```bash
./kvops replay eval/results/claude-sonnet-4-6/agent_burst_seed42.jsonl
./kvops replay eval/results/gemini-3.5-flash-lite/kv_oom_cascade_seed42.jsonl
./kvops replay eval/results/grok-4.7/full_chaos_seed42.jsonl
```

### 3. Benchmark Any LLM via MCP (Zero `pip install` Required)

[`eval/run_agent.py`](eval/run_agent.py) uses only Python 3 stdlib and drives `./kvops_mcp` over stdio JSON-RPC:

```bash
# Google Gemini
GEMINI_API_KEY=... python3 eval/run_agent.py --provider gemini --model gemini-3.5-flash-lite --scenario all

# Anthropic Claude (with prompt caching + telemetry compaction)
ANTHROPIC_API_KEY=... python3 eval/run_agent.py --provider anthropic --model claude-sonnet-4-6 --scenario all

# xAI Grok
XAI_API_KEY=... python3 eval/run_agent.py --provider grok --model grok-4.7 --scenario all

# Alibaba Qwen (DashScope)
DASHSCOPE_API_KEY=... python3 eval/run_agent.py --provider qwen --model qwen-plus --scenario all

# Local llama.cpp / vLLM / Ollama (Qwen3, DeepSeek, etc. — no API key needed)
python3 eval/run_agent.py --provider local --base-url http://127.0.0.1:8080/v1 --model qwen3 --scenario all

# Regenerate & verify leaderboard
python3 eval/leaderboard.py
```

### 4. Plug `kvops_mcp` Into Claude Code, Cursor, or Antigravity

Add `./kvops_mcp` as a stdio MCP server in your client's MCP config:

```json
{
  "mcpServers": {
    "kvops": {
      "command": "/path/to/kvops/kvops_mcp"
    }
  }
}
```

Then ask your agent: *"Start the `full_chaos` scenario on `kvops` with seed 42 and keep P0 chat SLOs green."*

### 5. Run the WebAssembly Arena Locally

```bash
make wasm replays
python3 -m http.server 8080 --directory web
# Open http://localhost:8080
```

---

## Repository Layout

```text
kvops/
├── include/
│   ├── kvops_sim.h          # Public C11 simulation structs, enums & API
│   ├── kvops_scenarios.h    # 6 deterministic serving incident scenarios
│   └── kvops_replay.h       # Compact JSONL replay writer & deterministic loader
├── src/
│   ├── kvops_sim.c          # Zero-dep C11 serving physics (KV paging, P/D disagg, roofline)
│   ├── kvops_scenarios.c    # Traffic & chaos generators
│   ├── kvops_replay.c       # Streaming JSONL recorder & exact re-simulator
│   ├── kvops_json.h         # Minimal zero-dep C11 JSON reader/writer
│   ├── cli.c                # Native CLI, benchmarker & replay verifier (55 KB)
│   ├── mcp_server.c         # Pure C11 stdio JSON-RPC 2.0 MCP server (71 KB)
│   └── wasm_bridge.c        # Dual-slot Emscripten bridge + zero-copy HEAPU8 VRAM pointers
├── web/
│   ├── index.html           # Play Mode + Side-by-Side Replay Arena
│   ├── style.css            # Industrial GPU cluster telemetry console theme
│   ├── app.js               # 60 FPS Canvas VRAM heatmaps & timeline scrubber
│   └── replays/             # Bundled verified Claude, Gemini, Adaptive, Heuristic & Naive traces
├── eval/
│   ├── mcp_client.py        # Stdio MCP JSON-RPC client (stdlib only)
│   ├── providers.py         # Gemini, Claude, Qwen, OpenAI, OpenRouter, Local & Adaptive-v2
│   ├── run_agent.py         # Multi-provider benchmark runner with 429 backoff & --skip-existing
│   ├── leaderboard.py       # Bit-exact verifier + Markdown/JSON leaderboard generator
│   └── results/             # Raw verifiable JSONL traces & token/latency metadata
├── tests/
│   ├── test_sim.c           # C11 determinism, KV invariants, prefix cache, P/D & Xid tests
│   ├── test_mcp.py          # MCP handshake, tool calls & replay verification E2E
│   ├── test_wasm.js         # Native C11 vs. WebAssembly bit-exact parity & HEAPU8 test
│   └── test_eval.py         # Gemini/Qwen/Anthropic schema & adaptive harness tests
└── .github/workflows/
    └── ci-pages.yml         # CI test gate + automatic GitHub Pages WASM deployment
```

## License

[MIT](LICENSE)
