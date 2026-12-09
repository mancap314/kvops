# kvops Verified Leaderboard (`seed=42`)

Every entry below is deterministically re-simulated and verified bit-exact via `./kvops replay <trace.jsonl>`.

| Rank | Operator / Agent | Coverage | Mean Score | Mean SLO | `steady_mixed` | `agent_burst` | `pd_interference` | `kv_oom_cascade` | `xid_node_death` | `full_chaos` | Verified |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `adaptive-v2` | 6/6 | **732.5** | 81.5% | 858.9 | 637.8 | 646.4 | 687.8 | 849.0 | 715.0 | ✅ |
| 2 | `gemini-3.5-flash-lite` | 6/6 | **718.8** | 81.1% | 858.9 | 567.2 | 786.5 | 692.6 | 728.2 | 679.2 | ✅ |
| 3 | `claude-sonnet-4-6` | 6/6 | **704.6** | 79.1% | 821.5 | 658.7 | 670.4 | 596.7 | 802.9 | 677.5 | ✅ |
| 4 | `heuristic-v1` | 6/6 | **679.4** | 73.7% | 868.9 | 434.5 | 831.1 | 402.5 | 816.3 | 723.2 | ✅ |
| 5 | `grok-4.7` | 6/6 | **679.1** | 75.7% | 854.5 | 446.6 | 644.1 | 625.1 | 816.8 | 687.5 | ✅ |
| 6 | `naive-baseline` | 6/6 | **321.9** | 32.3% | 858.0 | 192.8 | 192.9 | 98.0 | 387.5 | 202.2 | ✅ |
