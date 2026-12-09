CC      := gcc
EMCC    := emcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -pedantic -Iinclude
LDFLAGS := -lm

CORE_SRCS   := src/kvops_sim.c src/kvops_scenarios.c
REPLAY_SRCS := src/kvops_replay.c
HEADERS     := include/kvops_sim.h include/kvops_scenarios.h include/kvops_replay.h src/kvops_json.h

WASM_EXPORTS := '["_kvops_wasm_init","_kvops_wasm_step","_kvops_wasm_action","_kvops_wasm_blocks_ptr","_kvops_wasm_telemetry_json","_kvops_wasm_scenarios_json"]'
WASM_FLAGS   := -std=c11 -O3 -Wall -Wextra -Werror -Iinclude \
                -sMODULARIZE=1 -sEXPORT_NAME=KvopsWasm \
                -sEXPORTED_FUNCTIONS=$(WASM_EXPORTS) \
                -sEXPORTED_RUNTIME_METHODS='["cwrap","UTF8ToString","HEAPU8"]' \
                -sALLOW_MEMORY_GROWTH=1 -sENVIRONMENT='web,node'

.PHONY: all wasm replays test bench clean

all: kvops kvops_mcp

kvops: $(CORE_SRCS) $(REPLAY_SRCS) src/cli.c $(HEADERS)
	$(CC) $(CFLAGS) $(CORE_SRCS) $(REPLAY_SRCS) src/cli.c -o $@ $(LDFLAGS)

kvops_mcp: $(CORE_SRCS) $(REPLAY_SRCS) src/mcp_server.c $(HEADERS)
	$(CC) $(CFLAGS) $(CORE_SRCS) $(REPLAY_SRCS) src/mcp_server.c -o $@ $(LDFLAGS)

wasm: web/kvops_wasm.js

web/kvops_wasm.js: $(CORE_SRCS) src/wasm_bridge.c $(HEADERS)
	$(EMCC) $(WASM_FLAGS) $(CORE_SRCS) src/wasm_bridge.c -o $@

replays: kvops kvops_mcp
	mkdir -p web/replays
	@for s in agent_burst pd_interference kv_oom_cascade xid_node_death full_chaos; do \
		./kvops run $$s --policy naive --seed 42 --save-replay web/replays/$${s}_naive.jsonl >/dev/null; \
		./kvops run $$s --policy heuristic --seed 42 --save-replay web/replays/$${s}_heuristic.jsonl >/dev/null; \
	done
	python3 eval/run_agent.py --provider adaptive --scenario all --seed 42 >/dev/null
	@for s in agent_burst pd_interference kv_oom_cascade xid_node_death full_chaos; do \
		cp eval/results/adaptive-v2/$${s}_seed42.jsonl web/replays/$${s}_adaptive.jsonl; \
	done
	@echo "Generated bundled replays in web/replays/"

test_sim: $(CORE_SRCS) tests/test_sim.c $(HEADERS)
	$(CC) $(CFLAGS) -g $(CORE_SRCS) tests/test_sim.c -o $@ $(LDFLAGS)

test: test_sim kvops kvops_mcp wasm replays
	./test_sim
	python3 tests/test_mcp.py
	node tests/test_wasm.js
	python3 tests/test_eval.py

bench: kvops
	./kvops bench

clean:
	rm -f kvops kvops_mcp test_sim web/kvops_wasm.js web/kvops_wasm.wasm
