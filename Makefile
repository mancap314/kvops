CC      := gcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -pedantic -Iinclude
LDFLAGS := -lm

CORE_SRCS   := src/kvops_sim.c src/kvops_scenarios.c
REPLAY_SRCS := src/kvops_replay.c
HEADERS     := include/kvops_sim.h include/kvops_scenarios.h include/kvops_replay.h src/kvops_json.h

.PHONY: all test bench clean

all: kvops kvops_mcp

kvops: $(CORE_SRCS) $(REPLAY_SRCS) src/cli.c $(HEADERS)
	$(CC) $(CFLAGS) $(CORE_SRCS) $(REPLAY_SRCS) src/cli.c -o $@ $(LDFLAGS)

kvops_mcp: $(CORE_SRCS) $(REPLAY_SRCS) src/mcp_server.c $(HEADERS)
	$(CC) $(CFLAGS) $(CORE_SRCS) $(REPLAY_SRCS) src/mcp_server.c -o $@ $(LDFLAGS)

test_sim: $(CORE_SRCS) tests/test_sim.c $(HEADERS)
	$(CC) $(CFLAGS) -g $(CORE_SRCS) tests/test_sim.c -o $@ $(LDFLAGS)

test: test_sim kvops kvops_mcp
	./test_sim
	python3 tests/test_mcp.py

bench: kvops
	./kvops bench

clean:
	rm -f kvops kvops_mcp test_sim
