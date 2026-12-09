CC      := gcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -pedantic -Iinclude
LDFLAGS := -lm

CORE_SRCS := src/kvops_sim.c src/kvops_scenarios.c

.PHONY: all test bench clean

all: kvops

kvops: $(CORE_SRCS) src/cli.c include/kvops_sim.h include/kvops_scenarios.h
	$(CC) $(CFLAGS) $(CORE_SRCS) src/cli.c -o $@ $(LDFLAGS)

test_sim: $(CORE_SRCS) tests/test_sim.c include/kvops_sim.h include/kvops_scenarios.h
	$(CC) $(CFLAGS) -g $(CORE_SRCS) tests/test_sim.c -o $@ $(LDFLAGS)

test: test_sim
	./test_sim

bench: kvops
	./kvops bench

clean:
	rm -f kvops test_sim kvops_mcp
