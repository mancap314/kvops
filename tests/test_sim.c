#include "kvops_scenarios.h"
#include "kvops_sim.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void assert_block_invariants(const KvopsSim *sim) {
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        assert(n->active_blocks + n->cached_blocks + n->free_blocks == n->total_blocks);

        uint32_t a = 0u, c = 0u, f = 0u;
        for (uint32_t b = 0u; b < n->total_blocks; ++b) {
            if (n->blocks[b].state == KVOPS_BLOCK_ACTIVE) a++;
            else if (n->blocks[b].state == KVOPS_BLOCK_CACHED_PREFIX) c++;
            else f++;
        }
        assert(a == n->active_blocks);
        assert(c == n->cached_blocks);
        assert(f == n->free_blocks);
    }
}

static void test_determinism_and_invariants(void) {
    KvopsSim a, b;
    kvops_sim_init(&a, KVOPS_SCEN_FULL_CHAOS, 1337u);
    kvops_sim_init(&b, KVOPS_SCEN_FULL_CHAOS, 1337u);

    for (uint32_t t = 0u; t < 400u; ++t) {
        kvops_sim_step(&a);
        kvops_sim_step(&b);
        if (t % 25u == 0u) {
            assert_block_invariants(&a);
        }
    }

    assert(a.metrics.total_completed == b.metrics.total_completed);
    assert(a.metrics.total_output_tokens == b.metrics.total_output_tokens);
    assert(a.metrics.total_prefix_hit_tokens == b.metrics.total_prefix_hit_tokens);
    assert(fabsf(a.metrics.composite_score - b.metrics.composite_score) < 1e-6f);
    printf("  [PASS] determinism & KV block invariants\n");
}

static void test_prefix_cache_hits(void) {
    KvopsSim sim;
    kvops_sim_init(&sim, KVOPS_SCEN_STEADY_MIXED, 7u);
    /* Prevent scenario arrivals by setting custom small run */
    sim.scenario_id = 999; /* default idle-ish, wait: use explicit spawn on tick 0 */
    kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_PREFIX_AWARE, 0});

    /* Isolate single node 0 by draining others */
    for (uint32_t i = 1u; i < sim.num_nodes; ++i) {
        kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, (int32_t)i, KVOPS_ROLE_DRAINING});
    }

    /* Request 1: populates prefix 0x1234 (4096 tokens) */
    assert(kvops_sim_spawn_request(&sim, KVOPS_WORKLOAD_AGENT, 4096u, 10u, 0x1234u, 4096u));
    /* Manually drain scenario arrivals by using pure step on controlled requests:
       Actually let's verify prefix hit count increases once req 1 finishes and req 2 arrives */
    for (uint32_t t = 0u; t < 40u; ++t) {
        kvops_sim_step(&sim);
    }
    uint64_t hits_before = sim.metrics.total_prefix_hit_tokens;
    assert(kvops_sim_spawn_request(&sim, KVOPS_WORKLOAD_AGENT, 4096u, 10u, 0x1234u, 4096u));
    kvops_sim_step(&sim);
    assert(sim.metrics.total_prefix_hit_tokens > hits_before);
    assert_block_invariants(&sim);
    printf("  [PASS] prefix-cache retention & hits\n");
}

static void test_disaggregated_handoff(void) {
    KvopsSim sim;
    kvops_sim_init(&sim, KVOPS_SCEN_PD_INTERFERE, 99u);
    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_DISAGGREGATED, 0}));
    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, 0, KVOPS_ROLE_PREFILL}));
    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, 1, KVOPS_ROLE_DECODE}));
    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, 2, KVOPS_ROLE_DECODE}));
    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, 3, KVOPS_ROLE_DECODE}));

    kvops_sim_step_n(&sim, 300u);
    assert(sim.metrics.total_completed > 0u);
    assert_block_invariants(&sim);
    printf("  [PASS] disaggregated PREFILL -> DECODE KV handoff\n");
}

static void test_xid_crash_and_reboot(void) {
    KvopsSim sim;
    kvops_sim_init(&sim, KVOPS_SCEN_XID_NODE_DEATH, 42u);
    kvops_sim_step_n(&sim, 245u);
    assert(sim.nodes[1].state == KVOPS_NODE_CRASHED);

    assert(kvops_sim_apply_action(&sim, (KvopsAction){KVOPS_ACT_REBOOT_NODE, 1, 0}));
    assert(sim.nodes[1].state == KVOPS_NODE_REBOOTING);

    kvops_sim_step_n(&sim, 45u);
    assert(sim.nodes[1].state == KVOPS_NODE_HEALTHY);
    assert_block_invariants(&sim);
    printf("  [PASS] GPU Xid crash & reboot recovery\n");
}

int main(void) {
    printf("Running KVOPS C11 Core Unit Tests...\n");
    test_determinism_and_invariants();
    test_prefix_cache_hits();
    test_disaggregated_handoff();
    test_xid_crash_and_reboot();
    printf("All tests passed!\n");
    return 0;
}
