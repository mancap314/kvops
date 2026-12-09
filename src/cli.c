#include "kvops_scenarios.h"
#include "kvops_sim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Simple built-in heuristic operator baseline (so AI agents have a target to beat) */
static void heuristic_operator_step(KvopsSim *sim) {
    /* On tick 1, switch to prefix-aware or disaggregated routing */
    if (sim->tick == 1u) {
        if (sim->scenario_id == KVOPS_SCEN_PD_INTERFERE ||
            sim->scenario_id == KVOPS_SCEN_FULL_CHAOS) {
            kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_DISAGGREGATED, 0});
            /* Assign first 1-2 GPUs as PREFILL, rest as DECODE */
            uint32_t prefill_nodes = (sim->num_nodes >= 6u) ? 2u : 1u;
            for (uint32_t i = 0u; i < prefill_nodes; ++i) {
                kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, (int32_t)i, KVOPS_ROLE_PREFILL});
            }
            for (uint32_t i = prefill_nodes; i < sim->num_nodes; ++i) {
                kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, (int32_t)i, KVOPS_ROLE_DECODE});
            }
        } else {
            kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_PREFIX_AWARE, 0});
            for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
                kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_BATCH_CAP, (int32_t)i, 768});
            }
        }
        return;
    }

    /* React every 20 ticks (1s) like a realistic operator / agent polling cadence */
    if (sim->tick % 20u != 0u) return;

    uint32_t hot_nodes = 0u;
    uint32_t free_sum = 0u;
    uint32_t total_sum = 0u;
    int32_t  most_loaded = -1;
    int32_t  least_loaded = -1;
    float    max_active_ratio = 0.0f;
    float    min_active_ratio = 2.0f;

    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        if (n->state == KVOPS_NODE_CRASHED) {
            kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_REBOOT_NODE, (int32_t)i, 0});
            continue;
        }
        if (n->state == KVOPS_NODE_REBOOTING) continue;

        float act_ratio = (float)n->active_blocks / (float)n->total_blocks;
        free_sum += n->free_blocks + n->cached_blocks;
        total_sum += n->total_blocks;
        if (act_ratio > 0.80f) hot_nodes++;

        if (n->role != KVOPS_ROLE_PREFILL && act_ratio > max_active_ratio) {
            max_active_ratio = act_ratio;
            most_loaded = (int32_t)i;
        }
        if (n->role != KVOPS_ROLE_PREFILL && act_ratio < min_active_ratio) {
            min_active_ratio = act_ratio;
            least_loaded = (int32_t)i;
        }
    }

    float cluster_headroom = (total_sum > 0u) ? ((float)free_sum / (float)total_sum) : 1.0f;
    if (cluster_headroom < 0.22f || hot_nodes >= 2u) {
        if (sim->shed_policy == KVOPS_SHED_NONE) {
            kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_LOAD_SHED, KVOPS_SHED_BATCH_P2, 0});
        }
    } else if (cluster_headroom > 0.48f && sim->shed_policy != KVOPS_SHED_NONE) {
        kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_SET_LOAD_SHED, KVOPS_SHED_NONE, 0});
    }

    if (most_loaded >= 0 && least_loaded >= 0 && most_loaded != least_loaded &&
        max_active_ratio > 0.82f && min_active_ratio < 0.45f) {
        kvops_sim_apply_action(sim, (KvopsAction){KVOPS_ACT_MIGRATE_HEAVIEST, most_loaded, least_loaded});
    }
}

static void print_summary(const KvopsSim *sim, const char *policy_label) {
    const KvopsMetrics *m = &sim->metrics;
    printf("%-16s | %-9s | Score: %5.1f | SLO: %5.1f%% | P95 TTFT: %5.0fms | P95 TPOT: %4.0fms | "
           "PrefixHit: %4.1f%% | Out: %5.0f tok/s | Preempt: %2u | Drop: %3u\n",
           sim->scenario_name,
           policy_label,
           m->composite_score,
           m->slo_compliance_pct,
           m->p95_ttft_ms,
           m->p95_tpot_ms,
           m->prefix_cache_hit_pct,
           m->throughput_tok_s,
           m->total_preemptions,
           m->total_dropped);
}

static void print_detailed(const KvopsSim *sim) {
    const KvopsMetrics *m = &sim->metrics;
    printf("\n=== KVOPS Run Report: %s (seed=%llu, ticks=%u, sim_time=%.1fs) ===\n",
           sim->scenario_name,
           (unsigned long long)sim->seed,
           sim->tick,
           (double)(sim->tick * KVOPS_TICK_MS) / 1000.0);
    printf("Router: %-14s | Shed: %-10s | Actions: %u\n",
           kvops_router_str(sim->router_policy),
           kvops_shed_str(sim->shed_policy),
           m->actions_taken);
    printf("Score:  %6.1f / 1000  | SLO: %5.1f%% (%u met / %u violated / %u dropped / %u timeout)\n",
           m->composite_score,
           m->slo_compliance_pct,
           m->slo_met,
           m->slo_violated,
           m->total_dropped,
           m->total_timed_out);
    printf("TTFT:   avg %5.0fms, p95 %5.0fms | TPOT: avg %4.0fms, p95 %4.0fms\n",
           m->avg_ttft_ms, m->p95_ttft_ms, m->avg_tpot_ms, m->p95_tpot_ms);
    printf("Tokens: %llu output (%.1f tok/s) | Prefix Cache Hit: %.1f%% | Cost: $%.2f / 1M out tok\n",
           (unsigned long long)m->total_output_tokens,
           m->throughput_tok_s,
           m->prefix_cache_hit_pct,
           m->cost_per_1m_out_usd);
    printf("Events: %u preemptions | %u OOMs | %u migrations\n\n",
           m->total_preemptions, m->total_oom_events, m->total_migrations);

    printf("Final Cluster State:\n");
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        printf("  GPU %u [%-8s | %-9s] KV: %3u active / %3u cached / %3u free (of %u) | OOMs: %u\n",
               n->id,
               kvops_role_str(n->role),
               kvops_node_state_str(n->state),
               n->active_blocks,
               n->cached_blocks,
               n->free_blocks,
               n->total_blocks,
               n->oom_preemptions);
    }
}

static void cmd_list(void) {
    printf("Available KVOPS Scenarios:\n");
    for (int32_t i = 0; i < KVOPS_SCEN_COUNT; ++i) {
        const KvopsScenarioInfo *info = kvops_scenario_info(i);
        printf("  [%d] %-16s (%u GPUs, %us) — %s\n",
               info->id, info->slug, info->num_nodes,
               (info->max_ticks * KVOPS_TICK_MS) / 1000u,
               info->description);
    }
}

static void cmd_bench(uint64_t seed) {
    printf("KVOPS Headless Benchmark (seed=%llu)\n", (unsigned long long)seed);
    printf("----------------------------------------------------------------------------------------------------------------------------------\n");

    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC);
    uint64_t total_ticks = 0u;

    for (int32_t s = 0; s < KVOPS_SCEN_COUNT; ++s) {
        KvopsSim naive, heur;
        kvops_sim_init(&naive, s, seed);
        kvops_sim_step_n(&naive, naive.max_ticks);
        total_ticks += naive.tick;
        print_summary(&naive, "naive");

        kvops_sim_init(&heur, s, seed);
        while (!heur.done) {
            kvops_sim_step(&heur);
            heuristic_operator_step(&heur);
        }
        total_ticks += heur.tick;
        print_summary(&heur, "heuristic");
        printf("----------------------------------------------------------------------------------------------------------------------------------\n");
    }

    timespec_get(&t1, TIME_UTC);
    double elapsed_s = (double)(t1.tv_sec - t0.tv_sec) +
                       (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Simulated %llu total ticks in %.4f s (%.0f ticks/sec)\n",
           (unsigned long long)total_ticks,
           elapsed_s,
           (elapsed_s > 0.0) ? ((double)total_ticks / elapsed_s) : 0.0);
}

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s list\n", prog);
    printf("  %s run <scenario_slug|id> [--policy naive|heuristic] [--seed N]\n", prog);
    printf("  %s bench [--seed N]\n", prog);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "list") == 0) {
        cmd_list();
        return 0;
    }

    if (strcmp(argv[1], "bench") == 0) {
        uint64_t seed = 42u;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                seed = strtoull(argv[++i], NULL, 10);
            }
        }
        cmd_bench(seed);
        return 0;
    }

    if (strcmp(argv[1], "run") == 0 && argc >= 3) {
        int32_t scen = kvops_scenario_find_by_slug(argv[2]);
        if (scen < 0) {
            char *end = NULL;
            long v = strtol(argv[2], &end, 10);
            if (end && *end == '\0' && v >= 0 && v < KVOPS_SCEN_COUNT) {
                scen = (int32_t)v;
            } else {
                fprintf(stderr, "Unknown scenario: %s\n", argv[2]);
                return 1;
            }
        }
        bool use_heuristic = false;
        uint64_t seed = 42u;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
                const char *p = argv[++i];
                use_heuristic = (strcmp(p, "heuristic") == 0);
            } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                seed = strtoull(argv[++i], NULL, 10);
            }
        }

        KvopsSim sim;
        kvops_sim_init(&sim, scen, seed);
        while (!sim.done) {
            kvops_sim_step(&sim);
            if (use_heuristic) heuristic_operator_step(&sim);
        }
        print_detailed(&sim);
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
