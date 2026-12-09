#include "kvops_replay.h"
#include "kvops_scenarios.h"
#include "kvops_sim.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void apply_and_record(KvopsSim *sim,
                             KvopsReplayWriter *rw,
                             KvopsAction act,
                             const char *reason) {
    bool ok = kvops_sim_apply_action(sim, act);
    if (rw && rw->active) {
        kvops_replay_writer_record(rw, sim->tick, act, ok, reason);
    }
}

/* Simple built-in heuristic operator baseline (so AI agents have a target to beat) */
static void heuristic_operator_step(KvopsSim *sim, KvopsReplayWriter *rw) {
    /* On tick 1, switch to prefix-aware or disaggregated routing */
    if (sim->tick == 1u) {
        if (sim->scenario_id == KVOPS_SCEN_PD_INTERFERE ||
            sim->scenario_id == KVOPS_SCEN_FULL_CHAOS) {
            apply_and_record(sim, rw,
                             (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_DISAGGREGATED, 0},
                             "Enable disaggregated P/D routing to eliminate decode jitter");
            uint32_t prefill_nodes = (sim->num_nodes >= 6u) ? 2u : 1u;
            for (uint32_t i = 0u; i < prefill_nodes; ++i) {
                apply_and_record(sim, rw,
                                 (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, (int32_t)i, KVOPS_ROLE_PREFILL},
                                 "Dedicate GPU to prefill pool");
            }
            for (uint32_t i = prefill_nodes; i < sim->num_nodes; ++i) {
                apply_and_record(sim, rw,
                                 (KvopsAction){KVOPS_ACT_SET_NODE_ROLE, (int32_t)i, KVOPS_ROLE_DECODE},
                                 "Dedicate GPU to decode pool");
            }
        } else {
            apply_and_record(sim, rw,
                             (KvopsAction){KVOPS_ACT_SET_ROUTER, KVOPS_ROUTER_PREFIX_AWARE, 0},
                             "Switch to prefix-aware routing for shared context hits");
            for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
                apply_and_record(sim, rw,
                                 (KvopsAction){KVOPS_ACT_SET_BATCH_CAP, (int32_t)i, 768},
                                 "Cap prefill chunk to 768 tok to protect interactive TPOT");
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
            apply_and_record(sim, rw,
                             (KvopsAction){KVOPS_ACT_REBOOT_NODE, (int32_t)i, 0},
                             "Xid crash detected -> trigger GPU reboot");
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
            apply_and_record(sim, rw,
                             (KvopsAction){KVOPS_ACT_SET_LOAD_SHED, KVOPS_SHED_BATCH_P2, 0},
                             "VRAM headroom critical -> shed P2 batch load");
        }
    } else if (cluster_headroom > 0.48f && sim->shed_policy != KVOPS_SHED_NONE) {
        apply_and_record(sim, rw,
                         (KvopsAction){KVOPS_ACT_SET_LOAD_SHED, KVOPS_SHED_NONE, 0},
                         "VRAM headroom recovered -> restore P2 admission");
    }

    if (most_loaded >= 0 && least_loaded >= 0 && most_loaded != least_loaded &&
        max_active_ratio > 0.82f && min_active_ratio < 0.45f) {
        apply_and_record(sim, rw,
                         (KvopsAction){KVOPS_ACT_MIGRATE_HEAVIEST, most_loaded, least_loaded},
                         "Rebalance KV pressure by migrating heaviest active sequence");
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
            heuristic_operator_step(&heur, NULL);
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

static int cmd_replay(const char *path) {
    KvopsReplayData *data = (KvopsReplayData *)malloc(sizeof(*data));
    if (!data) return 1;
    if (!kvops_replay_load(path, data)) {
        fprintf(stderr, "Failed to load replay: %s\n", path);
        free(data);
        return 1;
    }

    KvopsSim sim;
    kvops_replay_execute(data, &sim);
    printf("Replayed %s (agent=%s, actions=%u)\n",
           path, data->agent_name, data->entry_count);
    print_detailed(&sim);

    int rc = 0;
    if (data->has_expected_score) {
        float diff = fabsf(sim.metrics.composite_score - data->expected_score);
        if (diff > 0.05f || sim.metrics.total_completed != data->expected_completed) {
            fprintf(stderr,
                    "[MISMATCH] Expected score=%.2f (completed=%u), got score=%.2f (completed=%u)\n",
                    (double)data->expected_score, data->expected_completed,
                    (double)sim.metrics.composite_score, sim.metrics.total_completed);
            rc = 2;
        } else {
            printf("[VERIFIED] Deterministic replay matches recorded summary (score=%.2f, completed=%u)\n",
                   (double)sim.metrics.composite_score, sim.metrics.total_completed);
        }
    }
    free(data);
    return rc;
}

static void print_usage(const char *prog) {
    printf("Usage:\n");
    printf("  %s list\n", prog);
    printf("  %s run <scenario_slug|id> [--policy naive|heuristic] [--seed N] [--save-replay FILE]\n", prog);
    printf("  %s replay <replay.jsonl>\n", prog);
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

    if (strcmp(argv[1], "replay") == 0 && argc >= 3) {
        return cmd_replay(argv[2]);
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
        const char *replay_path = NULL;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
                const char *p = argv[++i];
                use_heuristic = (strcmp(p, "heuristic") == 0);
            } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                seed = strtoull(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--save-replay") == 0 && i + 1 < argc) {
                replay_path = argv[++i];
            }
        }

        KvopsSim sim;
        KvopsReplayWriter rw;
        memset(&rw, 0, sizeof(rw));
        kvops_sim_init(&sim, scen, seed);
        if (replay_path) {
            if (!kvops_replay_writer_open(&rw, replay_path, &sim,
                                          use_heuristic ? "heuristic-v1" : "naive-baseline")) {
                fprintf(stderr, "Failed to open replay path: %s\n", replay_path);
                return 1;
            }
        }

        while (!sim.done) {
            kvops_sim_step(&sim);
            if (use_heuristic) heuristic_operator_step(&sim, &rw);
        }
        if (rw.active) {
            kvops_replay_writer_close(&rw, &sim);
            printf("Saved replay to %s (%u actions)\n", replay_path, rw.action_count);
        }
        print_detailed(&sim);
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
