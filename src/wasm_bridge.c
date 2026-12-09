#include "kvops_json.h"
#include "kvops_scenarios.h"
#include "kvops_sim.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define KVOPS_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define KVOPS_EXPORT
#endif

/* Two independent deterministic simulation slots:
 *   slot 0 -> Play Mode (or Replay Arena Left)
 *   slot 1 -> Replay Arena Right (side-by-side comparison)
 */
#define KVOPS_WASM_SLOTS 2u

static KvopsSim G_SIMS[KVOPS_WASM_SLOTS];
static uint8_t  G_BLOCK_STATES[KVOPS_WASM_SLOTS][KVOPS_MAX_NODES][KVOPS_BLOCKS_PER_NODE];
static char     G_JSON_OUT[32768];

static bool valid_slot(int32_t slot) {
    return slot >= 0 && (uint32_t)slot < KVOPS_WASM_SLOTS;
}

static void sync_block_states(int32_t slot) {
    const KvopsSim *sim = &G_SIMS[slot];
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        for (uint32_t b = 0u; b < KVOPS_BLOCKS_PER_NODE; ++b) {
            if (b < n->total_blocks) {
                G_BLOCK_STATES[slot][i][b] = n->blocks[b].state;
            } else {
                G_BLOCK_STATES[slot][i][b] = 255u; /* Unused capacity slot */
            }
        }
    }
}

KVOPS_EXPORT void kvops_wasm_init(int32_t slot, int32_t scenario_id, uint32_t seed) {
    if (!valid_slot(slot)) return;
    kvops_sim_init(&G_SIMS[slot], scenario_id, (uint64_t)seed);
    sync_block_states(slot);
}

KVOPS_EXPORT void kvops_wasm_step(int32_t slot, uint32_t n_ticks) {
    if (!valid_slot(slot)) return;
    kvops_sim_step_n(&G_SIMS[slot], n_ticks);
    sync_block_states(slot);
}

KVOPS_EXPORT int32_t kvops_wasm_action(int32_t slot, int32_t type, int32_t arg0, int32_t arg1) {
    if (!valid_slot(slot)) return 0;
    KvopsAction act;
    act.type = (KvopsActionType)type;
    act.arg0 = arg0;
    act.arg1 = arg1;
    bool ok = kvops_sim_apply_action(&G_SIMS[slot], act);
    sync_block_states(slot);
    return ok ? 1 : 0;
}

/* Direct pointer into WASM linear memory for zero-copy 60 FPS canvas VRAM grid */
KVOPS_EXPORT const uint8_t *kvops_wasm_blocks_ptr(int32_t slot, int32_t node_id) {
    if (!valid_slot(slot)) return NULL;
    if (node_id < 0 || (uint32_t)node_id >= KVOPS_MAX_NODES) return NULL;
    return G_BLOCK_STATES[slot][node_id];
}

KVOPS_EXPORT const char *kvops_wasm_scenarios_json(void) {
    KvopsStrBuf sb;
    sb_init(&sb, 2048u);
    sb_append_char(&sb, '[');
    for (int32_t i = 0; i < KVOPS_SCEN_COUNT; ++i) {
        const KvopsScenarioInfo *info = kvops_scenario_info(i);
        if (i > 0) sb_append_char(&sb, ',');
        char head[256];
        snprintf(head, sizeof(head),
                 "{\"id\":%d,\"slug\":\"%s\",\"title\":\"%s\",\"gpus\":%u,"
                 "\"max_ticks\":%u,\"blocks\":%u,\"description\":",
                 info->id, info->slug, info->title, info->num_nodes,
                 info->max_ticks, info->blocks_per_node);
        sb_append_str(&sb, head);
        sb_append_json_escaped(&sb, info->description);
        sb_append_char(&sb, '}');
    }
    sb_append_char(&sb, ']');
    snprintf(G_JSON_OUT, sizeof(G_JSON_OUT), "%s", sb.data ? sb.data : "[]");
    sb_free(&sb);
    return G_JSON_OUT;
}

KVOPS_EXPORT const char *kvops_wasm_telemetry_json(int32_t slot) {
    if (!valid_slot(slot)) return "{}";
    KvopsSim *sim = &G_SIMS[slot];
    kvops_sim_update_metrics(sim);
    const KvopsMetrics *m = &sim->metrics;

    KvopsStrBuf sb;
    sb_init(&sb, 4096u);
    char buf[512];

    snprintf(buf, sizeof(buf),
             "{\"scenario\":\"%s\",\"scenario_id\":%d,\"seed\":%llu,"
             "\"tick\":%u,\"max_ticks\":%u,\"elapsed_s\":%.2f,\"done\":%s,"
             "\"router\":%d,\"router_str\":\"%s\",\"shed\":%d,\"shed_str\":\"%s\","
             "\"nvlink_congested\":%s,\"num_nodes\":%u,",
             sim->scenario_name,
             sim->scenario_id,
             (unsigned long long)sim->seed,
             sim->tick,
             sim->max_ticks,
             (double)(sim->tick * KVOPS_TICK_MS) / 1000.0,
             sim->done ? "true" : "false",
             (int)sim->router_policy,
             kvops_router_str(sim->router_policy),
             (int)sim->shed_policy,
             kvops_shed_str(sim->shed_policy),
             (sim->nvlink_congestion_ticks > 0u) ? "true" : "false",
             sim->num_nodes);
    sb_append_str(&sb, buf);

    snprintf(buf, sizeof(buf),
             "\"metrics\":{\"score\":%.1f,\"slo_pct\":%.1f,\"p95_ttft_ms\":%.0f,"
             "\"p95_tpot_ms\":%.0f,\"avg_ttft_ms\":%.0f,\"avg_tpot_ms\":%.0f,"
             "\"prefix_hit_pct\":%.1f,\"throughput_tok_s\":%.1f,"
             "\"cost_per_1m_out_usd\":%.2f,\"completed\":%u,\"dropped\":%u,"
             "\"timed_out\":%u,\"preemptions\":%u,\"oom_events\":%u,"
             "\"migrations\":%u,\"actions_taken\":%u,\"queued\":%u},",
             (double)m->composite_score,
             (double)m->slo_compliance_pct,
             (double)m->p95_ttft_ms,
             (double)m->p95_tpot_ms,
             (double)m->avg_ttft_ms,
             (double)m->avg_tpot_ms,
             (double)m->prefix_cache_hit_pct,
             (double)m->throughput_tok_s,
             (double)m->cost_per_1m_out_usd,
             m->total_completed,
             m->total_dropped,
             m->total_timed_out,
             m->total_preemptions,
             m->total_oom_events,
             m->total_migrations,
             m->actions_taken,
             (sim->num_nodes > 0u) ? sim->nodes[0].queued_reqs : 0u);
    sb_append_str(&sb, buf);

    sb_append_str(&sb, "\"nodes\":[");
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        if (i > 0u) sb_append_char(&sb, ',');
        snprintf(buf, sizeof(buf),
                 "{\"id\":%u,\"role\":%d,\"role_str\":\"%s\","
                 "\"state\":%d,\"state_str\":\"%s\","
                 "\"active\":%u,\"cached\":%u,\"free\":%u,\"total\":%u,"
                 "\"prefill_reqs\":%u,\"decode_reqs\":%u,\"chunk_cap\":%u,"
                 "\"util_pct\":%.0f,\"tpot_ms\":%.1f,\"ooms\":%u,\"reboot_left\":%u}",
                 n->id,
                 (int)n->role, kvops_role_str(n->role),
                 (int)n->state, kvops_node_state_str(n->state),
                 n->active_blocks, n->cached_blocks, n->free_blocks, n->total_blocks,
                 n->active_prefill_reqs, n->active_decode_reqs, n->prefill_chunk_cap,
                 (double)n->utilization * 100.0,
                 (double)n->last_tpot_ms,
                 n->oom_preemptions,
                 n->reboot_ticks_left);
        sb_append_str(&sb, buf);
    }
    sb_append_str(&sb, "],");

    sb_append_str(&sb, "\"events\":[");
    uint32_t show = (sim->event_count < 16u) ? sim->event_count : 16u;
    uint32_t start = (sim->event_head + KVOPS_MAX_EVENTS - show) % KVOPS_MAX_EVENTS;
    for (uint32_t k = 0u; k < show; ++k) {
        const KvopsEvent *ev = &sim->events[(start + k) % KVOPS_MAX_EVENTS];
        if (k > 0u) sb_append_char(&sb, ',');
        snprintf(buf, sizeof(buf), "{\"tick\":%u,\"severity\":%u,\"msg\":",
                 ev->tick, (unsigned)ev->severity);
        sb_append_str(&sb, buf);
        sb_append_json_escaped(&sb, ev->message);
        sb_append_char(&sb, '}');
    }
    sb_append_str(&sb, "]}");

    snprintf(G_JSON_OUT, sizeof(G_JSON_OUT), "%s", sb.data ? sb.data : "{}");
    sb_free(&sb);
    return G_JSON_OUT;
}
