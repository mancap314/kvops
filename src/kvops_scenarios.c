#include "kvops_scenarios.h"

#include <stdio.h>
#include <string.h>

static const KvopsScenarioInfo SCENARIOS[KVOPS_SCEN_COUNT] = {
    {
        .id = KVOPS_SCEN_STEADY_MIXED,
        .slug = "steady_mixed",
        .title = "Steady Mixed Traffic",
        .description = "Balanced P0 Chat + P1 shared-prefix Coding Agents on 4 GPUs. Ideal warmup for prefix-aware routing.",
        .num_nodes = 4u,
        .max_ticks = 1200u, /* 60s */
        .blocks_per_node = 256u,
        .base_prefill_tok_per_tick = 1800u,
        .max_decode_batch_bw = 10u
    },
    {
        .id = KVOPS_SCEN_AGENT_BURST,
        .slug = "agent_burst",
        .title = "Coding-Agent Prefix Storm",
        .description = "Heavy bursts of 8K-16K multi-turn coding-agent prompts sharing 4 repo prefixes. Round-robin destroys prefix cache hits.",
        .num_nodes = 4u,
        .max_ticks = 1200u,
        .blocks_per_node = 256u,
        .base_prefill_tok_per_tick = 1600u,
        .max_decode_batch_bw = 10u
    },
    {
        .id = KVOPS_SCEN_PD_INTERFERE,
        .slug = "pd_interference",
        .title = "Prefill-Decode Interference",
        .description = "Huge P2 batch prompts stall P0 interactive chat TPOT on hybrid GPUs. Disaggregate P/D pools & tune prefill chunks.",
        .num_nodes = 4u,
        .max_ticks = 1200u,
        .blocks_per_node = 256u,
        .base_prefill_tok_per_tick = 1800u,
        .max_decode_batch_bw = 10u
    },
    {
        .id = KVOPS_SCEN_KV_OOM_CASCADE,
        .slug = "kv_oom_cascade",
        .title = "KV-Cache OOM Cascade",
        .description = "Tight VRAM (128 blocks/GPU) hit by long contexts and batch jobs. Shed P2 load, evict stale prefixes, and migrate heavy KV.",
        .num_nodes = 4u,
        .max_ticks = 1200u,
        .blocks_per_node = 128u,
        .base_prefill_tok_per_tick = 1600u,
        .max_decode_batch_bw = 8u
    },
    {
        .id = KVOPS_SCEN_XID_NODE_DEATH,
        .slug = "xid_node_death",
        .title = "Xid Fault & Thermal Throttle",
        .description = "GPU 1 suffers a fatal Xid crash at t=12s and GPU 2 thermally throttles at t=28s. Reboot, reroute, and protect P0 SLOs.",
        .num_nodes = 4u,
        .max_ticks = 1200u,
        .blocks_per_node = 192u,
        .base_prefill_tok_per_tick = 1600u,
        .max_decode_batch_bw = 9u
    },
    {
        .id = KVOPS_SCEN_FULL_CHAOS,
        .slug = "full_chaos",
        .title = "Full Production Nightmare",
        .description = "6-GPU fleet hit by coding-agent bursts, P2 flood, NVLink congestion, thermal throttle, and a mid-wave Xid GPU crash.",
        .num_nodes = 6u,
        .max_ticks = 1600u, /* 80s */
        .blocks_per_node = 160u,
        .base_prefill_tok_per_tick = 1700u,
        .max_decode_batch_bw = 9u
    }
};

static const uint32_t AGENT_PREFIX_HASHES[4] = {
    0xA11CE001u, 0xB0B00002u, 0xCAFE0003u, 0xDEAD0004u
};

const KvopsScenarioInfo *kvops_scenario_info(int32_t scenario_id) {
    if (scenario_id < 0 || scenario_id >= KVOPS_SCEN_COUNT) {
        return &SCENARIOS[0];
    }
    return &SCENARIOS[scenario_id];
}

int32_t kvops_scenario_find_by_slug(const char *slug) {
    if (!slug) return -1;
    for (int32_t i = 0; i < KVOPS_SCEN_COUNT; ++i) {
        if (strcmp(SCENARIOS[i].slug, slug) == 0) return i;
    }
    return -1;
}

void kvops_scenario_setup(KvopsSim *sim, int32_t scenario_id) {
    const KvopsScenarioInfo *info = kvops_scenario_info(scenario_id);
    sim->scenario_id = info->id;
    snprintf(sim->scenario_name, sizeof(sim->scenario_name), "%s", info->slug);
    sim->num_nodes = info->num_nodes;
    sim->max_ticks = info->max_ticks;

    /* Deliberately start with naive defaults so operator/agent decisions matter */
    sim->router_policy = KVOPS_ROUTER_ROUND_ROBIN;
    sim->shed_policy = KVOPS_SHED_NONE;

    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        KvopsGpuNode *n = &sim->nodes[i];
        n->id = i;
        n->role = KVOPS_ROLE_HYBRID;
        n->state = KVOPS_NODE_HEALTHY;
        n->total_blocks = info->blocks_per_node;
        n->free_blocks = info->blocks_per_node;
        n->base_prefill_tok_per_tick = info->base_prefill_tok_per_tick;
        n->max_decode_batch_bw = info->max_decode_batch_bw;
        n->prefill_chunk_cap = info->base_prefill_tok_per_tick;
    }
}

static uint32_t rng_range(KvopsSim *sim, uint32_t lo, uint32_t hi) {
    if (hi <= lo) return lo;
    return lo + (kvops_rng_u32(sim) % (hi - lo + 1u));
}

static void trigger_node_crash(KvopsSim *sim, uint32_t node_id, const char *reason) {
    if (node_id >= sim->num_nodes) return;
    KvopsGpuNode *n = &sim->nodes[node_id];
    n->state = KVOPS_NODE_CRASHED;
    memset(n->blocks, 0, sizeof(n->blocks));
    n->active_blocks = 0u;
    n->cached_blocks = 0u;
    n->free_blocks = n->total_blocks;

    uint32_t idx = sim->event_head;
    sim->events[idx].tick = sim->tick;
    sim->events[idx].severity = 2;
    snprintf(sim->events[idx].message, KVOPS_MAX_EVENT_MSG,
             "CRITICAL: GPU %u crashed (%s) — reboot required!", node_id, reason);
    sim->event_head = (sim->event_head + 1u) % KVOPS_MAX_EVENTS;
    if (sim->event_count < KVOPS_MAX_EVENTS) sim->event_count++;
}

static void trigger_node_throttle(KvopsSim *sim, uint32_t node_id, uint32_t duration_ticks) {
    if (node_id >= sim->num_nodes) return;
    KvopsGpuNode *n = &sim->nodes[node_id];
    if (n->state == KVOPS_NODE_CRASHED) return;
    n->state = KVOPS_NODE_THROTTLED;
    n->throttle_ticks_left = duration_ticks;

    uint32_t idx = sim->event_head;
    sim->events[idx].tick = sim->tick;
    sim->events[idx].severity = 1;
    snprintf(sim->events[idx].message, KVOPS_MAX_EVENT_MSG,
             "WARN: GPU %u thermal throttling (60%% speed for %.1fs)",
             node_id, (double)(duration_ticks * KVOPS_TICK_MS) / 1000.0);
    sim->event_head = (sim->event_head + 1u) % KVOPS_MAX_EVENTS;
    if (sim->event_count < KVOPS_MAX_EVENTS) sim->event_count++;
}

static void trigger_nvlink_congestion(KvopsSim *sim, uint32_t duration_ticks) {
    sim->nvlink_congestion_ticks = duration_ticks;
    uint32_t idx = sim->event_head;
    sim->events[idx].tick = sim->tick;
    sim->events[idx].severity = 1;
    snprintf(sim->events[idx].message, KVOPS_MAX_EVENT_MSG,
             "WARN: NVLink fabric congestion (+200ms KV transfer latency)");
    sim->event_head = (sim->event_head + 1u) % KVOPS_MAX_EVENTS;
    if (sim->event_count < KVOPS_MAX_EVENTS) sim->event_count++;
}

void kvops_scenario_tick(KvopsSim *sim) {
    uint32_t t = sim->tick;
    float p_chat = 0.0f;
    float p_agent = 0.0f;
    float p_batch = 0.0f;
    uint32_t agent_prompt_lo = 4096u, agent_prompt_hi = 8192u;
    uint32_t batch_prompt_lo = 8192u, batch_prompt_hi = 14336u;

    switch (sim->scenario_id) {
    case KVOPS_SCEN_STEADY_MIXED:
        p_chat = 0.30f;
        p_agent = 0.14f;
        p_batch = 0.03f;
        break;

    case KVOPS_SCEN_AGENT_BURST:
        p_chat = 0.28f;
        p_agent = (t >= 120u && t <= 1000u) ? 0.52f : 0.16f;
        p_batch = 0.02f;
        agent_prompt_lo = 8192u;
        agent_prompt_hi = 14336u;
        break;

    case KVOPS_SCEN_PD_INTERFERE:
        p_chat = 0.38f;
        p_agent = 0.10f;
        p_batch = (t >= 120u && t <= 1000u) ? 0.22f : 0.05f;
        batch_prompt_lo = 10240u;
        batch_prompt_hi = 18432u;
        break;

    case KVOPS_SCEN_KV_OOM_CASCADE:
        p_chat = 0.30f;
        p_agent = 0.24f;
        p_batch = (t >= 100u && t <= 950u) ? 0.25f : 0.06f;
        agent_prompt_lo = 5120u;
        agent_prompt_hi = 9216u;
        batch_prompt_lo = 10240u;
        batch_prompt_hi = 16384u;
        break;

    case KVOPS_SCEN_XID_NODE_DEATH:
        p_chat = 0.34f;
        p_agent = 0.16f;
        p_batch = 0.06f;
        if (t == 240u) trigger_node_crash(sim, 1u, "Xid 79 GPU fell off the bus");
        if (t == 560u) trigger_node_throttle(sim, 2u, 320u);
        break;

    case KVOPS_SCEN_FULL_CHAOS:
        p_chat = 0.45f;
        p_agent = (t >= 200u && t <= 1300u) ? 0.32f : 0.16f;
        p_batch = (t >= 350u && t <= 1150u) ? 0.22f : 0.06f;
        agent_prompt_lo = 6144u;
        agent_prompt_hi = 12288u;
        batch_prompt_lo = 10240u;
        batch_prompt_hi = 18432u;
        if (t == 300u) trigger_node_throttle(sim, 3u, 360u);
        if (t == 520u) trigger_node_crash(sim, 1u, "Xid 48 double-bit ECC error");
        if (t == 780u) trigger_nvlink_congestion(sim, 260u);
        if (t == 1020u) trigger_node_crash(sim, 4u, "Xid 79 PCIe link lost");
        break;

    default:
        p_chat = 0.25f;
        break;
    }

    if (kvops_rng_f32(sim) < p_chat) {
        uint32_t prompt = rng_range(sim, 256u, 1024u);
        uint32_t out = rng_range(sim, 24u, 72u);
        kvops_sim_spawn_request(sim, KVOPS_WORKLOAD_CHAT, prompt, out, 0u, 0u);
    }

    if (kvops_rng_f32(sim) < p_agent) {
        uint32_t prompt = rng_range(sim, agent_prompt_lo, agent_prompt_hi);
        uint32_t prefix_idx = kvops_rng_u32(sim) % 4u;
        uint32_t prefix_tok = (prompt * 80u) / 100u; /* 80% shared repo/system prefix */
        uint32_t out = rng_range(sim, 20u, 56u);
        kvops_sim_spawn_request(sim, KVOPS_WORKLOAD_AGENT, prompt, out,
                                AGENT_PREFIX_HASHES[prefix_idx], prefix_tok);
    }

    if (kvops_rng_f32(sim) < p_batch) {
        uint32_t prompt = rng_range(sim, batch_prompt_lo, batch_prompt_hi);
        uint32_t out = rng_range(sim, 48u, 128u);
        kvops_sim_spawn_request(sim, KVOPS_WORKLOAD_BATCH, prompt, out, 0u, 0u);
    }
}
