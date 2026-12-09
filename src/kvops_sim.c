#include "kvops_sim.h"
#include "kvops_scenarios.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Deterministic PRNG (splitmix64 seeding + xoshiro128++)
 * -------------------------------------------------------------------------- */

static uint64_t splitmix64_next(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint32_t rotl32(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

static void rng_seed(KvopsSim *sim, uint64_t seed) {
    uint64_t s = seed ? seed : 0x123456789abcdef0ULL;
    uint64_t a = splitmix64_next(&s);
    uint64_t b = splitmix64_next(&s);
    sim->rng[0] = (uint32_t)(a & 0xffffffffu);
    sim->rng[1] = (uint32_t)(a >> 32);
    sim->rng[2] = (uint32_t)(b & 0xffffffffu);
    sim->rng[3] = (uint32_t)(b >> 32);
}

uint32_t kvops_rng_u32(KvopsSim *sim) {
    uint32_t *s = sim->rng;
    uint32_t result = rotl32(s[0] + s[3], 7) + s[0];
    uint32_t t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl32(s[3], 11);
    return result;
}

float kvops_rng_f32(KvopsSim *sim) {
    return (float)(kvops_rng_u32(sim) >> 8) * (1.0f / 16777216.0f);
}

/* --------------------------------------------------------------------------
 * Event Logging
 * -------------------------------------------------------------------------- */

static void log_event(KvopsSim *sim, uint8_t severity, const char *fmt, ...) {
    uint32_t idx = sim->event_head;
    KvopsEvent *ev = &sim->events[idx];
    ev->tick = sim->tick;
    ev->severity = severity;

    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ev->message, sizeof(ev->message), fmt, ap);
    va_end(ap);

    sim->event_head = (sim->event_head + 1u) % KVOPS_MAX_EVENTS;
    if (sim->event_count < KVOPS_MAX_EVENTS) {
        sim->event_count++;
    }
}

/* --------------------------------------------------------------------------
 * KV Block Pool Helpers
 * -------------------------------------------------------------------------- */

static uint32_t tokens_to_blocks(uint32_t tokens) {
    if (tokens == 0u) return 0u;
    return (tokens + KVOPS_TOKENS_PER_BLOCK - 1u) / KVOPS_TOKENS_PER_BLOCK;
}

static void recount_node_blocks(KvopsGpuNode *node) {
    uint32_t active = 0u, cached = 0u, free_b = 0u;
    for (uint32_t i = 0u; i < node->total_blocks; ++i) {
        uint8_t st = node->blocks[i].state;
        if (st == KVOPS_BLOCK_ACTIVE) active++;
        else if (st == KVOPS_BLOCK_CACHED_PREFIX) cached++;
        else free_b++;
    }
    node->active_blocks = active;
    node->cached_blocks = cached;
    node->free_blocks = free_b;
}

static uint32_t count_prefix_hits_on_node(const KvopsGpuNode *node,
                                          uint32_t prefix_hash,
                                          uint32_t prefix_tokens) {
    if (prefix_hash == 0u || prefix_tokens == 0u) return 0u;
    uint32_t needed_slots = tokens_to_blocks(prefix_tokens);
    if (needed_slots > KVOPS_BLOCKS_PER_NODE) needed_slots = KVOPS_BLOCKS_PER_NODE;

    /* Bitmap of matched prefix slots to avoid double-counting */
    uint8_t seen[KVOPS_BLOCKS_PER_NODE];
    memset(seen, 0, sizeof(seen));

    uint32_t matched = 0u;
    for (uint32_t i = 0u; i < node->total_blocks; ++i) {
        const KvopsKvBlock *b = &node->blocks[i];
        if (b->state != KVOPS_BLOCK_FREE &&
            b->prefix_hash == prefix_hash &&
            b->prefix_slot < needed_slots &&
            !seen[b->prefix_slot]) {
            seen[b->prefix_slot] = 1u;
            matched++;
        }
    }
    uint32_t hit_tokens = matched * KVOPS_TOKENS_PER_BLOCK;
    return (hit_tokens > prefix_tokens) ? prefix_tokens : hit_tokens;
}

static void touch_prefix_on_node(KvopsGpuNode *node, uint32_t prefix_hash, uint32_t tick) {
    if (prefix_hash == 0u) return;
    for (uint32_t i = 0u; i < node->total_blocks; ++i) {
        if (node->blocks[i].state == KVOPS_BLOCK_CACHED_PREFIX &&
            node->blocks[i].prefix_hash == prefix_hash) {
            node->blocks[i].last_used_tick = tick;
        }
    }
}

/* Allocate 1 KV block on node (prefer FREE, else LRU CACHED_PREFIX) */
static bool alloc_one_block(KvopsGpuNode *node,
                            uint32_t req_id,
                            uint32_t prefix_hash,
                            uint32_t prefix_slot,
                            uint32_t tick) {
    int32_t chosen = -1;
    uint32_t oldest_tick = UINT32_MAX;

    for (uint32_t i = 0u; i < node->total_blocks; ++i) {
        if (node->blocks[i].state == KVOPS_BLOCK_FREE) {
            chosen = (int32_t)i;
            break;
        }
    }
    if (chosen < 0) {
        for (uint32_t i = 0u; i < node->total_blocks; ++i) {
            if (node->blocks[i].state == KVOPS_BLOCK_CACHED_PREFIX &&
                node->blocks[i].last_used_tick <= oldest_tick) {
                oldest_tick = node->blocks[i].last_used_tick;
                chosen = (int32_t)i;
            }
        }
    }
    if (chosen < 0) {
        return false;
    }

    KvopsKvBlock *b = &node->blocks[chosen];
    if (b->state == KVOPS_BLOCK_FREE) {
        node->free_blocks--;
    } else if (b->state == KVOPS_BLOCK_CACHED_PREFIX) {
        node->cached_blocks--;
    }
    b->state = KVOPS_BLOCK_ACTIVE;
    b->req_id = req_id;
    b->prefix_hash = prefix_hash;
    b->prefix_slot = prefix_slot;
    b->last_used_tick = tick;
    node->active_blocks++;
    return true;
}

static void release_req_blocks(KvopsGpuNode *node,
                               uint32_t req_id,
                               bool retain_prefix,
                               uint32_t tick) {
    for (uint32_t i = 0u; i < node->total_blocks; ++i) {
        KvopsKvBlock *b = &node->blocks[i];
        if (b->state == KVOPS_BLOCK_ACTIVE && b->req_id == req_id) {
            node->active_blocks--;
            b->req_id = 0u;
            if (retain_prefix && b->prefix_hash != 0u) {
                b->state = KVOPS_BLOCK_CACHED_PREFIX;
                b->last_used_tick = tick;
                node->cached_blocks++;
            } else {
                b->state = KVOPS_BLOCK_FREE;
                b->prefix_hash = 0u;
                b->prefix_slot = 0u;
                b->last_used_tick = 0u;
                node->free_blocks++;
            }
        }
    }
}

static void clear_all_node_blocks(KvopsGpuNode *node) {
    memset(node->blocks, 0, sizeof(node->blocks));
    node->active_blocks = 0u;
    node->cached_blocks = 0u;
    node->free_blocks = node->total_blocks;
}

/* Preempt lowest-priority active request on node to free KV blocks */
static bool preempt_victim_on_node(KvopsSim *sim, KvopsGpuNode *node, uint32_t exclude_req_id) {
    int32_t victim_idx = -1;
    int32_t worst_score = -1;

    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        KvopsRequest *r = &sim->reqs[i];
        if (r->node_id != (int32_t)node->id) continue;
        if (r->id == exclude_req_id) continue;
        if (r->status != KVOPS_REQ_DECODING && r->status != KVOPS_REQ_PREFILLING) continue;
        if (r->blocks_held == 0u) continue;

        /* Prefer preempting low priority (P2 > P1 > P0), then most blocks held */
        int32_t score = (int32_t)r->priority * 10000 + (int32_t)r->blocks_held * 10;
        if (r->status == KVOPS_REQ_PREFILLING) score += 500;
        if (score > worst_score) {
            worst_score = score;
            victim_idx = (int32_t)i;
        }
    }

    if (victim_idx < 0) return false;

    KvopsRequest *v = &sim->reqs[victim_idx];
    release_req_blocks(node, v->id, false, sim->tick);
    v->blocks_held = 0u;
    v->prefilled_tokens = 0u;
    v->cached_prefix_tokens = 0u;
    v->status = KVOPS_REQ_QUEUED;
    v->node_id = -1;
    v->preempt_count++;

    node->oom_preemptions++;
    sim->metrics.total_preemptions++;
    sim->metrics.total_oom_events++;

    log_event(sim, 2, "OOM on GPU %u: preempted req #%u (P%u) to reclaim KV",
              node->id, v->id, (unsigned)v->priority);
    return true;
}

static bool ensure_req_blocks(KvopsSim *sim, KvopsGpuNode *node, KvopsRequest *req, uint32_t total_tokens) {
    uint32_t needed = tokens_to_blocks(total_tokens);
    uint32_t prefix_blocks = (req->prefix_hash != 0u) ? tokens_to_blocks(req->prefix_tokens) : 0u;

    while (req->blocks_held < needed) {
        uint32_t slot = req->blocks_held;
        uint32_t ph = (slot < prefix_blocks) ? req->prefix_hash : 0u;
        if (!alloc_one_block(node, req->id, ph, slot, sim->tick)) {
            if (!preempt_victim_on_node(sim, node, req->id)) {
                sim->metrics.total_oom_events++;
                return false;
            }
            if (!alloc_one_block(node, req->id, ph, slot, sim->tick)) {
                return false;
            }
        }
        req->blocks_held++;
    }
    return true;
}

/* --------------------------------------------------------------------------
 * Routing Logic
 * -------------------------------------------------------------------------- */

static bool node_can_accept_prefill(const KvopsGpuNode *n) {
    if (n->state == KVOPS_NODE_CRASHED || n->state == KVOPS_NODE_REBOOTING) return false;
    if (n->role == KVOPS_ROLE_DRAINING || n->role == KVOPS_ROLE_DECODE) return false;
    return true;
}

static bool node_can_accept_decode(const KvopsGpuNode *n) {
    if (n->state == KVOPS_NODE_CRASHED || n->state == KVOPS_NODE_REBOOTING) return false;
    if (n->role == KVOPS_ROLE_DRAINING || n->role == KVOPS_ROLE_PREFILL) return false;
    return true;
}

static int32_t pick_node_for_new_req(KvopsSim *sim, const KvopsRequest *req) {
    int32_t best = -1;

    /* Check if any dedicated PREFILL nodes are available */
    bool has_prefill_node = false;
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        if (sim->nodes[i].role == KVOPS_ROLE_PREFILL &&
            sim->nodes[i].state != KVOPS_NODE_CRASHED &&
            sim->nodes[i].state != KVOPS_NODE_REBOOTING) {
            has_prefill_node = true;
            break;
        }
    }

    if (sim->router_policy == KVOPS_ROUTER_ROUND_ROBIN) {
        for (uint32_t k = 0u; k < sim->num_nodes; ++k) {
            uint32_t idx = (sim->rr_cursor + k) % sim->num_nodes;
            if (node_can_accept_prefill(&sim->nodes[idx])) {
                sim->rr_cursor = (idx + 1u) % sim->num_nodes;
                return (int32_t)idx;
            }
        }
        return -1;
    }

    float best_score = -1e30f;
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        if (!node_can_accept_prefill(n)) continue;

        uint32_t avail_blocks = n->free_blocks + n->cached_blocks;
        float free_ratio = (float)avail_blocks / (float)n->total_blocks;
        float throttle_pen = (n->state == KVOPS_NODE_THROTTLED) ? 0.35f : 0.0f;
        float score = 0.0f;

        if (sim->router_policy == KVOPS_ROUTER_LEAST_KV) {
            score = free_ratio * 100.0f - (float)n->active_prefill_reqs * 4.0f - throttle_pen * 30.0f;
        } else if (sim->router_policy == KVOPS_ROUTER_PREFIX_AWARE) {
            uint32_t hit_tok = count_prefix_hits_on_node(n, req->prefix_hash, req->prefix_tokens);
            float hit_ratio = (req->prompt_tokens > 0u) ? ((float)hit_tok / (float)req->prompt_tokens) : 0.0f;
            /* Strong affinity for prefix hits unless node is near OOM */
            float oom_penalty = (free_ratio < 0.12f) ? 80.0f : 0.0f;
            score = hit_ratio * 90.0f + free_ratio * 45.0f -
                    (float)n->active_prefill_reqs * 5.0f - oom_penalty - throttle_pen * 25.0f;
        } else { /* KVOPS_ROUTER_DISAGGREGATED */
            uint32_t hit_tok = count_prefix_hits_on_node(n, req->prefix_hash, req->prefix_tokens);
            float hit_ratio = (req->prompt_tokens > 0u) ? ((float)hit_tok / (float)req->prompt_tokens) : 0.0f;
            float role_bonus = (n->role == KVOPS_ROLE_PREFILL) ? 120.0f : (has_prefill_node ? 0.0f : 40.0f);
            float oom_penalty = (free_ratio < 0.10f) ? 90.0f : 0.0f;
            score = role_bonus + hit_ratio * 70.0f + free_ratio * 40.0f -
                    (float)n->active_prefill_reqs * 6.0f - oom_penalty - throttle_pen * 30.0f;
        }

        if (score > best_score) {
            best_score = score;
            best = (int32_t)i;
        }
    }
    return best;
}

static int32_t pick_decode_node_for_handoff(KvopsSim *sim, uint32_t needed_blocks, int32_t exclude_node) {
    int32_t best = -1;
    float best_score = -1e30f;

    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        if ((int32_t)i == exclude_node) continue;
        if (!node_can_accept_decode(n)) continue;

        uint32_t avail = n->free_blocks + n->cached_blocks;
        if (avail < needed_blocks + 2u) continue;

        float role_bonus = (n->role == KVOPS_ROLE_DECODE) ? 100.0f : 20.0f;
        float free_ratio = (float)avail / (float)n->total_blocks;
        float batch_load = (float)n->active_decode_reqs / (float)(n->max_decode_batch_bw > 0 ? n->max_decode_batch_bw : 1);
        float throttle_pen = (n->state == KVOPS_NODE_THROTTLED) ? 35.0f : 0.0f;
        float score = role_bonus + free_ratio * 60.0f - batch_load * 50.0f - throttle_pen;

        if (score > best_score) {
            best_score = score;
            best = (int32_t)i;
        }
    }
    return best;
}

/* --------------------------------------------------------------------------
 * Initialization & Request Spawning
 * -------------------------------------------------------------------------- */

void kvops_sim_init(KvopsSim *sim, int32_t scenario_id, uint64_t seed) {
    memset(sim, 0, sizeof(*sim));
    sim->seed = seed;
    sim->scenario_id = scenario_id;
    sim->next_req_id = 1u;
    sim->hourly_gpu_cost_usd = 2.50f;
    rng_seed(sim, seed);

    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        sim->reqs[i].node_id = -1;
        sim->reqs[i].transfer_dst_node = -1;
    }

    kvops_scenario_setup(sim, scenario_id);

    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        sim->nodes[i].id = i;
        recount_node_blocks(&sim->nodes[i]);
    }
    kvops_sim_update_metrics(sim);
}

bool kvops_sim_spawn_request(KvopsSim *sim,
                             KvopsWorkloadClass workload,
                             uint32_t prompt_tokens,
                             uint32_t target_output_tokens,
                             uint32_t prefix_hash,
                             uint32_t prefix_tokens) {
    sim->metrics.total_arrived++;

    /* Load-shedding admission control */
    if (sim->shed_policy == KVOPS_SHED_BATCH_P2 && workload == KVOPS_WORKLOAD_BATCH) {
        sim->metrics.total_dropped++;
        return false;
    }
    if (sim->shed_policy == KVOPS_SHED_ONLY_CHAT && workload != KVOPS_WORKLOAD_CHAT) {
        sim->metrics.total_dropped++;
        return false;
    }

    /* Find an empty or finished slot */
    int32_t slot = -1;
    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        KvopsReqStatus st = sim->reqs[i].status;
        if (st == KVOPS_REQ_EMPTY || st == KVOPS_REQ_COMPLETED ||
            st == KVOPS_REQ_DROPPED || st == KVOPS_REQ_TIMED_OUT) {
            slot = (int32_t)i;
            break;
        }
    }
    if (slot < 0) {
        sim->metrics.total_dropped++;
        return false;
    }

    KvopsRequest *r = &sim->reqs[slot];
    memset(r, 0, sizeof(*r));
    r->id = sim->next_req_id++;
    r->workload = workload;
    r->priority = (uint8_t)workload; /* 0=CHAT, 1=AGENT, 2=BATCH */
    r->status = KVOPS_REQ_QUEUED;
    r->node_id = -1;
    r->transfer_dst_node = -1;
    r->prompt_tokens = prompt_tokens;
    r->target_output_tokens = target_output_tokens ? target_output_tokens : 1u;
    r->prefix_hash = prefix_hash;
    r->prefix_tokens = (prefix_tokens <= prompt_tokens) ? prefix_tokens : prompt_tokens;
    r->arrival_tick = sim->tick;

    if (workload == KVOPS_WORKLOAD_CHAT) {
        r->slo_ttft_ms = 400u;
        r->slo_tpot_ms = 55u;
    } else if (workload == KVOPS_WORKLOAD_AGENT) {
        r->slo_ttft_ms = 1200u;
        r->slo_tpot_ms = 75u;
    } else {
        r->slo_ttft_ms = 4000u;
        r->slo_tpot_ms = 120u;
    }

    return true;
}

/* --------------------------------------------------------------------------
 * Control Actions
 * -------------------------------------------------------------------------- */

bool kvops_sim_apply_action(KvopsSim *sim, KvopsAction action) {
    if (sim->done) return false;
    if (action.type == KVOPS_ACT_NOOP) return true;

    switch (action.type) {
    case KVOPS_ACT_SET_ROUTER: {
        if (action.arg0 < 0 || action.arg0 > KVOPS_ROUTER_DISAGGREGATED) return false;
        sim->router_policy = (KvopsRouterPolicy)action.arg0;
        sim->metrics.actions_taken++;
        log_event(sim, 0, "Router policy -> %s", kvops_router_str(sim->router_policy));
        return true;
    }
    case KVOPS_ACT_SET_NODE_ROLE: {
        if (action.arg0 < 0 || (uint32_t)action.arg0 >= sim->num_nodes) return false;
        if (action.arg1 < 0 || action.arg1 > KVOPS_ROLE_DRAINING) return false;
        KvopsGpuNode *n = &sim->nodes[action.arg0];
        n->role = (KvopsNodeRole)action.arg1;
        sim->metrics.actions_taken++;
        log_event(sim, 0, "GPU %u role -> %s", n->id, kvops_role_str(n->role));
        return true;
    }
    case KVOPS_ACT_SET_BATCH_CAP: {
        if (action.arg0 < 0 || (uint32_t)action.arg0 >= sim->num_nodes) return false;
        if (action.arg1 < 256 || action.arg1 > 8192) return false;
        KvopsGpuNode *n = &sim->nodes[action.arg0];
        n->prefill_chunk_cap = (uint32_t)action.arg1;
        sim->metrics.actions_taken++;
        log_event(sim, 0, "GPU %u prefill chunk cap -> %u tok", n->id, n->prefill_chunk_cap);
        return true;
    }
    case KVOPS_ACT_SET_LOAD_SHED: {
        if (action.arg0 < 0 || action.arg0 > KVOPS_SHED_ONLY_CHAT) return false;
        sim->shed_policy = (KvopsShedPolicy)action.arg0;
        sim->metrics.actions_taken++;
        log_event(sim, 1, "Load shedding -> %s", kvops_shed_str(sim->shed_policy));
        return true;
    }
    case KVOPS_ACT_EVICT_PREFIX: {
        if (action.arg0 < 0 || (uint32_t)action.arg0 >= sim->num_nodes) return false;
        KvopsGpuNode *n = &sim->nodes[action.arg0];
        uint32_t evicted = 0u;
        for (uint32_t i = 0u; i < n->total_blocks; ++i) {
            if (n->blocks[i].state == KVOPS_BLOCK_CACHED_PREFIX) {
                n->blocks[i].state = KVOPS_BLOCK_FREE;
                n->blocks[i].prefix_hash = 0u;
                n->blocks[i].prefix_slot = 0u;
                n->blocks[i].last_used_tick = 0u;
                evicted++;
            }
        }
        recount_node_blocks(n);
        sim->metrics.actions_taken++;
        log_event(sim, 0, "GPU %u evicted %u cached prefix blocks", n->id, evicted);
        return true;
    }
    case KVOPS_ACT_MIGRATE_HEAVIEST: {
        if (action.arg0 < 0 || (uint32_t)action.arg0 >= sim->num_nodes) return false;
        if (action.arg1 < 0 || (uint32_t)action.arg1 >= sim->num_nodes) return false;
        if (action.arg0 == action.arg1) return false;
        KvopsGpuNode *src = &sim->nodes[action.arg0];
        KvopsGpuNode *dst = &sim->nodes[action.arg1];
        if (!node_can_accept_decode(dst)) return false;

        int32_t best_idx = -1;
        uint32_t max_blocks = 0u;
        for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
            KvopsRequest *r = &sim->reqs[i];
            if (r->node_id == (int32_t)src->id &&
                r->status == KVOPS_REQ_DECODING &&
                r->blocks_held > max_blocks) {
                max_blocks = r->blocks_held;
                best_idx = (int32_t)i;
            }
        }
        if (best_idx < 0) return false;

        KvopsRequest *r = &sim->reqs[best_idx];
        if (dst->free_blocks + dst->cached_blocks < r->blocks_held + 2u) return false;

        r->status = KVOPS_REQ_TRANSFERRING_KV;
        r->transfer_dst_node = (int32_t)dst->id;
        r->transfer_ticks_left = 2u + (sim->nvlink_congestion_ticks > 0u ? 3u : 0u);
        sim->metrics.total_migrations++;
        sim->metrics.actions_taken++;
        log_event(sim, 0, "Migrating req #%u (%u KV blocks) GPU %u -> GPU %u",
                  r->id, r->blocks_held, src->id, dst->id);
        return true;
    }
    case KVOPS_ACT_REBOOT_NODE: {
        if (action.arg0 < 0 || (uint32_t)action.arg0 >= sim->num_nodes) return false;
        KvopsGpuNode *n = &sim->nodes[action.arg0];
        if (n->state == KVOPS_NODE_REBOOTING) return false;

        /* Re-queue any stranded requests on this node */
        for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
            KvopsRequest *r = &sim->reqs[i];
            if (r->node_id == (int32_t)n->id &&
                (r->status == KVOPS_REQ_PREFILLING ||
                 r->status == KVOPS_REQ_DECODING ||
                 r->status == KVOPS_REQ_TRANSFERRING_KV)) {
                r->status = KVOPS_REQ_QUEUED;
                r->node_id = -1;
                r->transfer_dst_node = -1;
                r->prefilled_tokens = 0u;
                r->cached_prefix_tokens = 0u;
                r->blocks_held = 0u;
                r->preempt_count++;
            }
        }
        clear_all_node_blocks(n);
        n->state = KVOPS_NODE_REBOOTING;
        n->reboot_ticks_left = 40u; /* 2.0 seconds reboot recovery */
        n->throttle_ticks_left = 0u;
        sim->metrics.actions_taken++;
        log_event(sim, 1, "Rebooting GPU %u (back online in 2.0s)", n->id);
        return true;
    }
    default:
        return false;
    }
}

/* --------------------------------------------------------------------------
 * Metrics & Percentile Computation
 * -------------------------------------------------------------------------- */

static int cmp_u32(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua > ub) - (ua < ub);
}

static float compute_p95(const uint32_t *samples, uint32_t count) {
    if (count == 0u) return 0.0f;
    uint32_t n = (count < KVOPS_LATENCY_SAMPLES) ? count : KVOPS_LATENCY_SAMPLES;
    uint32_t tmp[KVOPS_LATENCY_SAMPLES];
    memcpy(tmp, samples, n * sizeof(uint32_t));
    qsort(tmp, n, sizeof(uint32_t), cmp_u32);
    uint32_t idx = (uint32_t)((double)(n - 1u) * 0.95);
    return (float)tmp[idx];
}

static void record_ttft(KvopsSim *sim, uint32_t ttft_ms) {
    sim->ttft_samples_ms[sim->ttft_sample_count % KVOPS_LATENCY_SAMPLES] = ttft_ms;
    sim->ttft_sample_count++;
    sim->sum_ttft_ms += (double)ttft_ms;
}

static void record_tpot(KvopsSim *sim, uint32_t tpot_ms) {
    sim->tpot_samples_ms[sim->tpot_sample_count % KVOPS_LATENCY_SAMPLES] = tpot_ms;
    sim->tpot_sample_count++;
    sim->sum_tpot_ms += (double)tpot_ms;
}

void kvops_sim_update_metrics(KvopsSim *sim) {
    KvopsMetrics *m = &sim->metrics;
    m->avg_ttft_ms = (sim->ttft_sample_count > 0u)
                         ? (float)(sim->sum_ttft_ms / (double)sim->ttft_sample_count)
                         : 0.0f;
    m->avg_tpot_ms = (sim->tpot_sample_count > 0u)
                         ? (float)(sim->sum_tpot_ms / (double)sim->tpot_sample_count)
                         : 0.0f;
    m->p95_ttft_ms = compute_p95(sim->ttft_samples_ms, sim->ttft_sample_count);
    m->p95_tpot_ms = compute_p95(sim->tpot_samples_ms, sim->tpot_sample_count);

    uint32_t resolved = m->total_completed + m->total_dropped + m->total_timed_out;
    m->slo_compliance_pct = (resolved > 0u)
                                ? (100.0f * (float)m->slo_met / (float)resolved)
                                : 100.0f;

    m->prefix_cache_hit_pct = (m->total_prompt_tokens > 0u)
                                  ? (100.0f * (float)m->total_prefix_hit_tokens /
                                     (float)m->total_prompt_tokens)
                                  : 0.0f;

    float elapsed_s = (float)(sim->tick * KVOPS_TICK_MS) / 1000.0f;
    m->throughput_tok_s = (elapsed_s > 0.05f)
                              ? ((float)m->total_output_tokens / elapsed_s)
                              : 0.0f;

    float gpu_hours = ((float)sim->num_nodes * elapsed_s) / 3600.0f;
    float total_usd = gpu_hours * sim->hourly_gpu_cost_usd;
    m->cost_per_1m_out_usd = (m->total_output_tokens > 100u)
                                 ? (total_usd * 1000000.0f / (float)m->total_output_tokens)
                                 : 0.0f;

    /* Composite 0..1000 score:
     *   650 pts: SLO compliance
     *   200 pts: Output throughput normalized against cluster capacity
     *   100 pts: Prefix-cache efficiency
     *    50 pts: Stability (penalizes preemptions & OOMs)
     */
    float slo_pts = 650.0f * (m->slo_compliance_pct / 100.0f);
    float target_tps = (float)sim->num_nodes * 180.0f;
    float tps_ratio = (target_tps > 0.0f) ? (m->throughput_tok_s / target_tps) : 0.0f;
    if (tps_ratio > 1.0f) tps_ratio = 1.0f;
    float tps_pts = 200.0f * tps_ratio;
    float cache_pts = 100.0f * (m->prefix_cache_hit_pct / 100.0f);
    float stab_pen = (float)m->total_preemptions * 3.5f + (float)m->total_timed_out * 5.0f;
    float stab_pts = 50.0f - stab_pen;
    if (stab_pts < 0.0f) stab_pts = 0.0f;

    float score = slo_pts + tps_pts + cache_pts + stab_pts;
    if (score < 0.0f) score = 0.0f;
    if (score > 1000.0f) score = 1000.0f;
    m->composite_score = score;
}

/* --------------------------------------------------------------------------
 * Single Simulation Tick (50 ms)
 * -------------------------------------------------------------------------- */

void kvops_sim_step(KvopsSim *sim) {
    if (sim->done) return;

    sim->tick++;
    if (sim->nvlink_congestion_ticks > 0u) {
        sim->nvlink_congestion_ticks--;
    }

    /* 1. Scenario traffic & incident injection */
    kvops_scenario_tick(sim);

    /* 2. Node timers (reboot recovery, thermal cooldown) */
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        KvopsGpuNode *n = &sim->nodes[i];
        n->active_prefill_reqs = 0u;
        n->active_decode_reqs = 0u;
        n->queued_reqs = 0u;
        n->utilization = 0.0f;
        n->last_tpot_ms = 0.0f;

        if (n->state == KVOPS_NODE_REBOOTING) {
            if (n->reboot_ticks_left > 0u) n->reboot_ticks_left--;
            if (n->reboot_ticks_left == 0u) {
                n->state = KVOPS_NODE_HEALTHY;
                log_event(sim, 0, "GPU %u online (HEALTHY)", n->id);
            }
        } else if (n->state == KVOPS_NODE_THROTTLED) {
            if (n->throttle_ticks_left > 0u) {
                n->throttle_ticks_left--;
                if (n->throttle_ticks_left == 0u) {
                    n->state = KVOPS_NODE_HEALTHY;
                    log_event(sim, 0, "GPU %u thermal throttle cleared", n->id);
                }
            }
        }
    }

    /* 3. Handle crashed nodes: detach any in-flight requests back to queue */
    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        KvopsRequest *r = &sim->reqs[i];
        if (r->node_id >= 0 &&
            (r->status == KVOPS_REQ_PREFILLING ||
             r->status == KVOPS_REQ_DECODING ||
             r->status == KVOPS_REQ_TRANSFERRING_KV)) {
            KvopsGpuNode *n = &sim->nodes[r->node_id];
            if (n->state == KVOPS_NODE_CRASHED) {
                r->status = KVOPS_REQ_QUEUED;
                r->node_id = -1;
                r->transfer_dst_node = -1;
                r->prefilled_tokens = 0u;
                r->cached_prefix_tokens = 0u;
                r->blocks_held = 0u;
                r->preempt_count++;
            }
        }
    }

    /* Count current active loads before routing */
    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        const KvopsRequest *r = &sim->reqs[i];
        if (r->node_id < 0) continue;
        KvopsGpuNode *n = &sim->nodes[r->node_id];
        if (r->status == KVOPS_REQ_PREFILLING) n->active_prefill_reqs++;
        else if (r->status == KVOPS_REQ_DECODING) n->active_decode_reqs++;
    }

    /* 4. Route QUEUED requests (highest priority first) */
    for (uint8_t prio = 0u; prio <= 2u; ++prio) {
        for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
            KvopsRequest *r = &sim->reqs[i];
            if (r->status != KVOPS_REQ_QUEUED || r->priority != prio) continue;

            /* Timeout check while waiting in queue */
            uint32_t wait_ms = (sim->tick - r->arrival_tick) * KVOPS_TICK_MS;
            if (wait_ms > r->slo_ttft_ms * 5u + 2000u) {
                r->status = KVOPS_REQ_TIMED_OUT;
                sim->metrics.total_timed_out++;
                continue;
            }

            int32_t nid = pick_node_for_new_req(sim, r);
            if (nid < 0) continue;

            KvopsGpuNode *n = &sim->nodes[nid];
            /* Require minimal free/evictable headroom before admitting */
            uint32_t init_blocks = tokens_to_blocks(r->prompt_tokens);
            if (init_blocks > n->total_blocks / 2u) init_blocks = n->total_blocks / 2u;
            if (n->free_blocks + n->cached_blocks < 2u) continue;

            r->node_id = nid;
            r->status = KVOPS_REQ_PREFILLING;

            /* Automatic prefix-cache lookup */
            uint32_t hit_tok = count_prefix_hits_on_node(n, r->prefix_hash, r->prefix_tokens);
            r->cached_prefix_tokens = hit_tok;
            r->prefilled_tokens = hit_tok;
            touch_prefix_on_node(n, r->prefix_hash, sim->tick);

            sim->metrics.total_prompt_tokens += r->prompt_tokens;
            sim->metrics.total_prefix_hit_tokens += hit_tok;
            n->active_prefill_reqs++;
        }
    }

    /* 5. Advance KV transfers (PREFILL -> DECODE or manual migrations) */
    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        KvopsRequest *r = &sim->reqs[i];
        if (r->status != KVOPS_REQ_TRANSFERRING_KV) continue;

        if (r->transfer_ticks_left > 0u) {
            r->transfer_ticks_left--;
        }
        if (r->transfer_ticks_left == 0u) {
            KvopsGpuNode *src = &sim->nodes[r->node_id];
            int32_t dst_id = r->transfer_dst_node;
            if (dst_id < 0 || !node_can_accept_decode(&sim->nodes[dst_id])) {
                dst_id = pick_decode_node_for_handoff(sim, r->blocks_held, r->node_id);
            }
            if (dst_id < 0) {
                /* Wait one more tick if all decode nodes busy */
                r->transfer_ticks_left = 1u;
                continue;
            }

            KvopsGpuNode *dst = &sim->nodes[dst_id];
            release_req_blocks(src, r->id, true, sim->tick);
            r->blocks_held = 0u;
            r->node_id = dst_id;
            r->transfer_dst_node = -1;

            uint32_t total_tok = r->prompt_tokens + r->decoded_tokens;
            if (!ensure_req_blocks(sim, dst, r, total_tok)) {
                r->status = KVOPS_REQ_QUEUED;
                r->node_id = -1;
                r->prefilled_tokens = 0u;
                r->preempt_count++;
            } else {
                r->status = KVOPS_REQ_DECODING;
                dst->active_decode_reqs++;
            }
        }
    }

    /* 6. Per-node execution: Chunked Prefill + Memory-BW-Bounded Decode */
    for (uint32_t nid = 0u; nid < sim->num_nodes; ++nid) {
        KvopsGpuNode *n = &sim->nodes[nid];
        if (n->state == KVOPS_NODE_CRASHED || n->state == KVOPS_NODE_REBOOTING) {
            continue;
        }

        float speed_mult = (n->state == KVOPS_NODE_THROTTLED) ? 0.60f : 1.0f;
        uint32_t eff_prefill_cap = (uint32_t)((float)n->base_prefill_tok_per_tick * speed_mult);
        uint32_t chunk_budget = (n->prefill_chunk_cap < eff_prefill_cap)
                                    ? n->prefill_chunk_cap
                                    : eff_prefill_cap;
        if (chunk_budget < 128u) chunk_budget = 128u;

        /* 6a. Execute prefill chunks (highest priority first; drain in-flight prefills even if switched to DECODE) */
        uint32_t prefill_used = 0u;
        if (n->role != KVOPS_ROLE_DECODE || n->active_prefill_reqs > 0u) {
            for (uint8_t prio = 0u; prio <= 2u && prefill_used < chunk_budget; ++prio) {
                for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS && prefill_used < chunk_budget; ++i) {
                    KvopsRequest *r = &sim->reqs[i];
                    if (r->node_id != (int32_t)nid ||
                        r->status != KVOPS_REQ_PREFILLING ||
                        r->priority != prio) {
                        continue;
                    }
                    uint32_t rem = (r->prompt_tokens > r->prefilled_tokens)
                                       ? (r->prompt_tokens - r->prefilled_tokens)
                                       : 0u;
                    uint32_t step_tok = chunk_budget - prefill_used;
                    if (step_tok > rem) step_tok = rem;

                    uint32_t next_prefilled = r->prefilled_tokens + step_tok;
                    if (!ensure_req_blocks(sim, n, r, next_prefilled)) {
                        /* Could not allocate even after preemption: defer */
                        continue;
                    }
                    r->prefilled_tokens = next_prefilled;
                    prefill_used += step_tok;

                    if (r->prefilled_tokens >= r->prompt_tokens) {
                        /* Prefill finished! Either hand off (if dedicated PREFILL) or start decoding */
                        if (n->role == KVOPS_ROLE_PREFILL) {
                            int32_t dst = pick_decode_node_for_handoff(sim, r->blocks_held, (int32_t)nid);
                            if (dst >= 0) {
                                r->status = KVOPS_REQ_TRANSFERRING_KV;
                                r->transfer_dst_node = dst;
                                r->transfer_ticks_left = 1u + (sim->nvlink_congestion_ticks > 0u ? 4u : 0u);
                            } else {
                                /* Fallback: stay queued in transfer wait until a decode node opens */
                                r->status = KVOPS_REQ_TRANSFERRING_KV;
                                r->transfer_dst_node = -1;
                                r->transfer_ticks_left = 1u;
                            }
                        } else {
                            r->status = KVOPS_REQ_DECODING;
                            n->active_decode_reqs++;
                        }
                    }
                }
            }
        }

        /* 6b. Compute prefill-decode interference fraction */
        float prefill_frac = (eff_prefill_cap > 0u)
                                 ? ((float)prefill_used / (float)eff_prefill_cap)
                                 : 0.0f;
        if (prefill_frac > 1.0f) prefill_frac = 1.0f;

        /* On HYBRID nodes, heavy prefill chunks directly stall co-located decode */
        float decode_time_frac = (n->role == KVOPS_ROLE_DECODE)
                                     ? 1.0f
                                     : (1.0f - 0.85f * prefill_frac);
        if (decode_time_frac < 0.15f) decode_time_frac = 0.15f;

        /* 6c. Execute decode step for all DECODING requests on this node */
        uint32_t decoding_count = 0u;
        for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
            if (sim->reqs[i].node_id == (int32_t)nid &&
                sim->reqs[i].status == KVOPS_REQ_DECODING) {
                decoding_count++;
            }
        }
        n->active_decode_reqs = decoding_count;

        if (decoding_count > 0u) {
            /* Memory-bandwidth saturation roofline */
            float bw_eff = speed_mult;
            if (decoding_count > n->max_decode_batch_bw) {
                bw_eff *= (float)n->max_decode_batch_bw / (float)decoding_count;
            }
            /* Base decode speed: 1.45 tok / 50ms tick (~29 tok/s, ~34.5ms TPOT) */
            float tok_per_tick = 1.45f * bw_eff * decode_time_frac;
            if (tok_per_tick < 0.08f) tok_per_tick = 0.08f;
            n->last_tpot_ms = (float)KVOPS_TICK_MS / tok_per_tick;

            for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
                KvopsRequest *r = &sim->reqs[i];
                if (r->node_id != (int32_t)nid || r->status != KVOPS_REQ_DECODING) continue;

                r->decode_progress += tok_per_tick;
                uint32_t gen = (uint32_t)r->decode_progress;
                if (gen > 0u) {
                    r->decode_progress -= (float)gen;
                    if (r->decoded_tokens == 0u) {
                        r->first_token_tick = sim->tick;
                        uint32_t ttft_ms = (sim->tick - r->arrival_tick) * KVOPS_TICK_MS;
                        record_ttft(sim, ttft_ms);
                    }
                    uint32_t next_dec = r->decoded_tokens + gen;
                    if (next_dec > r->target_output_tokens) {
                        gen = r->target_output_tokens - r->decoded_tokens;
                        next_dec = r->target_output_tokens;
                    }
                    if (!ensure_req_blocks(sim, n, r, r->prompt_tokens + next_dec)) {
                        continue;
                    }
                    r->decoded_tokens = next_dec;
                    sim->metrics.total_output_tokens += gen;

                    if (r->decoded_tokens >= r->target_output_tokens) {
                        r->status = KVOPS_REQ_COMPLETED;
                        r->finish_tick = sim->tick;
                        release_req_blocks(n, r->id, true, sim->tick);
                        r->blocks_held = 0u;
                        r->node_id = -1;

                        uint32_t ttft_ms = (r->first_token_tick - r->arrival_tick) * KVOPS_TICK_MS;
                        uint32_t dec_ticks = (r->finish_tick > r->first_token_tick)
                                                 ? (r->finish_tick - r->first_token_tick)
                                                 : 1u;
                        uint32_t tpot_ms = (dec_ticks * KVOPS_TICK_MS) /
                                           (r->decoded_tokens > 0u ? r->decoded_tokens : 1u);
                        record_tpot(sim, tpot_ms);

                        sim->metrics.total_completed++;
                        if (ttft_ms <= r->slo_ttft_ms && tpot_ms <= r->slo_tpot_ms) {
                            sim->metrics.slo_met++;
                        } else {
                            sim->metrics.slo_violated++;
                        }
                    }
                }
            }
        }

        /* Compute node utilization */
        float dec_util = (n->max_decode_batch_bw > 0u)
                             ? ((float)decoding_count / (float)n->max_decode_batch_bw)
                             : 0.0f;
        if (dec_util > 1.0f) dec_util = 1.0f;
        n->utilization = prefill_frac + (1.0f - prefill_frac) * dec_util;
        if (n->utilization > 1.0f) n->utilization = 1.0f;
        if (n->utilization > 0.05f) {
            sim->metrics.gpu_active_ticks++;
        }
    }

    /* 7. Refresh queue counts & metrics */
    uint32_t total_q = 0u;
    for (uint32_t i = 0u; i < KVOPS_MAX_ACTIVE_REQS; ++i) {
        if (sim->reqs[i].status == KVOPS_REQ_QUEUED) total_q++;
    }
    if (sim->num_nodes > 0u) {
        sim->nodes[0].queued_reqs = total_q;
    }

    if (sim->tick >= sim->max_ticks) {
        sim->done = true;
    }
    if (sim->done || (sim->tick % 10u == 0u)) {
        kvops_sim_update_metrics(sim);
    }
}

void kvops_sim_step_n(KvopsSim *sim, uint32_t n_ticks) {
    for (uint32_t i = 0u; i < n_ticks && !sim->done; ++i) {
        kvops_sim_step(sim);
    }
}

/* --------------------------------------------------------------------------
 * String Helpers
 * -------------------------------------------------------------------------- */

const char *kvops_role_str(KvopsNodeRole role) {
    switch (role) {
    case KVOPS_ROLE_HYBRID:   return "HYBRID";
    case KVOPS_ROLE_PREFILL:  return "PREFILL";
    case KVOPS_ROLE_DECODE:   return "DECODE";
    case KVOPS_ROLE_DRAINING: return "DRAINING";
    default:                  return "UNKNOWN";
    }
}

const char *kvops_node_state_str(KvopsNodeState state) {
    switch (state) {
    case KVOPS_NODE_HEALTHY:   return "HEALTHY";
    case KVOPS_NODE_THROTTLED: return "THROTTLED";
    case KVOPS_NODE_CRASHED:   return "CRASHED";
    case KVOPS_NODE_REBOOTING: return "REBOOTING";
    default:                   return "UNKNOWN";
    }
}

const char *kvops_router_str(KvopsRouterPolicy policy) {
    switch (policy) {
    case KVOPS_ROUTER_ROUND_ROBIN:   return "ROUND_ROBIN";
    case KVOPS_ROUTER_LEAST_KV:      return "LEAST_KV";
    case KVOPS_ROUTER_PREFIX_AWARE:  return "PREFIX_AWARE";
    case KVOPS_ROUTER_DISAGGREGATED: return "DISAGGREGATED";
    default:                         return "UNKNOWN";
    }
}

const char *kvops_shed_str(KvopsShedPolicy policy) {
    switch (policy) {
    case KVOPS_SHED_NONE:      return "NONE";
    case KVOPS_SHED_BATCH_P2:  return "SHED_P2";
    case KVOPS_SHED_ONLY_CHAT: return "CHAT_ONLY";
    default:                   return "UNKNOWN";
    }
}

const char *kvops_action_str(KvopsActionType type) {
    switch (type) {
    case KVOPS_ACT_NOOP:             return "NOOP";
    case KVOPS_ACT_SET_ROUTER:       return "SET_ROUTER";
    case KVOPS_ACT_SET_NODE_ROLE:    return "SET_NODE_ROLE";
    case KVOPS_ACT_SET_BATCH_CAP:    return "SET_BATCH_CAP";
    case KVOPS_ACT_SET_LOAD_SHED:    return "SET_LOAD_SHED";
    case KVOPS_ACT_EVICT_PREFIX:     return "EVICT_PREFIX";
    case KVOPS_ACT_MIGRATE_HEAVIEST: return "MIGRATE_HEAVIEST";
    case KVOPS_ACT_REBOOT_NODE:      return "REBOOT_NODE";
    default:                         return "UNKNOWN";
    }
}
