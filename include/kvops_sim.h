#ifndef KVOPS_SIM_H
#define KVOPS_SIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Configuration Constants
 * -------------------------------------------------------------------------- */

#define KVOPS_TICK_MS             50u   /* 50 ms per simulation tick (20 Hz) */
#define KVOPS_MAX_NODES           8u
#define KVOPS_BLOCKS_PER_NODE     256u  /* 16x16 visual VRAM heatmap grid */
#define KVOPS_TOKENS_PER_BLOCK    256u  /* 256 * 256 = 65,536 KV tokens/GPU */
#define KVOPS_MAX_ACTIVE_REQS     512u
#define KVOPS_MAX_EVENTS          64u
#define KVOPS_MAX_SCENARIO_NAME   32u
#define KVOPS_MAX_EVENT_MSG       128u

/* --------------------------------------------------------------------------
 * Enums
 * -------------------------------------------------------------------------- */

typedef enum {
    KVOPS_ROLE_HYBRID   = 0, /* Runs both chunked prefill and decode */
    KVOPS_ROLE_PREFILL  = 1, /* Dedicated prefill node -> transfers KV to decode */
    KVOPS_ROLE_DECODE   = 2, /* Dedicated decode node (no prefill interference) */
    KVOPS_ROLE_DRAINING = 3  /* Rejects new requests while draining active ones */
} KvopsNodeRole;

typedef enum {
    KVOPS_NODE_HEALTHY   = 0,
    KVOPS_NODE_THROTTLED = 1, /* Thermal/power throttle (~60% compute & BW) */
    KVOPS_NODE_CRASHED   = 2, /* Xid fatal fault; requires explicit reboot */
    KVOPS_NODE_REBOOTING = 3  /* Recovering; returns to HEALTHY after timer */
} KvopsNodeState;

typedef enum {
    KVOPS_BLOCK_FREE          = 0,
    KVOPS_BLOCK_ACTIVE        = 1, /* Owned by an in-flight request */
    KVOPS_BLOCK_CACHED_PREFIX = 2  /* Retained prefix KV (LRU-evictable) */
} KvopsBlockState;

typedef enum {
    KVOPS_ROUTER_ROUND_ROBIN   = 0,
    KVOPS_ROUTER_LEAST_KV      = 1,
    KVOPS_ROUTER_PREFIX_AWARE  = 2,
    KVOPS_ROUTER_DISAGGREGATED = 3
} KvopsRouterPolicy;

typedef enum {
    KVOPS_SHED_NONE      = 0, /* Admit all workloads (P0, P1, P2) */
    KVOPS_SHED_BATCH_P2  = 1, /* Drop P2 batch requests at ingress */
    KVOPS_SHED_ONLY_CHAT = 2  /* Only admit P0 interactive chat */
} KvopsShedPolicy;

typedef enum {
    KVOPS_WORKLOAD_CHAT  = 0, /* P0: short prompt, tight TTFT & TPOT SLOs */
    KVOPS_WORKLOAD_AGENT = 1, /* P1: long shared-prefix prompt, medium SLO */
    KVOPS_WORKLOAD_BATCH = 2  /* P2: huge unique prompt, relaxed SLO */
} KvopsWorkloadClass;

typedef enum {
    KVOPS_REQ_EMPTY           = 0,
    KVOPS_REQ_QUEUED          = 1,
    KVOPS_REQ_PREFILLING      = 2,
    KVOPS_REQ_TRANSFERRING_KV = 3,
    KVOPS_REQ_DECODING        = 4,
    KVOPS_REQ_COMPLETED       = 5,
    KVOPS_REQ_DROPPED         = 6,
    KVOPS_REQ_TIMED_OUT       = 7
} KvopsReqStatus;

typedef enum {
    KVOPS_ACT_NOOP              = 0,
    KVOPS_ACT_SET_ROUTER        = 1, /* arg0 = KvopsRouterPolicy */
    KVOPS_ACT_SET_NODE_ROLE     = 2, /* arg0 = node_id, arg1 = KvopsNodeRole */
    KVOPS_ACT_SET_BATCH_CAP     = 3, /* arg0 = node_id, arg1 = max_prefill_chunk_tokens */
    KVOPS_ACT_SET_LOAD_SHED     = 4, /* arg0 = KvopsShedPolicy */
    KVOPS_ACT_EVICT_PREFIX      = 5, /* arg0 = node_id (flush cached prefix blocks) */
    KVOPS_ACT_MIGRATE_HEAVIEST  = 6, /* arg0 = src_node, arg1 = dst_node */
    KVOPS_ACT_REBOOT_NODE       = 7  /* arg0 = node_id */
} KvopsActionType;

/* --------------------------------------------------------------------------
 * Data Structures
 * -------------------------------------------------------------------------- */

typedef struct {
    KvopsActionType type;
    int32_t arg0;
    int32_t arg1;
} KvopsAction;

typedef struct {
    uint8_t  state;          /* KvopsBlockState */
    uint32_t req_id;         /* 0 if FREE or CACHED_PREFIX */
    uint32_t prefix_hash;    /* Non-zero if part of a shareable prefix */
    uint32_t prefix_slot;    /* Block index within the prefix [0..N) */
    uint32_t last_used_tick; /* For LRU eviction of CACHED_PREFIX blocks */
} KvopsKvBlock;

typedef struct {
    uint32_t id;
    KvopsNodeRole  role;
    KvopsNodeState state;

    /* Hardware performance profile (per 50ms tick) */
    uint32_t base_prefill_tok_per_tick; /* e.g., 1600 tok/50ms = 32k tok/s */
    uint32_t max_decode_batch_bw;       /* Soft BW knee before TPOT slows */
    uint32_t prefill_chunk_cap;         /* Tunable chunked-prefill cap (256..8192) */
    uint32_t total_blocks;              /* Usually KVOPS_BLOCKS_PER_NODE */

    /* Runtime state */
    uint32_t reboot_ticks_left;
    uint32_t throttle_ticks_left;
    uint32_t active_blocks;
    uint32_t cached_blocks;
    uint32_t free_blocks;
    uint32_t active_prefill_reqs;
    uint32_t active_decode_reqs;
    uint32_t queued_reqs;
    uint32_t oom_preemptions;
    float    utilization;        /* [0.0 .. 1.0] compute/BW busy fraction */
    float    last_tpot_ms;       /* Effective ms per decode token last tick */

    KvopsKvBlock blocks[KVOPS_BLOCKS_PER_NODE];
} KvopsGpuNode;

typedef struct {
    uint32_t id;
    KvopsWorkloadClass workload;
    uint8_t  priority;           /* 0 = highest (CHAT), 1 = AGENT, 2 = BATCH */
    KvopsReqStatus status;

    int32_t  node_id;            /* Currently assigned GPU, or -1 if unrouted */
    int32_t  transfer_dst_node;  /* Target decode GPU during KV transfer */
    uint32_t transfer_ticks_left;

    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens; /* Prompt tokens served from KV prefix cache */
    uint32_t prefilled_tokens;     /* Prompt tokens computed + cached so far */
    uint32_t target_output_tokens;
    uint32_t decoded_tokens;
    float    decode_progress;      /* Fractional token accumulator for sub-1 tok/tick */

    uint32_t prefix_hash;          /* 0 if unique unshareable prompt */
    uint32_t prefix_tokens;        /* Leading shareable prefix length */

    uint32_t arrival_tick;
    uint32_t first_token_tick;     /* 0 until first output token generated */
    uint32_t finish_tick;
    uint32_t slo_ttft_ms;
    uint32_t slo_tpot_ms;
    uint32_t preempt_count;
    uint32_t blocks_held;
} KvopsRequest;

typedef struct {
    uint32_t tick;
    uint8_t  severity; /* 0 = info, 1 = warn, 2 = critical */
    char     message[KVOPS_MAX_EVENT_MSG];
} KvopsEvent;

typedef struct {
    uint32_t total_arrived;
    uint32_t total_completed;
    uint32_t total_dropped;
    uint32_t total_timed_out;
    uint32_t slo_met;
    uint32_t slo_violated;
    uint32_t total_preemptions;
    uint32_t total_oom_events;
    uint32_t total_migrations;
    uint32_t actions_taken;

    uint64_t total_prompt_tokens;
    uint64_t total_prefix_hit_tokens;
    uint64_t total_output_tokens;
    uint64_t gpu_active_ticks;

    /* Latency aggregates */
    float    avg_ttft_ms;
    float    p95_ttft_ms;
    float    avg_tpot_ms;
    float    p95_tpot_ms;
    float    slo_compliance_pct;
    float    prefix_cache_hit_pct;
    float    throughput_tok_s;
    float    cost_per_1m_out_usd;
    float    composite_score; /* 0.0 .. 1000.0 */
} KvopsMetrics;

/* Internal latency ring buffer for exact p95 without dynamic allocation */
#define KVOPS_LATENCY_SAMPLES 2048u

typedef struct {
    /* Deterministic PRNG state (xoshiro128++) */
    uint32_t rng[4];
    uint64_t seed;

    /* Scenario metadata */
    int32_t  scenario_id;
    char     scenario_name[KVOPS_MAX_SCENARIO_NAME];
    uint32_t max_ticks;
    uint32_t tick;
    bool     done;

    /* Cluster configuration & state */
    uint32_t num_nodes;
    KvopsRouterPolicy router_policy;
    KvopsShedPolicy   shed_policy;
    uint32_t rr_cursor;
    uint32_t next_req_id;
    uint32_t nvlink_congestion_ticks; /* Extra KV transfer latency when > 0 */
    float    hourly_gpu_cost_usd;     /* e.g., $2.50/hr per GPU */

    KvopsGpuNode nodes[KVOPS_MAX_NODES];
    KvopsRequest reqs[KVOPS_MAX_ACTIVE_REQS];

    /* Rolling event log */
    KvopsEvent events[KVOPS_MAX_EVENTS];
    uint32_t   event_head;
    uint32_t   event_count;

    /* Latency sample ring buffers */
    uint32_t ttft_samples_ms[KVOPS_LATENCY_SAMPLES];
    uint32_t tpot_samples_ms[KVOPS_LATENCY_SAMPLES];
    uint32_t ttft_sample_count;
    uint32_t tpot_sample_count;

    /* Running accumulators & computed snapshot */
    double   sum_ttft_ms;
    double   sum_tpot_ms;
    KvopsMetrics metrics;
} KvopsSim;

/* --------------------------------------------------------------------------
 * Core API
 * -------------------------------------------------------------------------- */

/* Initialize simulation with a deterministic scenario and seed */
void kvops_sim_init(KvopsSim *sim, int32_t scenario_id, uint64_t seed);

/* Apply an operator/agent control action; returns true if valid & applied */
bool kvops_sim_apply_action(KvopsSim *sim, KvopsAction action);

/* Advance simulation by 1 tick (50 ms) */
void kvops_sim_step(KvopsSim *sim);

/* Advance simulation by N ticks (stops early if sim->done) */
void kvops_sim_step_n(KvopsSim *sim, uint32_t n_ticks);

/* Recompute metrics snapshot (also called automatically inside kvops_sim_step) */
void kvops_sim_update_metrics(KvopsSim *sim);

/* Spawn a request explicitly (used by scenario generators and tests) */
bool kvops_sim_spawn_request(KvopsSim *sim,
                             KvopsWorkloadClass workload,
                             uint32_t prompt_tokens,
                             uint32_t target_output_tokens,
                             uint32_t prefix_hash,
                             uint32_t prefix_tokens);

/* Deterministic PRNG helpers */
uint32_t kvops_rng_u32(KvopsSim *sim);
float    kvops_rng_f32(KvopsSim *sim); /* [0.0, 1.0) */

/* String helpers for CLI / MCP / UI */
const char *kvops_role_str(KvopsNodeRole role);
const char *kvops_node_state_str(KvopsNodeState state);
const char *kvops_router_str(KvopsRouterPolicy policy);
const char *kvops_shed_str(KvopsShedPolicy policy);
const char *kvops_action_str(KvopsActionType type);

#ifdef __cplusplus
}
#endif

#endif /* KVOPS_SIM_H */
