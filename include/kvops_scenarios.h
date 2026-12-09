#ifndef KVOPS_SCENARIOS_H
#define KVOPS_SCENARIOS_H

#include "kvops_sim.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    KVOPS_SCEN_STEADY_MIXED   = 0, /* Warmup: balanced chat + coding agent traffic */
    KVOPS_SCEN_AGENT_BURST    = 1, /* Heavy shared-prefix coding-agent storm */
    KVOPS_SCEN_PD_INTERFERE   = 2, /* Huge batch prefills destroying chat TPOT */
    KVOPS_SCEN_KV_OOM_CASCADE = 3, /* VRAM saturation -> OOM preemption domino */
    KVOPS_SCEN_XID_NODE_DEATH = 4, /* GPU Xid fatal crash + thermal throttle */
    KVOPS_SCEN_FULL_CHAOS     = 5, /* Boss level: escalating multi-incident gauntlet */
    KVOPS_SCEN_COUNT          = 6
} KvopsScenarioId;

typedef struct {
    KvopsScenarioId id;
    const char     *slug;
    const char     *title;
    const char     *description;
    uint32_t        num_nodes;
    uint32_t        max_ticks;
    uint32_t        blocks_per_node;
    uint32_t        base_prefill_tok_per_tick;
    uint32_t        max_decode_batch_bw;
} KvopsScenarioInfo;

const KvopsScenarioInfo *kvops_scenario_info(int32_t scenario_id);
int32_t kvops_scenario_find_by_slug(const char *slug);

/* Called once at init to configure topology and defaults */
void kvops_scenario_setup(KvopsSim *sim, int32_t scenario_id);

/* Called every tick inside kvops_sim_step to generate arrivals & incidents */
void kvops_scenario_tick(KvopsSim *sim);

#ifdef __cplusplus
}
#endif

#endif /* KVOPS_SCENARIOS_H */
