#ifndef KVOPS_REPLAY_H
#define KVOPS_REPLAY_H

#include "kvops_sim.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KVOPS_REPLAY_MAX_ACTIONS 4096u
#define KVOPS_REPLAY_REASON_LEN  160u
#define KVOPS_REPLAY_AGENT_LEN   64u

typedef struct {
    uint32_t    tick;
    KvopsAction action;
    bool        ok;
    char        reason[KVOPS_REPLAY_REASON_LEN];
} KvopsReplayEntry;

typedef struct {
    FILE    *fp;
    bool     active;
    char     agent_name[KVOPS_REPLAY_AGENT_LEN];
    uint32_t action_count;
} KvopsReplayWriter;

typedef struct {
    int32_t          scenario_id;
    char             scenario_name[KVOPS_MAX_SCENARIO_NAME];
    uint64_t         seed;
    char             agent_name[KVOPS_REPLAY_AGENT_LEN];
    uint32_t         entry_count;
    KvopsReplayEntry entries[KVOPS_REPLAY_MAX_ACTIONS];
    bool             has_expected_score;
    float            expected_score;
    uint32_t         expected_completed;
} KvopsReplayData;

/* Streaming JSONL replay writer */
bool kvops_replay_writer_open(KvopsReplayWriter *w,
                              const char *path,
                              const KvopsSim *sim,
                              const char *agent_name);

void kvops_replay_writer_record(KvopsReplayWriter *w,
                                uint32_t tick,
                                KvopsAction action,
                                bool ok,
                                const char *reason);

void kvops_replay_writer_close(KvopsReplayWriter *w, const KvopsSim *sim);

/* JSONL replay loader & deterministic verifier */
bool kvops_replay_load(const char *path, KvopsReplayData *out);

/* Re-simulate a loaded replay from tick 0 to max_ticks; fills sim */
void kvops_replay_execute(const KvopsReplayData *data, KvopsSim *sim);

#ifdef __cplusplus
}
#endif

#endif /* KVOPS_REPLAY_H */
