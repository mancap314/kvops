#include "kvops_replay.h"
#include "kvops_json.h"
#include "kvops_scenarios.h"

#include <stdio.h>
#include <string.h>

bool kvops_replay_writer_open(KvopsReplayWriter *w,
                              const char *path,
                              const KvopsSim *sim,
                              const char *agent_name) {
    memset(w, 0, sizeof(*w));
    if (!path || !*path) return false;

    FILE *fp = fopen(path, "w");
    if (!fp) return false;

    w->fp = fp;
    w->active = true;
    snprintf(w->agent_name, sizeof(w->agent_name), "%s",
             (agent_name && *agent_name) ? agent_name : "unknown");

    KvopsStrBuf sb;
    sb_init(&sb, 256u);
    sb_append_str(&sb, "{\"type\":\"header\",\"version\":1,\"scenario\":");
    sb_append_json_escaped(&sb, sim->scenario_name);
    char num[160];
    snprintf(num, sizeof(num), ",\"scenario_id\":%d,\"seed\":%llu,\"agent\":",
             sim->scenario_id, (unsigned long long)sim->seed);
    sb_append_str(&sb, num);
    sb_append_json_escaped(&sb, w->agent_name);
    sb_append_str(&sb, "}\n");

    fputs(sb.data, fp);
    fflush(fp);
    sb_free(&sb);
    return true;
}

void kvops_replay_writer_record(KvopsReplayWriter *w,
                                uint32_t tick,
                                KvopsAction action,
                                bool ok,
                                const char *reason) {
    if (!w || !w->active || !w->fp) return;

    KvopsStrBuf sb;
    sb_init(&sb, 256u);
    char head[192];
    snprintf(head, sizeof(head),
             "{\"type\":\"action\",\"tick\":%u,\"action\":\"%s\",\"action_id\":%d,"
             "\"arg0\":%d,\"arg1\":%d,\"ok\":%s,\"reason\":",
             tick,
             kvops_action_str(action.type),
             (int)action.type,
             action.arg0,
             action.arg1,
             ok ? "true" : "false");
    sb_append_str(&sb, head);
    sb_append_json_escaped(&sb, reason ? reason : "");
    sb_append_str(&sb, "}\n");

    fputs(sb.data, w->fp);
    fflush(w->fp);
    sb_free(&sb);
    w->action_count++;
}

void kvops_replay_writer_close(KvopsReplayWriter *w, const KvopsSim *sim) {
    if (!w || !w->active || !w->fp) return;

    if (sim) {
        const KvopsMetrics *m = &sim->metrics;
        fprintf(w->fp,
                "{\"type\":\"summary\",\"ticks\":%u,\"score\":%.2f,\"slo_pct\":%.2f,"
                "\"completed\":%u,\"dropped\":%u,\"timed_out\":%u,\"preemptions\":%u,"
                "\"p95_ttft_ms\":%.1f,\"p95_tpot_ms\":%.1f,\"prefix_hit_pct\":%.2f,"
                "\"throughput_tok_s\":%.2f,\"cost_per_1m_out_usd\":%.2f}\n",
                sim->tick,
                (double)m->composite_score,
                (double)m->slo_compliance_pct,
                m->total_completed,
                m->total_dropped,
                m->total_timed_out,
                m->total_preemptions,
                (double)m->p95_ttft_ms,
                (double)m->p95_tpot_ms,
                (double)m->prefix_cache_hit_pct,
                (double)m->throughput_tok_s,
                (double)m->cost_per_1m_out_usd);
    }
    fclose(w->fp);
    w->fp = NULL;
    w->active = false;
}

bool kvops_replay_load(const char *path, KvopsReplayData *out) {
    if (!path || !out) return false;
    memset(out, 0, sizeof(*out));
    out->scenario_id = -1;

    FILE *fp = fopen(path, "r");
    if (!fp) return false;

    char line[2048];
    bool got_header = false;
    while (fgets(line, sizeof(line), fp)) {
        const char *type_v = json_find_key(line, "type");
        if (!type_v) continue;
        char type_str[32];
        if (!json_parse_string(type_v, type_str, sizeof(type_str))) continue;

        if (strcmp(type_str, "header") == 0) {
            int64_t sid = -1, seed = 42;
            const char *v;
            if ((v = json_find_key(line, "scenario")) != NULL) {
                json_parse_string(v, out->scenario_name, sizeof(out->scenario_name));
            }
            if ((v = json_find_key(line, "scenario_id")) != NULL && json_parse_i64(v, &sid)) {
                out->scenario_id = (int32_t)sid;
            } else if (out->scenario_name[0]) {
                out->scenario_id = kvops_scenario_find_by_slug(out->scenario_name);
            }
            if ((v = json_find_key(line, "seed")) != NULL && json_parse_i64(v, &seed)) {
                out->seed = (uint64_t)seed;
            }
            if ((v = json_find_key(line, "agent")) != NULL) {
                json_parse_string(v, out->agent_name, sizeof(out->agent_name));
            }
            got_header = (out->scenario_id >= 0 && out->scenario_id < KVOPS_SCEN_COUNT);
        } else if (strcmp(type_str, "action") == 0) {
            if (out->entry_count >= KVOPS_REPLAY_MAX_ACTIONS) continue;
            KvopsReplayEntry *e = &out->entries[out->entry_count];
            memset(e, 0, sizeof(*e));
            int64_t tick = 0, aid = 0, a0 = 0, a1 = 0;
            bool ok = true;
            const char *v;
            if ((v = json_find_key(line, "tick")) != NULL) json_parse_i64(v, &tick);
            if ((v = json_find_key(line, "action_id")) != NULL) json_parse_i64(v, &aid);
            if ((v = json_find_key(line, "arg0")) != NULL) json_parse_i64(v, &a0);
            if ((v = json_find_key(line, "arg1")) != NULL) json_parse_i64(v, &a1);
            if ((v = json_find_key(line, "ok")) != NULL) json_parse_bool(v, &ok);
            if ((v = json_find_key(line, "reason")) != NULL) {
                json_parse_string(v, e->reason, sizeof(e->reason));
            }
            e->tick = (uint32_t)tick;
            e->action.type = (KvopsActionType)aid;
            e->action.arg0 = (int32_t)a0;
            e->action.arg1 = (int32_t)a1;
            e->ok = ok;
            out->entry_count++;
        } else if (strcmp(type_str, "summary") == 0) {
            double sc = 0.0;
            int64_t comp = 0;
            const char *v;
            if ((v = json_find_key(line, "score")) != NULL && json_parse_double(v, &sc)) {
                out->has_expected_score = true;
                out->expected_score = (float)sc;
            }
            if ((v = json_find_key(line, "completed")) != NULL && json_parse_i64(v, &comp)) {
                out->expected_completed = (uint32_t)comp;
            }
        }
    }

    fclose(fp);
    return got_header;
}

void kvops_replay_execute(const KvopsReplayData *data, KvopsSim *sim) {
    kvops_sim_init(sim, data->scenario_id, data->seed);
    uint32_t cursor = 0u;

    /* Apply any tick-0 actions before stepping */
    while (cursor < data->entry_count && data->entries[cursor].tick == 0u) {
        kvops_sim_apply_action(sim, data->entries[cursor].action);
        cursor++;
    }

    while (!sim->done) {
        kvops_sim_step(sim);
        while (cursor < data->entry_count && data->entries[cursor].tick == sim->tick) {
            kvops_sim_apply_action(sim, data->entries[cursor].action);
            cursor++;
        }
    }
    kvops_sim_update_metrics(sim);
}
