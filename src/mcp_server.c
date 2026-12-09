#include "kvops_json.h"
#include "kvops_replay.h"
#include "kvops_scenarios.h"
#include "kvops_sim.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Global MCP Session State (one active episode per stdio server process)
 * -------------------------------------------------------------------------- */

typedef struct {
    bool              initialized;
    bool              has_episode;
    KvopsSim          sim;
    KvopsReplayWriter replay;
    uint32_t          last_event_tick_seen;
    uint32_t          last_event_total_seen;
} McpSession;

static McpSession G_SESS;

/* --------------------------------------------------------------------------
 * Enum String <-> Int Parsers (accepts either integer or friendly enum name)
 * -------------------------------------------------------------------------- */

static bool str_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static bool parse_action_type(const char *val, KvopsActionType *out) {
    int64_t n = 0;
    if (json_parse_i64(val, &n) && n >= 0 && n <= KVOPS_ACT_REBOOT_NODE) {
        *out = (KvopsActionType)n;
        return true;
    }
    char s[64];
    if (!json_parse_string(val, s, sizeof(s))) return false;
    if (str_ieq(s, "NOOP"))             { *out = KVOPS_ACT_NOOP; return true; }
    if (str_ieq(s, "SET_ROUTER"))       { *out = KVOPS_ACT_SET_ROUTER; return true; }
    if (str_ieq(s, "SET_NODE_ROLE"))    { *out = KVOPS_ACT_SET_NODE_ROLE; return true; }
    if (str_ieq(s, "SET_BATCH_CAP"))    { *out = KVOPS_ACT_SET_BATCH_CAP; return true; }
    if (str_ieq(s, "SET_LOAD_SHED"))    { *out = KVOPS_ACT_SET_LOAD_SHED; return true; }
    if (str_ieq(s, "EVICT_PREFIX"))     { *out = KVOPS_ACT_EVICT_PREFIX; return true; }
    if (str_ieq(s, "MIGRATE_HEAVIEST")) { *out = KVOPS_ACT_MIGRATE_HEAVIEST; return true; }
    if (str_ieq(s, "REBOOT_NODE"))      { *out = KVOPS_ACT_REBOOT_NODE; return true; }
    return false;
}

static bool parse_arg_value(KvopsActionType type, int which, const char *val, int32_t *out) {
    if (!val) { *out = 0; return true; }
    int64_t n = 0;
    if (json_parse_i64(val, &n)) {
        *out = (int32_t)n;
        return true;
    }
    char s[64];
    if (!json_parse_string(val, s, sizeof(s))) return false;

    if (type == KVOPS_ACT_SET_ROUTER && which == 0) {
        if (str_ieq(s, "ROUND_ROBIN"))   { *out = KVOPS_ROUTER_ROUND_ROBIN; return true; }
        if (str_ieq(s, "LEAST_KV"))      { *out = KVOPS_ROUTER_LEAST_KV; return true; }
        if (str_ieq(s, "PREFIX_AWARE"))  { *out = KVOPS_ROUTER_PREFIX_AWARE; return true; }
        if (str_ieq(s, "DISAGGREGATED")) { *out = KVOPS_ROUTER_DISAGGREGATED; return true; }
    } else if (type == KVOPS_ACT_SET_NODE_ROLE && which == 1) {
        if (str_ieq(s, "HYBRID"))   { *out = KVOPS_ROLE_HYBRID; return true; }
        if (str_ieq(s, "PREFILL"))  { *out = KVOPS_ROLE_PREFILL; return true; }
        if (str_ieq(s, "DECODE"))   { *out = KVOPS_ROLE_DECODE; return true; }
        if (str_ieq(s, "DRAINING")) { *out = KVOPS_ROLE_DRAINING; return true; }
    } else if (type == KVOPS_ACT_SET_LOAD_SHED && which == 0) {
        if (str_ieq(s, "NONE"))      { *out = KVOPS_SHED_NONE; return true; }
        if (str_ieq(s, "SHED_P2"))   { *out = KVOPS_SHED_BATCH_P2; return true; }
        if (str_ieq(s, "CHAT_ONLY")) { *out = KVOPS_SHED_ONLY_CHAT; return true; }
    }

    /* Fallback: parse numeric strings (e.g. "1", "768") from strict JSON-Schema callers */
    if (s[0] != '\0') {
        char *end = NULL;
        long long v = strtoll(s, &end, 10);
        if (end && *end == '\0') {
            *out = (int32_t)v;
            return true;
        }
    }
    return false;
}

/* --------------------------------------------------------------------------
 * Telemetry Serialization
 * -------------------------------------------------------------------------- */

static void append_telemetry_json(KvopsStrBuf *sb, KvopsSim *sim) {
    kvops_sim_update_metrics(sim);
    const KvopsMetrics *m = &sim->metrics;

    char buf[512];
    snprintf(buf, sizeof(buf),
             "{\"scenario\":\"%s\",\"scenario_id\":%d,\"seed\":%llu,"
             "\"tick\":%u,\"max_ticks\":%u,\"elapsed_s\":%.2f,\"done\":%s,"
             "\"router\":\"%s\",\"shed_policy\":\"%s\",\"nvlink_congested\":%s,",
             sim->scenario_name,
             sim->scenario_id,
             (unsigned long long)sim->seed,
             sim->tick,
             sim->max_ticks,
             (double)(sim->tick * KVOPS_TICK_MS) / 1000.0,
             sim->done ? "true" : "false",
             kvops_router_str(sim->router_policy),
             kvops_shed_str(sim->shed_policy),
             (sim->nvlink_congestion_ticks > 0u) ? "true" : "false");
    sb_append_str(sb, buf);

    snprintf(buf, sizeof(buf),
             "\"metrics\":{\"score\":%.1f,\"slo_pct\":%.1f,\"p95_ttft_ms\":%.0f,"
             "\"p95_tpot_ms\":%.0f,\"prefix_hit_pct\":%.1f,\"throughput_tok_s\":%.1f,"
             "\"cost_per_1m_out_usd\":%.2f,\"completed\":%u,\"dropped\":%u,"
             "\"timed_out\":%u,\"preemptions\":%u,\"oom_events\":%u,\"actions_taken\":%u},",
             (double)m->composite_score,
             (double)m->slo_compliance_pct,
             (double)m->p95_ttft_ms,
             (double)m->p95_tpot_ms,
             (double)m->prefix_cache_hit_pct,
             (double)m->throughput_tok_s,
             (double)m->cost_per_1m_out_usd,
             m->total_completed,
             m->total_dropped,
             m->total_timed_out,
             m->total_preemptions,
             m->total_oom_events,
             m->actions_taken);
    sb_append_str(sb, buf);

    /* Per-GPU telemetry */
    sb_append_str(sb, "\"nodes\":[");
    for (uint32_t i = 0u; i < sim->num_nodes; ++i) {
        const KvopsGpuNode *n = &sim->nodes[i];
        if (i > 0u) sb_append_char(sb, ',');
        snprintf(buf, sizeof(buf),
                 "{\"id\":%u,\"role\":\"%s\",\"state\":\"%s\","
                 "\"kv_active\":%u,\"kv_cached\":%u,\"kv_free\":%u,\"kv_total\":%u,"
                 "\"prefill_reqs\":%u,\"decode_reqs\":%u,\"chunk_cap\":%u,"
                 "\"util_pct\":%.0f,\"tpot_ms\":%.1f,\"ooms\":%u,\"reboot_left\":%u}",
                 n->id,
                 kvops_role_str(n->role),
                 kvops_node_state_str(n->state),
                 n->active_blocks,
                 n->cached_blocks,
                 n->free_blocks,
                 n->total_blocks,
                 n->active_prefill_reqs,
                 n->active_decode_reqs,
                 n->prefill_chunk_cap,
                 (double)n->utilization * 100.0,
                 (double)n->last_tpot_ms,
                 n->oom_preemptions,
                 n->reboot_ticks_left);
        sb_append_str(sb, buf);
    }
    sb_append_str(sb, "],");

    /* Recent cluster events (last 10) */
    sb_append_str(sb, "\"recent_events\":[");
    uint32_t show = (sim->event_count < 10u) ? sim->event_count : 10u;
    uint32_t start = (sim->event_head + KVOPS_MAX_EVENTS - show) % KVOPS_MAX_EVENTS;
    for (uint32_t k = 0u; k < show; ++k) {
        const KvopsEvent *ev = &sim->events[(start + k) % KVOPS_MAX_EVENTS];
        if (k > 0u) sb_append_char(sb, ',');
        snprintf(buf, sizeof(buf), "{\"tick\":%u,\"severity\":%u,\"msg\":",
                 ev->tick, (unsigned)ev->severity);
        sb_append_str(sb, buf);
        sb_append_json_escaped(sb, ev->message);
        sb_append_char(sb, '}');
    }
    sb_append_str(sb, "]}");
}

/* --------------------------------------------------------------------------
 * JSON-RPC 2.0 Envelope Builders
 * -------------------------------------------------------------------------- */

static void send_rpc_result(const char *id_raw, const char *result_json) {
    KvopsStrBuf out;
    sb_init(&out, strlen(result_json) + 128u);
    sb_append_str(&out, "{\"jsonrpc\":\"2.0\",\"id\":");
    sb_append_str(&out, (id_raw && *id_raw) ? id_raw : "null");
    sb_append_str(&out, ",\"result\":");
    sb_append_str(&out, result_json);
    sb_append_str(&out, "}\n");
    fputs(out.data, stdout);
    fflush(stdout);
    sb_free(&out);
}

static void send_rpc_error(const char *id_raw, int code, const char *message) {
    KvopsStrBuf out;
    sb_init(&out, 256u);
    char head[128];
    snprintf(head, sizeof(head), "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":%d,\"message\":",
             (id_raw && *id_raw) ? id_raw : "null", code);
    sb_append_str(&out, head);
    sb_append_json_escaped(&out, message);
    sb_append_str(&out, "}}\n");
    fputs(out.data, stdout);
    fflush(stdout);
    sb_free(&out);
}

/* Wrap a tool payload string inside MCP CallToolResult content[] */
static void send_tool_result(const char *id_raw, const char *payload_text, bool is_error) {
    KvopsStrBuf res;
    sb_init(&res, strlen(payload_text) + 128u);
    sb_append_str(&res, "{\"content\":[{\"type\":\"text\",\"text\":");
    sb_append_json_escaped(&res, payload_text);
    sb_append_str(&res, "}],\"isError\":");
    sb_append_str(&res, is_error ? "true" : "false");
    sb_append_char(&res, '}');
    send_rpc_result(id_raw, res.data);
    sb_free(&res);
}

/* --------------------------------------------------------------------------
 * MCP Tool Dispatch
 * -------------------------------------------------------------------------- */

static void handle_tools_list(const char *id_raw) {
    static const char *TOOLS_JSON =
        "{\"tools\":["
        "{\"name\":\"list_scenarios\","
        "\"description\":\"List all available deterministic LLM serving incident scenarios.\","
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"

        "{\"name\":\"start_episode\","
        "\"description\":\"Start or reset a kvops cluster simulation episode. Returns initial cluster telemetry.\","
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
        "\"scenario\":{\"type\":\"string\",\"description\":\"Scenario slug (steady_mixed, agent_burst, pd_interference, kv_oom_cascade, xid_node_death, full_chaos) or id 0-5\"},"
        "\"seed\":{\"type\":\"integer\",\"description\":\"Deterministic PRNG seed (default 42)\"},"
        "\"agent_name\":{\"type\":\"string\",\"description\":\"Optional agent/model label stored in replay metadata\"},"
        "\"replay_path\":{\"type\":\"string\",\"description\":\"Optional file path to record a deterministic JSONL replay\"}"
        "},\"required\":[\"scenario\"]}},"

        "{\"name\":\"get_telemetry\","
        "\"description\":\"Inspect live GPU VRAM blocks, prefill/decode queues, node health, SLO compliance, P95 TTFT/TPOT, and recent incidents.\","
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"

        "{\"name\":\"apply_action\","
        "\"description\":\"Execute an operator control action on the live GPU cluster.\","
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
        "\"action\":{\"type\":\"string\",\"enum\":[\"SET_ROUTER\",\"SET_NODE_ROLE\",\"SET_BATCH_CAP\",\"SET_LOAD_SHED\",\"EVICT_PREFIX\",\"MIGRATE_HEAVIEST\",\"REBOOT_NODE\"]},"
        "\"arg0\":{\"description\":\"Primary argument: router policy (ROUND_ROBIN|LEAST_KV|PREFIX_AWARE|DISAGGREGATED), load shed policy (NONE|SHED_P2|CHAT_ONLY), or node_id integer\"},"
        "\"arg1\":{\"description\":\"Secondary argument: node role (HYBRID|PREFILL|DECODE|DRAINING), prefill chunk cap (256-8192), or destination node_id\"},"
        "\"reason\":{\"type\":\"string\",\"description\":\"Brief rationale logged into the replay timeline\"}"
        "},\"required\":[\"action\"]}},"

        "{\"name\":\"step\","
        "\"description\":\"Advance the simulation by N ticks (1 tick = 50ms; default 20 ticks = 1.0s) and return updated telemetry.\","
        "\"inputSchema\":{\"type\":\"object\",\"properties\":{"
        "\"ticks\":{\"type\":\"integer\",\"description\":\"Number of 50ms ticks to advance (1..400, default 20)\"}"
        "}}}"
        "]}";
    send_rpc_result(id_raw, TOOLS_JSON);
}

static void handle_tool_call(const char *id_raw, const char *params) {
    const char *name_v = json_find_key(params, "name");
    char tool_name[64];
    if (!name_v || !json_parse_string(name_v, tool_name, sizeof(tool_name))) {
        send_rpc_error(id_raw, -32602, "Missing tool name");
        return;
    }
    const char *args = json_find_key(params, "arguments");

    if (strcmp(tool_name, "list_scenarios") == 0) {
        KvopsStrBuf sb;
        sb_init(&sb, 1024u);
        sb_append_str(&sb, "{\"scenarios\":[");
        for (int32_t i = 0; i < KVOPS_SCEN_COUNT; ++i) {
            const KvopsScenarioInfo *info = kvops_scenario_info(i);
            if (i > 0) sb_append_char(&sb, ',');
            char head[256];
            snprintf(head, sizeof(head),
                     "{\"id\":%d,\"slug\":\"%s\",\"title\":\"%s\",\"gpus\":%u,\"duration_s\":%u,\"description\":",
                     info->id, info->slug, info->title, info->num_nodes,
                     (info->max_ticks * KVOPS_TICK_MS) / 1000u);
            sb_append_str(&sb, head);
            sb_append_json_escaped(&sb, info->description);
            sb_append_char(&sb, '}');
        }
        sb_append_str(&sb, "]}");
        send_tool_result(id_raw, sb.data, false);
        sb_free(&sb);
        return;
    }

    if (strcmp(tool_name, "start_episode") == 0) {
        int32_t scen_id = 0;
        const char *sv = args ? json_find_key(args, "scenario") : NULL;
        if (sv) {
            int64_t num = -1;
            char slug[64];
            if (json_parse_i64(sv, &num)) {
                scen_id = (int32_t)num;
            } else if (json_parse_string(sv, slug, sizeof(slug))) {
                scen_id = kvops_scenario_find_by_slug(slug);
            } else {
                scen_id = -1;
            }
        }
        if (scen_id < 0 || scen_id >= KVOPS_SCEN_COUNT) {
            send_tool_result(id_raw, "{\"error\":\"Unknown scenario\"}", true);
            return;
        }

        int64_t seed = 42;
        if (args) {
            const char *seed_v = json_find_key(args, "seed");
            if (seed_v) json_parse_i64(seed_v, &seed);
        }

        if (G_SESS.replay.active) {
            kvops_replay_writer_close(&G_SESS.replay, &G_SESS.sim);
        }

        kvops_sim_init(&G_SESS.sim, scen_id, (uint64_t)seed);
        G_SESS.has_episode = true;

        char agent_name[KVOPS_REPLAY_AGENT_LEN] = "mcp-agent";
        char replay_path[512] = "";
        if (args) {
            const char *av = json_find_key(args, "agent_name");
            if (av) json_parse_string(av, agent_name, sizeof(agent_name));
            const char *rv = json_find_key(args, "replay_path");
            if (rv) json_parse_string(rv, replay_path, sizeof(replay_path));
        }
        if (replay_path[0]) {
            kvops_replay_writer_open(&G_SESS.replay, replay_path, &G_SESS.sim, agent_name);
        }

        KvopsStrBuf sb;
        sb_init(&sb, 2048u);
        append_telemetry_json(&sb, &G_SESS.sim);
        send_tool_result(id_raw, sb.data, false);
        sb_free(&sb);
        return;
    }

    if (!G_SESS.has_episode) {
        send_tool_result(id_raw, "{\"error\":\"No active episode. Call start_episode first.\"}", true);
        return;
    }

    if (strcmp(tool_name, "get_telemetry") == 0) {
        KvopsStrBuf sb;
        sb_init(&sb, 2048u);
        append_telemetry_json(&sb, &G_SESS.sim);
        send_tool_result(id_raw, sb.data, false);
        sb_free(&sb);
        return;
    }

    if (strcmp(tool_name, "apply_action") == 0) {
        const char *act_v = args ? json_find_key(args, "action") : NULL;
        KvopsAction act = {KVOPS_ACT_NOOP, 0, 0};
        if (!act_v || !parse_action_type(act_v, &act.type)) {
            send_tool_result(id_raw, "{\"error\":\"Invalid or missing action\"}", true);
            return;
        }
        const char *a0_v = args ? json_find_key(args, "arg0") : NULL;
        const char *a1_v = args ? json_find_key(args, "arg1") : NULL;
        if (!parse_arg_value(act.type, 0, a0_v, &act.arg0) ||
            !parse_arg_value(act.type, 1, a1_v, &act.arg1)) {
            send_tool_result(id_raw, "{\"error\":\"Invalid arg0/arg1 for action\"}", true);
            return;
        }
        char reason[KVOPS_REPLAY_REASON_LEN] = "";
        const char *rv = args ? json_find_key(args, "reason") : NULL;
        if (rv) json_parse_string(rv, reason, sizeof(reason));

        bool ok = kvops_sim_apply_action(&G_SESS.sim, act);
        if (G_SESS.replay.active) {
            kvops_replay_writer_record(&G_SESS.replay, G_SESS.sim.tick, act, ok, reason);
        }

        KvopsStrBuf sb;
        sb_init(&sb, 2560u);
        char head[192];
        snprintf(head, sizeof(head),
                 "{\"applied\":%s,\"action\":\"%s\",\"arg0\":%d,\"arg1\":%d,\"telemetry\":",
                 ok ? "true" : "false", kvops_action_str(act.type), act.arg0, act.arg1);
        sb_append_str(&sb, head);
        append_telemetry_json(&sb, &G_SESS.sim);
        sb_append_char(&sb, '}');
        send_tool_result(id_raw, sb.data, !ok);
        sb_free(&sb);
        return;
    }

    if (strcmp(tool_name, "step") == 0) {
        int64_t ticks = 20;
        if (args) {
            const char *tv = json_find_key(args, "ticks");
            if (tv) json_parse_i64(tv, &ticks);
        }
        if (ticks < 1) ticks = 1;
        if (ticks > 400) ticks = 400;

        kvops_sim_step_n(&G_SESS.sim, (uint32_t)ticks);
        kvops_sim_update_metrics(&G_SESS.sim);

        if (G_SESS.sim.done && G_SESS.replay.active) {
            kvops_replay_writer_close(&G_SESS.replay, &G_SESS.sim);
        }

        KvopsStrBuf sb;
        sb_init(&sb, 2048u);
        append_telemetry_json(&sb, &G_SESS.sim);
        send_tool_result(id_raw, sb.data, false);
        sb_free(&sb);
        return;
    }

    send_rpc_error(id_raw, -32601, "Unknown tool");
}

/* --------------------------------------------------------------------------
 * Dynamic Line Reader (handles arbitrary JSON-RPC message lengths)
 * -------------------------------------------------------------------------- */

static char *read_line_dynamic(FILE *fp) {
    size_t cap = 4096u;
    size_t len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    int ch;
    while ((ch = fgetc(fp)) != EOF) {
        if (len + 2u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        buf[len++] = (char)ch;
        if (ch == '\n') break;
    }
    if (len == 0u && ch == EOF) {
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    return buf;
}

int main(void) {
    memset(&G_SESS, 0, sizeof(G_SESS));

    char *line = NULL;
    while ((line = read_line_dynamic(stdin)) != NULL) {
        const char *p = json_skip_ws(line);
        if (!*p) {
            free(line);
            continue;
        }

        char id_raw[128] = "";
        const char *id_v = json_find_key(p, "id");
        bool has_id = (id_v != NULL && json_extract_raw(id_v, id_raw, sizeof(id_raw)));

        const char *method_v = json_find_key(p, "method");
        char method[128] = "";
        if (!method_v || !json_parse_string(method_v, method, sizeof(method))) {
            if (has_id) send_rpc_error(id_raw, -32600, "Invalid JSON-RPC request");
            free(line);
            continue;
        }

        /* Notifications (no id) get no JSON-RPC response */
        if (!has_id) {
            free(line);
            continue;
        }

        if (strcmp(method, "initialize") == 0) {
            G_SESS.initialized = true;
            send_rpc_result(
                id_raw,
                "{\"protocolVersion\":\"2024-11-05\","
                "\"capabilities\":{\"tools\":{}},"
                "\"serverInfo\":{\"name\":\"kvops-mcp\",\"version\":\"0.1.0\"}}");
        } else if (strcmp(method, "ping") == 0) {
            send_rpc_result(id_raw, "{}");
        } else if (strcmp(method, "tools/list") == 0) {
            handle_tools_list(id_raw);
        } else if (strcmp(method, "tools/call") == 0) {
            const char *params = json_find_key(p, "params");
            if (!params) {
                send_rpc_error(id_raw, -32602, "Missing params");
            } else {
                handle_tool_call(id_raw, params);
            }
        } else {
            send_rpc_error(id_raw, -32601, "Method not found");
        }

        free(line);
    }

    if (G_SESS.replay.active) {
        kvops_replay_writer_close(&G_SESS.replay, &G_SESS.sim);
    }
    return 0;
}
