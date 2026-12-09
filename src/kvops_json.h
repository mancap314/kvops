#ifndef KVOPS_JSON_H
#define KVOPS_JSON_H

#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------------------
 * Minimal Zero-Dependency Growable String Buffer & JSON Helpers (C11)
 * -------------------------------------------------------------------------- */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} KvopsStrBuf;

static inline void sb_init(KvopsStrBuf *sb, size_t initial_cap) {
    sb->cap = (initial_cap < 256u) ? 256u : initial_cap;
    sb->data = (char *)malloc(sb->cap);
    sb->len = 0u;
    if (sb->data) sb->data[0] = '\0';
}

static inline void sb_free(KvopsStrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0u;
    sb->cap = 0u;
}

static inline bool sb_reserve(KvopsStrBuf *sb, size_t extra) {
    if (!sb->data) return false;
    if (sb->len + extra + 1u <= sb->cap) return true;
    size_t new_cap = sb->cap;
    while (new_cap < sb->len + extra + 1u) {
        new_cap *= 2u;
    }
    char *p = (char *)realloc(sb->data, new_cap);
    if (!p) return false;
    sb->data = p;
    sb->cap = new_cap;
    return true;
}

static inline void sb_append_mem(KvopsStrBuf *sb, const char *s, size_t n) {
    if (!sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static inline void sb_append_str(KvopsStrBuf *sb, const char *s) {
    if (!s) return;
    sb_append_mem(sb, s, strlen(s));
}

static inline void sb_append_char(KvopsStrBuf *sb, char c) {
    sb_append_mem(sb, &c, 1u);
}

static inline void sb_append_json_escaped(KvopsStrBuf *sb, const char *s) {
    sb_append_char(sb, '"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            unsigned char c = *p;
            if (c == '"') sb_append_str(sb, "\\\"");
            else if (c == '\\') sb_append_str(sb, "\\\\");
            else if (c == '\n') sb_append_str(sb, "\\n");
            else if (c == '\r') sb_append_str(sb, "\\r");
            else if (c == '\t') sb_append_str(sb, "\\t");
            else if (c < 0x20u) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                sb_append_str(sb, buf);
            } else {
                sb_append_char(sb, (char)c);
            }
        }
    }
    sb_append_char(sb, '"');
}

/* Skip whitespace */
static inline const char *json_skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

/* Skip one JSON value starting at p, returning pointer right after it */
static inline const char *json_skip_value(const char *p) {
    p = json_skip_ws(p);
    if (!p || !*p) return p;
    if (*p == '"') {
        p++;
        while (*p) {
            if (*p == '\\' && p[1]) { p += 2; continue; }
            if (*p == '"') { p++; break; }
            p++;
        }
        return p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p;
        char close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = json_skip_value(p);
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

/* Find a direct top-level key inside the JSON object starting at obj ('{').
 * Returns pointer to the start of the value, or NULL if not found. */
static inline const char *json_find_key(const char *obj, const char *key) {
    if (!obj || !key) return NULL;
    const char *p = json_skip_ws(obj);
    if (*p != '{') return NULL;
    p++;

    size_t key_len = strlen(key);
    while (*p) {
        p = json_skip_ws(p);
        if (*p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;

        const char *kstart = ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        size_t klen = (size_t)(p - kstart);
        if (*p == '"') p++;
        p = json_skip_ws(p);
        if (*p != ':') return NULL;
        p++;
        p = json_skip_ws(p);

        if (klen == key_len && memcmp(kstart, key, key_len) == 0) {
            return p;
        }
        p = json_skip_value(p);
    }
    return NULL;
}

static inline bool json_parse_string(const char *val, char *out, size_t out_cap) {
    if (!val || !out || out_cap == 0u) return false;
    val = json_skip_ws(val);
    if (*val != '"') return false;
    val++;

    size_t n = 0u;
    while (*val && *val != '"') {
        char c = *val++;
        if (c == '\\' && *val) {
            char esc = *val++;
            if (esc == 'n') c = '\n';
            else if (esc == 'r') c = '\r';
            else if (esc == 't') c = '\t';
            else c = esc;
        }
        if (n + 1u < out_cap) {
            out[n++] = c;
        }
    }
    out[n] = '\0';
    return (*val == '"');
}

static inline bool json_parse_i64(const char *val, int64_t *out) {
    if (!val || !out) return false;
    val = json_skip_ws(val);
    if (*val != '-' && !isdigit((unsigned char)*val)) return false;
    char *end = NULL;
    long long v = strtoll(val, &end, 10);
    if (end == val) return false;
    *out = (int64_t)v;
    return true;
}

static inline bool json_parse_double(const char *val, double *out) {
    if (!val || !out) return false;
    val = json_skip_ws(val);
    if (*val != '-' && !isdigit((unsigned char)*val)) return false;
    char *end = NULL;
    double v = strtod(val, &end);
    if (end == val) return false;
    *out = v;
    return true;
}

static inline bool json_parse_bool(const char *val, bool *out) {
    if (!val || !out) return false;
    val = json_skip_ws(val);
    if (strncmp(val, "true", 4u) == 0) { *out = true; return true; }
    if (strncmp(val, "false", 5u) == 0) { *out = false; return true; }
    return false;
}

/* Extract raw JSON token for JSON-RPC "id" (may be integer, string, or null) */
static inline bool json_extract_raw(const char *val, char *out, size_t out_cap) {
    if (!val || !out || out_cap == 0u) return false;
    val = json_skip_ws(val);
    const char *end = json_skip_value(val);
    size_t len = (size_t)(end - val);
    if (len == 0u || len >= out_cap) return false;
    memcpy(out, val, len);
    out[len] = '\0';
    return true;
}

#endif /* KVOPS_JSON_H */
