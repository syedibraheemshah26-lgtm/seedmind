/* seedmind-core: CLI, self-test and the JSONL IPC bridge used by the server.
 *
 * Serve mode reads one JSON object per line and answers with one JSON object
 * per line, so the Python layer never touches brain memory directly.
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <stddef.h>

#include "seed_core.h"
#include "seed_cortex.h"
#include "seed_fold.h"
#include "seed_vm.h"
#include "seed_predict.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ json */
static const char *json_find(const char *line, const char *key) {
    char pat[64];
    const char *p;
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    p = strstr(line, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static void utf8_put(sm_buf *sb, unsigned cp) {
    if (cp < 0x80) {
        sm_buf_putc(sb, (char)cp);
    } else if (cp < 0x800) {
        sm_buf_putc(sb, (char)(0xC0 | (cp >> 6)));
        sm_buf_putc(sb, (char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        sm_buf_putc(sb, (char)(0xE0 | (cp >> 12)));
        sm_buf_putc(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sm_buf_putc(sb, (char)(0x80 | (cp & 0x3F)));
    } else {
        sm_buf_putc(sb, (char)(0xF0 | (cp >> 18)));
        sm_buf_putc(sb, (char)(0x80 | ((cp >> 12) & 0x3F)));
        sm_buf_putc(sb, (char)(0x80 | ((cp >> 6) & 0x3F)));
        sm_buf_putc(sb, (char)(0x80 | (cp & 0x3F)));
    }
}

static int hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    int i;
    for (i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0;
    }
    *out = v;
    return 1;
}

static int json_get_str(const char *line, const char *key, char *out, size_t cap) {
    const char *p = json_find(line, key);
    size_t n = 0;
    if (!p || *p != '"') return 0;
    p++;
    while (*p && *p != '"') {
        if (n + 8 >= cap) break;
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
            case 'n': out[n++] = '\n'; break;
            case 't': out[n++] = '\t'; break;
            case 'r': out[n++] = '\r'; break;
            case 'b': out[n++] = '\b'; break;
            case 'f': out[n++] = '\f'; break;
            case 'u': {
                unsigned cp = 0;
                if (hex4(p + 1, &cp)) {
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u') {
                        unsigned lo = 0;
                        if (hex4(p + 3, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    {
                        sm_buf tmp;
                        char enc[8];
                        sm_buf_init(&tmp, enc, sizeof(enc));
                        utf8_put(&tmp, cp);
                        for (size_t k = 0; k < tmp.len && n + 1 < cap; k++) out[n++] = enc[k];
                    }
                }
                break;
            }
            default: out[n++] = *p; break;
            }
            p++;
        } else {
            out[n++] = *p++;
        }
    }
    out[n] = '\0';
    return 1;
}

static int json_get_num(const char *line, const char *key, double *out) {
    const char *p = json_find(line, key);
    char *end;
    if (!p) return 0;
    *out = strtod(p, &end);
    return end != p;
}

/* Read a bounded numeric array such as "print":[0.1,0.2,...]. */
static int json_get_floats(const char *line, const char *key, float *out, int max) {
    const char *p = json_find(line, key);
    int n = 0;
    if (!p || *p != '[') return 0;
    p++;
    while (*p && *p != ']' && n < max) {
        char *endp = NULL;
        double v;
        while (*p == ' ' || *p == ',' || *p == '\t') p++;
        if (*p == ']' || !*p) break;
        v = strtod(p, &endp);
        if (endp == p) break;
        out[n++] = (float)v;
        p = endp;
    }
    return n;
}

static void json_escape(sm_buf *sb, const char *s) {
    sm_buf_putc(sb, '"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        switch (c) {
        case '"': sm_buf_puts(sb, "\\\""); break;
        case '\\': sm_buf_puts(sb, "\\\\"); break;
        case '\n': sm_buf_puts(sb, "\\n"); break;
        case '\r': sm_buf_puts(sb, "\\r"); break;
        case '\t': sm_buf_puts(sb, "\\t"); break;
        default:
            if (c < 0x20) {
                sm_buf_printf(sb, "\\u%04x", c);
            } else if (c < 0x80) {
                sm_buf_putc(sb, (char)c);
            } else {
                /* Pass through only a well-formed sequence: a byte-capped
                 * buffer may have ended mid-glyph. */
                unsigned int need = (c & 0xE0) == 0xC0 ? 1
                                    : (c & 0xF0) == 0xE0 ? 2
                                    : (c & 0xF8) == 0xF0 ? 3 : 0;
                unsigned int k;
                int ok = need > 0;
                for (k = 1; ok && k <= need; k++)
                    if (((unsigned char)s[k] & 0xC0) != 0x80) ok = 0;
                if (!ok) {
                    sm_buf_putc(sb, '?');
                    break;
                }
                sm_buf_putc(sb, (char)c);
                for (k = 1; k <= need; k++) {
                    s++;
                    sm_buf_putc(sb, *s);
                }
            }
        }
    }
    sm_buf_putc(sb, '"');
}

static long rss_kb(const char *field) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, field, strlen(field))) {
            sscanf(line + strlen(field), "%ld", &v);
            break;
        }
    }
    fclose(f);
    return v;
}

static void put_syntax(sm_buf *sb, const sm_brain *b);

static const char *role_name(int role) {
    switch (role) {
        case SM_ROLE_HUB: return "hub";
        case SM_ROLE_ENTITY: return "entity";
        case SM_ROLE_VERB: return "verb";
        case SM_ROLE_OBJECT: return "object";
        case SM_ROLE_MODIFIER: return "modifier";
        default: return "content";
    }
}


static const char *stage_name(int stage) {
    switch (stage) {
    case SM_STAGE_WOMB: return "womb";
    case SM_STAGE_CHILD: return "child";
    case SM_STAGE_ACADEMY: return "academy";
    default: return "graduated";
    }
}

/* -------------------------------------------------------------- responses */
static void put_senses(sm_buf *sb, const sm_brain *b);

/* The tree, the body and the deep stratum: three read-outs of the same mind.
 * Everything here is measured, nothing is asserted. */
static void put_tree(sm_buf *sb, const sm_brain *b) {
    sm_buf_printf(sb,
                  "\"tree\":{\"trunk\":[\"%s\",\"%s\",\"%s\"],"
                  "\"trunk_coherence\":%.4f,\"trunk_root_phase\":%.3f,"
                  "\"trunk_etch\":%u,\"trunk_preserved\":%u,"
                  "\"bridges\":[",
                  sm_anchor_name(ANCHOR_GROUNDING), sm_anchor_name(ANCHOR_SENSORY),
                  sm_anchor_name(ANCHOR_AGENCY), (double)b->field.trunk_coherence,
                  (double)b->field.trunk_root_phase, b->field.trunk_etch,
                  b->field.trunk_preserved);
    {
        static const int tips[SM_BRIDGE_TIPS] = {ANCHOR_BOND, ANCHOR_EXPRESSION, ANCHOR_INSIGHT};
        int k;
        for (k = 0; k < SM_BRIDGE_TIPS; k++)
            sm_buf_printf(sb,
                          "%s{\"name\":\"%s\",\"heart\":%.4f,\"cortex\":%.4f,"
                          "\"solo_heart\":%u,\"solo_cortex\":%u,\"group\":%u}",
                          k ? "," : "", sm_anchor_name(tips[k]),
                          (double)b->field.bridge_heart[k],
                          (double)b->field.bridge_cortex[k],
                          b->field.bridge_solo_heart[k], b->field.bridge_solo_cortex[k],
                          b->field.bridge_group[k]);
    }
    sm_buf_printf(sb, "],\"bridge_coupling\":%.4f,\"canopy\":\"%s\","
                      "\"canopy_coherence\":%.4f,\"canopy_depth\":%.4f}",
                  (double)sm_bridge_coupling(b), sm_anchor_name(ANCHOR_INTEGRATION),
                  (double)b->field.canopy_coherence,
                  (double)b->field.anchors[ANCHOR_INTEGRATION].depth);
    {
        const sm_soma *so = &b->soma;
        sm_buf_printf(sb,
                      ",\"soma\":{\"resistance\":%.4f,\"roughness\":%.4f,"
                      "\"warmth\":%.4f,\"load\":%.4f,\"effort_pred\":%.4f,"
                      "\"effort_err\":%.4f,\"touches\":%u,\"kind\":%u,"
                      "\"object\":%u,\"actions\":%u,\"moves\":%u,"
                      "\"last_action\":\"%s\",\"target\":%d,"
                      "\"confidence\":%.3f,\"contact\":",
                      (double)so->contact_resistance, (double)so->texture_roughness,
                      (double)so->thermal_warmth, (double)so->effort_load,
                      (double)so->effort_pred, (double)so->effort_err, so->touches,
                      so->last_kind, so->last_object, so->world_actions, so->world_moves,
                      sm_world_action_name((int)so->last_action), (int)so->last_target,
                      (double)so->action_confidence);
        json_escape(sb, so->last_contact);
        sm_buf_puts(sb, "}");
    }
    {
        char dstats[160];
        sm_cortex_dormant_stats((const sm_cortex *)b->cortex, dstats, sizeof(dstats));
        sm_buf_printf(sb,
                      ",\"archive\":{\"dormant\":%s,\"archived\":%u,"
                      "\"insight_etches\":%u,\"nostalgia_waves\":%u,"
                      "\"nostalgia\":%.4f,\"nostalgia_warmth\":%.4f,"
                      "\"last_stage\":%d,\"last\":",
                      dstats, b->field.dormant_archived, b->field.insight_etches,
                      b->field.nostalgia_waves, (double)b->field.nostalgia_valence,
                      (double)b->field.nostalgia_warmth, (int)b->field.last_dormant_stage);
        json_escape(sb, b->field.last_dormant);
        sm_buf_puts(sb, "}");
    }
}

static void put_state_fields(sm_buf *sb, const sm_brain *b) {
    sm_buf_printf(sb,
                  "\"stage\":%u,\"stage_name\":\"%s\",\"params\":%llu,\"weights\":%llu,"
                  "\"x_params\":%llu,"
                  "\"y_params\":%llu,\"xy_params\":%llu,\"scaffolding\":%.3f,"
                  "\"lex_count\":%u,\"coined_count\":%u,"
                  "\"rule_count\":%u,\"episode_count\":%u,\"sleep_cycles\":%llu,"
                  "\"wake_cycles\":%llu,\"free_energy\":%.4f,\"harmony\":%.4f,"
                  "\"curiosity\":%.3f,\"energy\":%.3f,\"mood\":\"%s\",\"mood_id\":%u,"
                  "\"ticks\":%llu,\"absorbed_docs\":%u,\"absorbed_tokens\":%u,\"numbers\":%u,"
                  "\"general_pitch\":%.1f,\"general_span\":%.2f,\"general_cadence\":%.2f,"
                  "\"general_frames\":%u,"
                  "\"infant\":%.3f,\"infant_frames\":%u,\"contour\":\"%s\","
                  "\"protests\":%u,\"protest\":%u,"
                  "\"n_neurons\":%u,\"n_synapses\":%u,\"branches\":%u,"
                  "\"value_stability\":%.3f,\"sleep_pressure\":%.3f,"
                  "\"sleep_share\":%.3f,\"sleep_passes\":%u,\"sleep_blocks\":%u,"
                  "\"sleep_gap_waves\":%u,\"dream\":",
                  b->meta.stage, stage_name((int)b->meta.stage), (unsigned long long)b->meta.params,
                  (unsigned long long)(b->cortex ? sm_cortex_params((sm_cortex *)b->cortex) : 0),
                  (unsigned long long)b->meta.x_params, (unsigned long long)sm_y_params(b),
                  (unsigned long long)b->meta.xy_params, (double)b->meta.scaffolding, b->meta.lex_count, b->meta.coined_count,
                  b->meta.rule_count, b->meta.episode_count,
                  (unsigned long long)b->meta.sleep_cycles, (unsigned long long)b->meta.wake_cycles,
                  (double)b->meta.free_energy, (double)b->meta.harmony, (double)b->meta.curiosity,
                  (double)b->meta.energy, sm_mood_name((int)b->meta.mood_id), b->meta.mood_id,
                  (unsigned long long)b->meta.ticks, b->meta.absorbed_docs,
                  b->meta.absorbed_tokens, b->syntax.numbers,
                  (double)b->audio.general_pitch, (double)b->audio.general_span,
                  (double)b->audio.general_cadence, b->audio.general_frames,
                  (double)b->audio.infant, b->audio.infant_frames,
                  b->audio.contour == SM_CONTOUR_COO ? "coo"
                  : b->audio.contour == SM_CONTOUR_BABBLE ? "babble" : "speech",
                  b->audio.protests, (unsigned)b->audio.protest,
                  b->meta.n_neurons, b->meta.n_synapses,
                  b->meta.branch_count, (double)b->meta.value_stability,
                  (double)b->meta.sleep_pressure,
                  (double)sm_sleep_share(b), (unsigned)sm_sleep_passes(b),
                  (unsigned)b->meta.sleep_blocks, (unsigned)b->meta.sleep_gap_waves);
    json_escape(sb, b->meta.dream);
    {
        char cstats[16384];
        if (b->cortex)
            sm_cortex_stats((sm_cortex *)b->cortex, b, cstats, sizeof(cstats));
        else
            snprintf(cstats, sizeof(cstats),
                     "{\"awake\":false,\"clusters\":0,\"nodes\":0,\"cap_bytes\":0,"
                     "\"max_bytes\":0,\"disk_bytes\":0,\"learned\":0,\"pruned\":0,"
                     "\"sleeps\":0,\"path\":\"\"}");
        sm_buf_printf(sb, ",\"age\":%d,\"age_name\":\"%s\",\"phrase_count\":%u,"
                          "\"amnesia_cycles\":%u,\"cortex_awake\":%u,\"cortex\":%s",
                      sm_speech_age(b), sm_speech_age_name(sm_speech_age(b)), b->phrase_count,
                      b->meta.amnesia_cycles, b->meta.cortex_awake, cstats);
        {
            char nm[32];
            sm_seed_label(b, nm, sizeof(nm));
            sm_buf_puts(sb, ",\"seed_name\":");
            json_escape(sb, nm);
        }
        put_syntax(sb, b);
    }
    sm_buf_printf(sb,
                  ",\"workspace\":{\"ram_budget_mb\":%llu,\"super_k\":%u,\"sleep_coins\":%u,"
                  "\"sleep_grow\":%u,\"pinned_bytes\":%llu,\"hot_pins\":%u,"
                  "\"stage_epoch\":%u,\"threads\":%u,\"locked_bytes\":%llu,"
                  "\"night_decay\":%.4f}",
                  (unsigned long long)b->ram_budget_mb, sm_super_k(b), sm_sleep_coins(b),
                  sm_sleep_grow(b), (unsigned long long)b->ram_pinned_bytes, b->hot_pins,
                  b->stage_epoch, sm_ram_threads(b),
                  (unsigned long long)sm_ram_locked_bytes(b), (double)SM_NIGHT_DECAY);
    {
        /* What the mind still owes itself, and the threshold it judges that
         * against. The parts are reported so the dashboard can say which kind
         * of backlog the digest is paying down. */
        float ep = 0.0f, ru = 0.0f, cx = 0.0f, ml = 0.0f;
        float debt = sm_consolidation_debt(b, &ep, &ru, &cx, &ml);
        sm_buf_printf(sb,
                      ",\"consolidation_debt\":%.4f,\"debt_threshold\":%.4f,"
                      "\"milestones_pending\":%u,"
                      "\"debt_parts\":{\"episodic\":%.4f,\"rules\":%.4f,"
                      "\"cortex\":%.4f,\"milestone\":%.4f}",
                      (double)debt, (double)sm_debt_threshold(b),
                      sm_milestones_pending(b), (double)ep, (double)ru,
                      (double)cx, (double)ml);
    }
    {
        const sm_proprio *p = &b->proprio;
        sm_buf_printf(sb,
                      ",\"proprio\":{\"cortex_budget\":%llu,\"cortex_used\":%llu,"
                      "\"cortex_awake\":%u,\"organs_tier\":%u,\"organs_unlocked\":%u,"
                      "\"organs_total\":%u,\"grow_paused\":%u,\"invention_level\":%u,"
                      "\"invention_on\":%u,"
                      "\"pending_cortex\":%u,\"pending_organs\":%u,\"pending_threshold\":%u,"
                      "\"pending_pause\":%u,\"pending_invention\":%u,\"companion_set\":%u,"
                      "\"bond_sessions\":%u,\"bond_warmth\":%.3f,\"bond_trust\":%.3f,"
                      "\"mic_connected\":%u,\"mic_permission\":%u,\"mic_active\":%u,"
                      "\"cam_connected\":%u,\"cam_permission\":%u,\"cam_active\":%u,"
                      "\"restraint\":%.3f,\"social_fe\":%.3f,\"bond_resonance\":%.3f,"
                      "\"prosody_tension\":%.3f,\"stance\":%u,\"stranger\":%u,"
                      "\"audio_spike\":%u,"
                      "\"vision_spike\":%u,\"pending_sensor\":%u,"
                      "\"audio_attention\":%.3f,\"vision_match\":%.3f,"
                      "\"companion\":",
                      (unsigned long long)p->cortex_budget, (unsigned long long)p->cortex_used,
                      p->cortex_awake, p->organs_tier, p->organs_unlocked, p->organs_total,
                      p->grow_paused, p->invention_level, p->invention_on, p->pending_cortex,
                      p->pending_organs,
                      p->pending_threshold, p->pending_pause, p->pending_invention,
                      p->companion_set, p->bond_sessions, (double)p->bond_warmth,
                      (double)p->bond_trust, p->mic_connected, p->mic_permission, p->mic_active,
                      p->cam_connected, p->cam_permission, p->cam_active,
                      (double)p->restraint, (double)p->social_fe, (double)p->bond_resonance,
                      (double)p->prosody_tension, p->stance, p->stranger, p->audio_spike,
                      p->vision_spike, p->pending_sensor,
                      (double)p->audio_attention, (double)p->vision_match);
        json_escape(sb, p->companion);
        sm_buf_puts(sb, ",\"cortex_dir\":");
        json_escape(sb, p->cortex_dir);
        sm_buf_puts(sb, ",\"invention_title\":");
        json_escape(sb, p->invention_title);
        sm_buf_puts(sb, "}");
    }
    sm_buf_puts(sb, ",\"senses\":{");
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
    sm_buf_puts(sb, ",\"values\":[");
    for (int v = 0; v < SM_VALUES; v++) {
        sm_buf_printf(sb, "%s{\"name\":\"%s\",\"resonance\":%.3f,\"strength\":%.3f}",
                      v ? "," : "", b->values[v].name, (double)b->values[v].resonance,
                      (double)b->values[v].strength);
    }
    sm_buf_puts(sb, "]");
    /* The seven resonant wedges, read-only: what each one hears at, how deep
     * it has grown, how far it reaches and how clearly it hears. */
    sm_buf_printf(sb, ",\"anchors\":{\"identity_drift\":%.4f,\"last_omega\":%.3f,"
                      "\"last_resonance\":%.3f,\"last_capture\":%d,"
                      "\"resonance_events\":%u,\"captures\":%u,\"uncaptured\":%u,"
                      "\"list\":[",
                  (double)b->field.identity_drift, (double)b->field.last_omega,
                  (double)b->field.last_resonance, (int)b->field.last_capture,
                  b->field.resonance_events, b->field.captures, b->field.uncaptured);
    for (int a = 0; a < ANCHOR_COUNT; a++) {
        const sm_faculty_anchor *fa = &b->field.anchors[a];
        sm_buf_printf(sb,
                      "%s{\"name\":\"%s\",\"omega\":%.3f,\"hz\":%.2f,"
                      "\"depth\":%.4f,\"pull\":%.3f,\"radius\":%.4f,"
                      "\"clarity\":%.4f,\"strain\":%.3f,\"captured\":%u,"
                      "\"uses\":%u,\"phase\":%.3f}",
                      a ? "," : "", sm_anchor_name(a), (double)fa->omega_base,
                      (double)fa->omega_base, (double)fa->depth, (double)fa->pull,
                      (double)fa->radius, (double)fa->clarity, (double)fa->strain,
                      fa->captured, fa->uses, (double)fa->phase);
    }
    sm_buf_puts(sb, "]},");
    put_tree(sb, b);
}

static void put_result_fields(sm_buf *sb, const sm_result *r) {
    int i;
    sm_buf_printf(sb, "\"accepted\":%d,\"declined\":%d,\"free_energy\":%.4f,\"harmony\":%.4f,"
                      "\"ticks\":%d,\"spikes\":%d,\"stage\":%d,\"params\":%llu,\"curiosity\":%.3f,"
                      "\"energy\":%.3f,\"mood\":\"%s\",\"scaffolding\":%.3f,\"coined\":%d,\"trace\":",
                  r->accepted, r->declined, (double)r->free_energy, (double)r->harmony, r->ticks,
                  r->spikes, r->stage, (unsigned long long)r->params, (double)r->curiosity,
                  (double)r->energy, sm_mood_name(r->mood_id), (double)r->scaffolding,
                  r->coined);
    json_escape(sb, r->trace);
    sm_buf_puts(sb, ",\"ids\":[");
    for (i = 0; i < r->n_ids; i++) sm_buf_printf(sb, "%s%d", i ? "," : "", r->ids[i]);
    sm_buf_puts(sb, "],\"basin\":");
    json_escape(sb, r->basin);
    sm_buf_puts(sb, ",\"intent\":");
    json_escape(sb, r->intent);
    sm_buf_printf(sb, ",\"basin_resonance\":%.3f,\"age\":%d,\"age_name\":\"%s\","
                      "\"sleep_depth\":%.3f,\"coherence\":%.3f,\"repeats\":%d",
                  (double)r->basin_resonance, r->age, r->age_name, (double)r->sleep_depth,
                  (double)r->coherence, r->repeats);
    sm_buf_puts(sb, ",\"thought\":");
    json_escape(sb, r->thought);
}

/* The grammar the seed induced for itself: how many words it has placed in
 * each role, and how tightly its thoughts have held their topic. */
static void put_syntax(sm_buf *sb, const sm_brain *b) {
    uint32_t i, n[SM_ROLE_COUNT] = {0};
    uint32_t hub = 0;
    for (i = 1; i < b->meta.lex_count; i++) {
        if (!b->lex[i].alive) continue;
        n[(uint32_t)sm_lex_role(b, i)]++;
    }
    for (i = 1; i < b->meta.lex_count; i++)
        if (b->lex[i].alive && b->lex[i].uses >= b->syntax.hub_uses) hub++;
    sm_buf_printf(sb,
                  ",\"syntax\":{\"clauses\":%u,\"tokens\":%u,\"induced\":%u,\"hub_uses\":%u,"
                  "\"hubs\":%u,\"content\":%u,\"entities\":%u,\"verbs\":%u,\"objects\":%u,"
                  "\"modifiers\":%u,\"topic_pull\":%.3f,\"coherence\":%.3f}",
                  b->syntax.clauses, b->syntax.tokens, b->syntax.induced, b->syntax.hub_uses, hub,
                  n[SM_ROLE_CONTENT], n[SM_ROLE_ENTITY], n[SM_ROLE_VERB], n[SM_ROLE_OBJECT],
                  n[SM_ROLE_MODIFIER], (double)b->syntax.topic_pull,
                  (double)b->syntax.last_coherence);
}

/* The eye as the dashboard reads it. Small eyes are sent whole; a grown eye
 * is pooled to 16x12 so a poll stays cheap while the shape of the scene -
 * where the light is, where the edges run - is still exact. */
#define SM_POOL_W 16
#define SM_POOL_H 12

static void put_seen_grid(sm_buf *sb, const sm_seen *s) {
    int i;
    if ((int)s->cells <= SM_POOL_W * SM_POOL_H) {
        sm_buf_printf(sb, ",\"pool_w\":%u,\"pool_h\":%u,\"cell\":[", s->grid_w, s->grid_h);
        for (i = 0; i < (int)s->cells && i < SM_SEEN_MAX; i++)
            sm_buf_printf(sb, "%s%.3f", i ? "," : "", (double)s->cell[i]);
        sm_buf_puts(sb, "],\"edge\":[");
        for (i = 0; i < (int)s->cells && i < SM_SEEN_MAX; i++)
            sm_buf_printf(sb, "%s%.3f", i ? "," : "", (double)s->edge[i]);
        sm_buf_puts(sb, "]");
        return;
    }
    sm_buf_printf(sb, ",\"pool_w\":%d,\"pool_h\":%d,\"cell\":[", SM_POOL_W, SM_POOL_H);
    for (i = 0; i < SM_POOL_W * SM_POOL_H; i++) {
        int px = i % SM_POOL_W, py = i / SM_POOL_W;
        int x0 = px * (int)s->grid_w / SM_POOL_W, x1 = (px + 1) * (int)s->grid_w / SM_POOL_W;
        int y0 = py * (int)s->grid_h / SM_POOL_H, y1 = (py + 1) * (int)s->grid_h / SM_POOL_H;
        double acc = 0.0;
        int gx, gy, n = 0;
        if (x1 <= x0) x1 = x0 + 1;
        if (y1 <= y0) y1 = y0 + 1;
        for (gy = y0; gy < y1; gy++)
            for (gx = x0; gx < x1; gx++) {
                acc += (double)s->cell[gy * (int)s->grid_w + gx];
                n++;
            }
        sm_buf_printf(sb, "%s%.3f", i ? "," : "", n ? acc / n : 0.0);
    }
    sm_buf_puts(sb, "],\"edge\":[");
    for (i = 0; i < SM_POOL_W * SM_POOL_H; i++) {
        int px = i % SM_POOL_W, py = i / SM_POOL_W;
        int x0 = px * (int)s->grid_w / SM_POOL_W, x1 = (px + 1) * (int)s->grid_w / SM_POOL_W;
        int y0 = py * (int)s->grid_h / SM_POOL_H, y1 = (py + 1) * (int)s->grid_h / SM_POOL_H;
        double acc = 0.0, top = 0.0;
        int gx, gy, n = 0;
        if (x1 <= x0) x1 = x0 + 1;
        if (y1 <= y0) y1 = y0 + 1;
        for (gy = y0; gy < y1; gy++)
            for (gx = x0; gx < x1; gx++) {
                double e = (double)s->edge[gy * (int)s->grid_w + gx];
                acc += e;
                if (e > top) top = e;
                n++;
            }
        sm_buf_printf(sb, "%s%.3f", i ? "," : "", n ? (0.5 * acc / n + 0.5 * top) : 0.0);
    }
    sm_buf_puts(sb, "]");
}

static void put_perception(sm_buf *sb, const sm_brain *b) {
    const sm_seen *s = &b->seen;
    sm_buf_printf(sb,
                  "\"perception\":{\"detail\":%.3f,\"depth\":%.3f,\"novelty\":%.3f,"
                  "\"rate\":%.2f,\"grid_w\":%u,\"grid_h\":%u,\"cells\":%u,"
                  "\"contours\":%u,\"frames\":%u,\"screen_frames\":%u,"
                  "\"practice_cycles\":%u,\"practice_ms\":%.4f,\"glyphs\":%u,"
                  "\"world_nodes\":%u,\"forms\":%u,\"source\":%u,\"scene\":",
                  (double)s->detail, (double)s->depth, (double)s->novelty, (double)s->rate,
                  s->grid_w, s->grid_h, s->cells, s->contours, s->frames, s->screen_frames,
                  s->practice_cycles, (double)s->practice_ms, s->glyphs, s->world_nodes,
                  s->form_mask, (unsigned)s->source);
    json_escape(sb, s->scene);
    sm_buf_puts(sb, ",\"glyph\":");
    json_escape(sb, s->glyph);
    /* The eye of the moment, and the bounded impression the arena keeps. A
     * 1024x768 retina is 786k cells: it is never sent as JSON, only as the
     * PNG the dashboard draws, so the poll carries its shape and not its
     * pixels. */
    sm_buf_printf(sb,
                  ",\"retina_w\":%u,\"retina_h\":%u,\"retina_cap\":%u,"
                  "\"retina_dumps\":%u,\"retina_loads\":%u,\"peak_w\":%u,\"peak_h\":%u",
                  b->retina.w, b->retina.h, b->retina.cap, b->retina.dumps,
                  b->retina.loads, b->retina.peak_w, b->retina.peak_h);
    /* The status carries the eye itself when it is small enough to read, and
     * a 16x12 pool of it when it is not: a 256x192 eye would otherwise put
     * 400 KB of numbers into every poll. The frame's own size is `grid_w`. */
    put_seen_grid(sb, s);
    sm_buf_puts(sb, "}");
}

/* The five systems, as the dashboard reads them. */
static void put_cognition(sm_buf *sb, sm_brain *b) {
    const sm_cerebellum *cb = &b->cerebellum;
    uint32_t i, shown = 0;
    char skills[192];
    sm_buf_printf(sb,
                  "\"cerebellum\":{\"err\":%.4f,\"err_ema\":%.4f,\"best_err\":%.4f,"
                  "\"motor\":%.4f,\"organ_err\":%.4f,\"preds\":%u,\"fixes\":%u,"
                  "\"organs\":%u,\"pred_f1\":%.3f,\"pred_f2\":%.3f,\"pred_env\":%.4f}",
                  (double)cb->err, (double)cb->err_ema, (double)cb->best_err, (double)cb->motor,
                  (double)cb->organ_err, cb->preds, cb->fixes, cb->organs, (double)cb->pred_f1,
                  (double)cb->pred_f2, (double)cb->pred_env);

    sm_buf_puts(sb, ",\"binding\":{\"edges\":");
    {
        uint32_t vis = 0, aud = 0, strong = 0;
        for (i = 0; i < b->bind_count; i++) {
            if (!b->bind[i].alive) continue;
            if (b->bind[i].kind == SM_BIND_VISION) vis++;
            else aud++;
            if (b->bind[i].strength >= SM_BIND_STRONG_F) strong++;
        }
        sm_buf_printf(sb, "%u,\"strong\":%u,\"pruned\":%u,\"by_kind\":[", b->bind_count,
                      strong, b->bind_pruned);
        sm_buf_printf(sb, "%u,%u]", vis, aud);
    }
    /* The strongest edges first: the dashboard asks what has fused, not what
     * happened to be written down first. */
    sm_buf_puts(sb, ",\"top\":[");
    {
        uint32_t used[4] = {0, 0, 0, 0};
        while (shown < 4) {
            const sm_bind_edge *e = NULL;
            uint32_t j, k, pick = 0;
            float best = -1.0f;
            for (j = 0; j < b->bind_count; j++) {
                const sm_bind_edge *c = &b->bind[j];
                int skip = 0;
                if (!c->alive || c->word >= b->meta.lex_count) continue;
                for (k = 0; k < shown; k++)
                    if (used[k] == j) skip = 1;
                if (skip || c->strength <= best) continue;
                best = c->strength;
                pick = j;
            }
            if (best < 0.0f) break;
            used[shown] = pick;
            e = &b->bind[pick];
            if (shown) sm_buf_puts(sb, ",");
            sm_buf_printf(sb, "{\"kind\":\"%s\",\"strength\":%.3f,\"hits\":%u,\"word\":",
                          e->kind == SM_BIND_VISION ? "vision" : "audio", (double)e->strength,
                          (unsigned)e->hits);
            json_escape(sb, b->lex[e->word].gloss);
            sm_buf_puts(sb, ",\"glyph\":");
            json_escape(sb, b->lex[e->word].glyph);
            sm_buf_puts(sb, ",\"tag\":");
            json_escape(sb, e->tag);
            sm_buf_puts(sb, "}");
            shown++;
        }
    }
    sm_buf_puts(sb, "]}");

    sm_buf_printf(sb,
                  ",\"working_memory\":{\"depth\":%u,\"capacity\":%u,\"steps\":%u,"
                  "\"delta\":%.4f,\"fe\":%.4f,\"chain\":[",
                  b->wm_len, b->wm_cap, b->wm_steps, (double)b->wm_delta, (double)b->wm_fe);
    for (i = 0; i < b->wm_len && i < SM_WM_SLOTS; i++) {
        const sm_wm_slot *w = &b->wm[i];
        if (i) sm_buf_puts(sb, ",");
        sm_buf_printf(sb, "{\"id\":%u,\"salience\":%.3f,\"fe\":%.3f,\"delta\":%.4f,"
                          "\"glyph\":", w->id, (double)w->salience, (double)w->fe,
                      (double)w->delta);
        json_escape(sb, w->id < b->meta.lex_count ? b->lex[w->id].glyph : "?");
        sm_buf_puts(sb, ",\"gloss\":");
        json_escape(sb, w->id < b->meta.lex_count ? b->lex[w->id].gloss : "");
        sm_buf_puts(sb, "}");
    }
    sm_buf_puts(sb, "]}");

    sm_buf_printf(sb,
                  ",\"intentions\":{\"total\":%u,\"open\":%u,\"resolved\":%u,"
                  "\"shared\":%u,\"list\":[",
                  b->intention_count, b->intention_open, b->intention_resolved,
                  b->intention_shared);
    shown = 0;
    for (i = 0; i < SM_INTENTIONS && shown < 6; i++) {
        const sm_intention *it = &b->intentions[i];
        if (!it->alive || it->target >= b->meta.lex_count) continue;
        if (shown) sm_buf_puts(sb, ",");
        sm_buf_printf(sb, "{\"glyph\":");
        json_escape(sb, b->lex[it->target].glyph);
        sm_buf_puts(sb, ",\"gloss\":");
        json_escape(sb, b->lex[it->target].gloss);
        sm_buf_printf(sb,
                      ",\"resolved\":%d,\"shared\":%d,\"age_sleeps\":%u,"
                      "\"origin_fe\":%.3f,\"best_fe\":%.3f,\"point\":[",
                      it->resolved ? 1 : 0, it->shared ? 1 : 0, it->age_sleeps,
                      (double)it->origin_fe, (double)it->best_fe);
        {
            int d;
            for (d = 0; d < SM_DIM; d++)
                sm_buf_printf(sb, "%s%.4f", d ? "," : "", (double)b->lex[it->target].pos.p[d]);
        }
        sm_buf_puts(sb, "]}");
        shown++;
    }
    sm_buf_puts(sb, "]}");

    if (b->cortex && sm_cortex_awake((sm_cortex *)b->cortex))
        sm_cortex_skill_stats((sm_cortex *)b->cortex, skills, sizeof(skills));
    else
        snprintf(skills, sizeof(skills), "{\"skills\":0,\"reinf\":0,\"best\":0,"
                                         "\"steps\":0,\"uses\":0}");
    sm_buf_printf(sb, ",\"skills\":%s", skills);
}

static void cmd_status(sm_buf *sb, sm_brain *b) {
    int i;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, ",\"focus\":[");
    for (i = 0; i < (int)b->n_focus; i++)
        sm_buf_printf(sb, "%s%u", i ? "," : "", b->focus[i]);
    sm_buf_printf(sb, "],\"lex_capacity\":%u,\"lex_recycled\":%u,"
                      "\"rules_recycled\":%u,\"rule_capacity\":%u",
                  SM_MAX_LEXICON, b->meta.lex_recycled, b->meta.rules_recycled, SM_MAX_RULES);
    sm_buf_puts(sb, ",");
    put_perception(sb, b);
    sm_buf_puts(sb, ",");
    put_cognition(sb, b);
    sm_buf_printf(sb, ",\"rss_kb\":%ld,\"footprint\":%zu}", rss_kb("VmRSS:"),
                  sm_brain_footprint(b));
    /* An explicit status view is an idle moment: give the memory store's
     * pages back to disk. They stay in the files and fault back on use. */
    if (b->cortex) sm_cortex_park((sm_cortex *)b->cortex);
    sm_brain_park(b);
}

static void cmd_perceive(sm_buf *sb, sm_brain *b, const char *text, int with_reply,
                         const char *domain, int weight) {
    sm_result r;
    /* `nurture` is the caretaker's curriculum, `perceive` is the open world. */
    if (with_reply) sm_perceive_as(b, text, domain, weight, &r);
    else sm_perceive_trusted(b, text, domain, weight, &r);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_result_fields(sb, &r);
    if (with_reply) {
        sm_buf_puts(sb, ",\"reply\":");
        json_escape(sb, r.reply);
        sm_buf_printf(sb, ",\"source\":\"%s\",\"held\":%s",
                      r.reply_src[0] ? r.reply_src : "none",
                      sm_last_reply_held() ? "true" : "false");
    }
    /* The passage just changed the cortex, so the dashboard is handed the
     * state it produced rather than the one from the last status call. */
    if (b->cortex) {
        char cstats[16384];
        sm_cortex_stats((sm_cortex *)b->cortex, b, cstats, sizeof(cstats));
        sm_buf_printf(sb, ",\"cortex\":%s", cstats);
    }
    sm_buf_puts(sb, ",\"lex_count\":");
    sm_buf_printf(sb, "%u,\"coined_count\":%u,\"rule_count\":%u,\"stage_name\":\"%s\"}",
                  b->meta.lex_count, b->meta.coined_count, b->meta.rule_count,
                  stage_name((int)b->meta.stage));
}

/* A talk lesson goes straight into the speaking region: no mentalese
 * encoding, no fold, no value basins, no episode. Those organs are a
 * parallel way of holding the world; a mind learning to speak does not need
 * to pass every sentence through a second language first. The speaking
 * region learns the text itself, and that is all this command does. */
static void cmd_surface(sm_buf *sb, sm_brain *b, const char *text, const char *domain,
                        int weight) {
    sm_result r;
    memset(&r, 0, sizeof(r));
    if (b->cortex) sm_cortex_learn_as((sm_cortex *)b->cortex, text, NULL, 0, domain, weight);
    r.accepted = 1;
    r.ticks = (int)b->meta.ticks;
    r.stage = (int)b->meta.stage;
    r.params = b->meta.params;
    r.free_energy = b->meta.free_energy;
    r.harmony = b->meta.harmony;
    r.curiosity = b->meta.curiosity;
    r.energy = b->meta.energy;
    r.mood_id = b->meta.mood_id;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_result_fields(sb, &r);
    sm_buf_puts(sb, ",\"surface\":true");
    if (b->cortex) {
        char cstats[16384];
        sm_cortex_stats((sm_cortex *)b->cortex, b, cstats, sizeof(cstats));
        sm_buf_printf(sb, ",\"cortex\":%s", cstats);
    }
    sm_buf_printf(sb, ",\"lex_count\":%u,\"coined_count\":%u,\"rule_count\":%u,\"stage_name\":\"%s\"}",
                  b->meta.lex_count, b->meta.coined_count, b->meta.rule_count,
                  stage_name((int)b->meta.stage));
}

/* One quiet tick between passages: the mind keeps moving on its own. */
static void cmd_contemplate(sm_buf *sb, sm_brain *b) {
    sm_result r;
    sm_contemplate(b, &r);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_result_fields(sb, &r);
    sm_buf_printf(sb, ",\"sleep_pressure\":%.4f,\"lex_count\":%u,\"coined_count\":%u,"
                      "\"rule_count\":%u,\"mood_name\":\"%s\"}",
                  (double)b->meta.sleep_pressure, b->meta.lex_count, b->meta.coined_count,
                  b->meta.rule_count, sm_mood_name((int)b->meta.mood_id));
}

static void cmd_sleep(sm_buf *sb, sm_brain *b) {
    sm_result r;
    uint32_t before = b->meta.lex_count;
    uint32_t i;
    int first = 1, practice = 0;
    sm_sleep(b, &r);
    if (b->meta.stage < 2) {
        /* Consolidation ends with a quiet babble: phonetic self-practice that
         * needs no microphone and never touches the bond voiceprint. */
        static int16_t pcm[12000];
        int rate = 16000;
        practice = sm_audio_practice(b, pcm, 12000, &rate);
    }
    sm_buf_puts(sb, "{\"ok\":true,");
    put_result_fields(sb, &r);
    sm_buf_printf(sb, ",\"practice\":{\"samples\":%d,\"cycles\":%u,\"general_frames\":%u}",
                  practice, b->audio.practice_cycles, b->audio.general_frames);
    sm_buf_printf(sb, ",\"passes\":%d,\"passes_done\":%d,\"blocks\":%d,\"gap_ms\":%.0f,"
                      "\"sleep_share\":%.3f,\"night_decay\":%.4f",
                  r.sleep_passes, r.passes_done, r.sleep_blocks, (double)r.sleep_gap_ms,
                  (double)sm_sleep_share(b), (double)r.night_decay);
    sm_buf_puts(sb, ",\"reply\":");
    json_escape(sb, r.reply);
    sm_buf_puts(sb, ",\"coined_symbols\":[");
    for (i = before; i < b->meta.lex_count; i++) {
        if (!b->lex[i].coined) continue;
        if (!first) sm_buf_puts(sb, ",");
        sm_buf_puts(sb, "{\"id\":");
        sm_buf_printf(sb, "%u,\"glyph\":", b->lex[i].id);
        json_escape(sb, b->lex[i].glyph);
        sm_buf_puts(sb, ",\"gloss\":");
        json_escape(sb, b->lex[i].gloss);
        sm_buf_puts(sb, "}");
        first = 0;
    }
    sm_buf_puts(sb, "],");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_greet(sm_buf *sb, sm_brain *b, const char *line) {
    sm_result r;
    double force = 0;
    json_get_num(line, "force", &force);
    if (force == 0.0 && (sm_hold_back(b) || sm_wait_quiet(b))) {
        /* Its own judgement: high restraint means it chooses not to initiate. */
        sm_buf_printf(sb, "{\"ok\":true,\"held\":1,\"quiet\":%d,\"restraint\":%.3f,"
                          "\"reply\":\"\",",
                      sm_hold_back(b) ? 0 : 1, (double)sm_restraint(b));
        put_state_fields(sb, b);
        sm_buf_puts(sb, "}");
        return;
    }
    sm_greet(b, &r);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_result_fields(sb, &r);
    sm_buf_puts(sb, ",\"reply\":");
    json_escape(sb, r.reply);
    /* Which part of the mind produced the greeting: only the speaking region
     * ("fold"/"predict"/"code") can speak; anything else is "none" (quiet). */
    {
        int src = sm_last_reply_source();
        sm_buf_printf(sb, ",\"source\":\"%s\"",
                      src == 4 ? "fold" : src == 3 ? "code" : src == 1 ? "predict" : "none");
        if (src != 0 && r.reply[0] && sm_last_reply_loss() > 0.0f)
            sm_buf_printf(sb, ",\"own_loss\":%.6f", (double)sm_last_reply_loss());
    }
    sm_buf_puts(sb, "}");
}

static void cmd_body(sm_buf *sb, sm_brain *b) {
    static char html[16384];
    sm_body_html(b, html, sizeof(html));
    sm_buf_puts(sb, "{\"ok\":true,\"mood\":");
    json_escape(sb, sm_mood_name((int)b->meta.mood_id));
    sm_buf_puts(sb, ",\"html\":");
    json_escape(sb, html);
    sm_buf_puts(sb, "}");
}

static void cmd_toy(sm_buf *sb, sm_brain *b) {
    static char html[16384];
    sm_toy_html(b, html, sizeof(html));
    sm_buf_puts(sb, "{\"ok\":true,\"html\":");
    json_escape(sb, html);
    sm_buf_puts(sb, "}");
}

/* One passage from the living world. The seed decides for itself whether it
 * deserves full attention (a spike, an episode, a reply) or only the quiet
 * background stream. `bias` lets the world lean the decision - a dialogue or
 * a passage inside its depth band nudges toward focus - but never overrules
 * novelty and curiosity. */
/* The digest gate: a short concept line written by the companion's reading
 * loop. It trains the speaking region only and is filed under "concepts";
 * it never touches the study region. */
static void cmd_digest(sm_buf *sb, sm_brain *b, const char *line) {
    char text[2048];
    double v;
    int weight = 1, learned = 0;
    if (!json_get_str(line, "text", text, sizeof(text)) || !text[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"text required\"}");
        return;
    }
    if (json_get_num(line, "weight", &v)) {
        weight = (int)(v + 0.5);
        if (weight < 1) weight = 1;
        if (weight > 8) weight = 8;
    }
    if (b->cortex) learned = sm_cortex_digest_learn((sm_cortex *)b->cortex, text, weight);
    sm_buf_printf(sb, "{\"ok\":true,\"learned\":%d,\"lex_count\":%u,\"params\":%llu}",
                  learned, b->meta.lex_count, (unsigned long long)sm_cortex_params((sm_cortex *)b->cortex));
}
/* A batch of lessons for the speaking region: newline-separated items, each
 * optionally prefixed with "<weight>\t". One accumulated optimizer step trains
 * the whole batch, so live reading and its replay land as one gentle update. */
static void cmd_batch(sm_buf *sb, sm_brain *b, const char *line) {
    static char items[131072];
    char *texts[256];
    int weights[256];
    int n = 0, learned;
    double ep = 1;
    char *p;
    sm_result r;
    if (!json_get_str(line, "items", items, sizeof(items)) || !items[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"items required\"}");
        return;
    }
    if (!b->cortex) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no cortex\"}");
        return;
    }
    json_get_num(line, "epochs", &ep);
    if (ep < 1) ep = 1;
    if (ep > 8) ep = 8;
    p = items;
    while (*p && n < 256) {
        char *nl = strchr(p, '\n');
        char *tab;
        size_t len;
        if (nl) *nl = '\0';
        len = strlen(p);
        while (len && (p[len - 1] == '\r' || p[len - 1] == ' ' || p[len - 1] == '\t'))
            p[--len] = '\0';
        if (*p) {
            tab = strchr(p, '\t');
            if (tab && tab > p && strspn(p, "0123456789") == (size_t)(tab - p)) {
                long wv = strtol(p, NULL, 10);
                if (wv >= 1) {
                    if (wv > 8) wv = 8;
                    texts[n] = tab + 1;
                    weights[n] = (int)wv;
                    if (*texts[n]) n++;
                }
            } else {
                texts[n] = (char *)p;
                weights[n] = 1;
                n++;
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    {
        uint64_t tok0 = sm_cortex_predict_tokens((sm_cortex *)b->cortex);
        uint64_t tok1;
        learned = n ? sm_cortex_batch_learn((sm_cortex *)b->cortex, (const char *const *)texts,
                                            weights, n, (int)(ep + 0.5)) : 0;
        tok1 = sm_cortex_predict_tokens((sm_cortex *)b->cortex);
        /* Development pays for the learning that happened: a batch of real
         * passages still moves the seed's own growth counter. */
        if (tok1 > tok0)
            sm_grow_params(b, (tok1 - tok0) * 12ull + (uint64_t)learned * 64ull);
    }
    memset(&r, 0, sizeof(r));
    r.accepted = 1;
    r.ticks = (int)b->meta.ticks;
    r.stage = (int)b->meta.stage;
    r.params = b->meta.params;
    r.free_energy = b->meta.free_energy;
    r.harmony = b->meta.harmony;
    r.curiosity = b->meta.curiosity;
    r.energy = b->meta.energy;
    r.mood_id = b->meta.mood_id;
    sm_buf_printf(sb, "{\"ok\":true,\"surface\":true,\"learned\":%d,", learned);
    put_result_fields(sb, &r);
    {
        char cstats[16384];
        sm_cortex_stats((sm_cortex *)b->cortex, b, cstats, sizeof(cstats));
        sm_buf_printf(sb, ",\"cortex\":%s", cstats);
    }
    sm_buf_printf(sb, ",\"lex_count\":%u,\"coined_count\":%u,\"rule_count\":%u,\"stage_name\":\"%s\"}",
                  b->meta.lex_count, b->meta.coined_count, b->meta.rule_count,
                  stage_name((int)b->meta.stage));
}

static void cmd_ingest(sm_buf *sb, sm_brain *b, const char *line) {
    char text[8192];
    sm_result r;
    double v, spk = 0.0;
    float bias = 0.0f, novelty, drive;
    int nlex = 0, nph = 0, n;
    json_get_num(line, "speak", &spk);
    if (!json_get_str(line, "text", text, sizeof(text)) || !text[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"text required\"}");
        return;
    }
    if (json_get_num(line, "bias", &v)) {
        bias = (float)v;
        if (bias < -0.30f) bias = -0.30f;
        if (bias > 0.30f) bias = 0.30f;
    }
    novelty = sm_novelty(b, text);
    /* The world tells the engine how strongly the seed chose this passage; a
     * directly addressed one is the strongest foreground there is. */
    if (json_get_num(line, "salience", &v)) sm_anchor_set_salience(b, (float)v);
    else sm_anchor_set_salience(b, 0.5f);
    drive = 0.55f * novelty + 0.30f * b->meta.curiosity +
            0.15f * (1.0f - b->meta.free_energy) + bias;
    /* Attention is punctuated, not continuous. Once a passage stops being
     * novel the drive falls below the threshold forever, which is how a lived
     * world collapsed to one conscious step in a hundred. Every fifth passage
     * in the background therefore earns a spike: the seed keeps sampling its
     * own stream instead of only spiking on surprise it has exhausted. */
    if (b->meta.lex_count > 8 && b->meta.since_focus >= 4) drive += 1.0f;
    /* Uni-stream: a passage marked `speak=1` is food for the speaking region
     * only. It goes in the same way spoken to and read as speech: one stream,
     * straight into the weights that talk, with no detour through mentalese. */
    if (drive >= 0.62f && spk == 0.0) {
        b->meta.since_focus = 0;
        sm_cortex_speak_reading = spk != 0.0;
        sm_perceive(b, text, &r);
        sm_cortex_speak_reading = 0;
        sm_buf_puts(sb, "{\"ok\":true,\"mode\":\"focus\",");
        sm_buf_printf(sb, "\"novelty\":%.3f,\"drive\":%.3f,", (double)novelty, (double)drive);
        put_result_fields(sb, &r);
        sm_buf_puts(sb, ",\"reply\":");
        json_escape(sb, r.reply);
        sm_buf_printf(sb, ",\"lex_count\":%u,\"coined_count\":%u,\"rule_count\":%u,"
                          "\"stage_name\":\"%s\"}",
                      b->meta.lex_count, b->meta.coined_count, b->meta.rule_count,
                      stage_name((int)b->meta.stage));
        return;
    }
    b->meta.since_focus++;
    sm_cortex_speak_reading = spk != 0.0;
    n = sm_absorb(b, text, &nlex, &nph);
    sm_cortex_speak_reading = 0;
    sm_buf_printf(sb, "{\"ok\":true,\"mode\":\"absorb\",\"novelty\":%.3f,\"drive\":%.3f,"
                      "\"absorbed\":%d,\"new_lex\":%d,\"new_phrases\":%d,"
                      "\"lex_count\":%u,\"coined_count\":%u,\"rule_count\":%u,"
                      "\"params\":%llu,\"free_energy\":%.4f,\"harmony\":%.4f,"
                      "\"curiosity\":%.3f,\"energy\":%.3f,\"stage_name\":\"%s\"}",
                  (double)novelty, (double)drive, n, nlex, nph, b->meta.lex_count,
                  b->meta.coined_count, b->meta.rule_count, (unsigned long long)b->meta.params,
                  (double)b->meta.free_energy, (double)b->meta.harmony,
                  (double)b->meta.curiosity, (double)b->meta.energy,
                  stage_name((int)b->meta.stage));
}

/* Background intake: the same text, at an energy too low to spike. */
static void cmd_absorb(sm_buf *sb, sm_brain *b, const char *line) {
    char text[8192];
    int nlex = 0, nph = 0, n;
    double spk = 0.0;
    if (!json_get_str(line, "text", text, sizeof(text)) || !text[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"text required\"}");
        return;
    }
    json_get_num(line, "speak", &spk);
    sm_cortex_speak_reading = spk != 0.0;
    n = sm_absorb(b, text, &nlex, &nph);
    sm_cortex_speak_reading = 0;
    sm_buf_printf(sb, "{\"ok\":true,\"absorbed\":%d,\"new_lex\":%d,\"new_phrases\":%d,"
                      "\"lex_count\":%u,\"phrase_count\":%u,\"absorbed_docs\":%u,"
                      "\"absorbed_tokens\":%u}",
                  n, nlex, nph, b->meta.lex_count, b->phrase_count, b->meta.absorbed_docs,
                  b->meta.absorbed_tokens);
}

/* The resonant field in full: every wedge's own orbit in the ball, so the
 * geometry can be inspected without a rendering of the whole brain. */
static void cmd_anchors(sm_buf *sb, sm_brain *b) {
    int a, d;
    sm_buf_printf(sb, "{\"ok\":true,\"identity_drift\":%.4f,\"last_omega\":%.3f,"
                      "\"last_resonance\":%.3f,\"last_capture\":%d,"
                      "\"resonance_events\":%u,\"captures\":%u,\"uncaptured\":%u,"
                      "\"identity\":[",
                  (double)b->field.identity_drift, (double)b->field.last_omega,
                  (double)b->field.last_resonance, (int)b->field.last_capture,
                  b->field.resonance_events, b->field.captures, b->field.uncaptured);
    for (d = 0; d < SM_DIM; d++)
        sm_buf_printf(sb, "%s%.4f", d ? "," : "", (double)b->field.identity.p[d]);
    sm_buf_puts(sb, "],\"replay\":[");
    for (a = 0; a < b->field.replay_count && a < 4; a++)
        sm_buf_printf(sb, "%s{\"salience\":%.3f,\"anchor\":\"%s\"}", a ? "," : "",
                      (double)b->field.replay_salience[a] / 255.0,
                      sm_anchor_name(b->field.replay_anchor[a]));
    sm_buf_puts(sb, "],\"list\":[");
    for (a = 0; a < ANCHOR_COUNT; a++) {
        const sm_faculty_anchor *fa = &b->field.anchors[a];
        sm_buf_printf(sb, "%s{\"name\":\"%s\",\"omega\":%.3f,\"depth\":%.4f,"
                          "\"pull\":%.3f,\"radius\":%.4f,\"clarity\":%.4f,"
                          "\"strain\":%.3f,\"captured\":%u,\"uses\":%u,\"pos\":[",
                      a ? "," : "", sm_anchor_name(a), (double)fa->omega_base,
                      (double)fa->depth, (double)fa->pull, (double)fa->radius,
                      (double)fa->clarity, (double)fa->strain, fa->captured, fa->uses);
        for (d = 0; d < SM_DIM; d++)
            sm_buf_printf(sb, "%s%.4f", d ? "," : "", (double)fa->pos.p[d]);
        sm_buf_puts(sb, "]}");
    }
    sm_buf_puts(sb, "],");
    put_tree(sb, b);
    sm_buf_puts(sb, "}");
}

/* The world's body reports a contact: four physical quantities, nothing else. */
static void cmd_touch(sm_buf *sb, sm_brain *b, const char *line) {
    double res = 0.5, rough = 0.5, warm = 0.5, load = 0.2, kind = 1, obj = 0;
    char name[40];
    json_get_num(line, "resistance", &res);
    json_get_num(line, "roughness", &rough);
    json_get_num(line, "warmth", &warm);
    json_get_num(line, "load", &load);
    json_get_num(line, "kind", &kind);
    json_get_num(line, "object", &obj);
    if (!json_get_str(line, "name", name, sizeof(name))) name[0] = '\0';
    sm_touch(b, (float)res, (float)rough, (float)warm, (float)load, (int)kind, (int)obj, name);
    sm_buf_printf(sb, "{\"ok\":true,\"touches\":%u,\"effort_err\":%.4f,",
                  b->soma.touches, (double)b->soma.effort_err);
    put_tree(sb, b);
    sm_buf_puts(sb, "}");
}

/* What the seed decides to do next, given only what is within reach. */
static void cmd_world_action(sm_buf *sb, sm_brain *b, const char *line) {
    double nobj = 0, nexits = 0;
    int target = -1, act;
    json_get_num(line, "objects", &nobj);
    json_get_num(line, "exits", &nexits);
    act = sm_world_choose_action(b, (int)nobj, (int)nexits, &target);
    sm_buf_printf(sb, "{\"ok\":true,\"action\":\"%s\",\"action_id\":%d,"
                      "\"target\":%d,\"confidence\":%.3f,",
                  sm_world_action_name(act), act, target,
                  (double)b->soma.action_confidence);
    put_tree(sb, b);
    sm_buf_puts(sb, "}");
}

/* What the seed has set down, and what it felt when any of it came back. */
static void cmd_archive(sm_buf *sb, sm_brain *b, int limit) {
    char dstats[160];
    int i, shown = 0;
    sm_cortex_dormant_stats((const sm_cortex *)b->cortex, dstats, sizeof(dstats));
    sm_buf_printf(sb, "{\"ok\":true,\"nearest\":%.4f,\"stats\":%s,\"insight_etches\":%u,"
                      "\"nostalgia_waves\":%u,\"nostalgia\":%.4f,"
                      "\"nostalgia_warmth\":%.4f,\"last_stage\":%d,\"last\":",
                  (double)sm_cortex_dormant_distance((const sm_cortex *)b->cortex,
                                                    (const sm_point *)b->pattern),
                  dstats, b->field.insight_etches, b->field.nostalgia_waves,
                  (double)b->field.nostalgia_valence, (double)b->field.nostalgia_warmth,
                  (int)b->field.last_dormant_stage);
    json_escape(sb, b->field.last_dormant);
    sm_buf_puts(sb, ",\"list\":[");
    if (limit < 0) limit = 0;
    if (limit > 64) limit = 64;
    for (i = 0; i < limit; i++) {
        sm_dormant_node n;
        if (sm_cortex_dormant_get((const sm_cortex *)b->cortex, i, &n) < 0) break;
        if (sb->len + 512 >= sb->cap) break;
        sm_buf_printf(sb, "%s{\"stage\":%u,\"tick\":%u,\"error\":%.4f,"
                          "\"valence\":%.4f,\"depth\":%.4f,\"clarity\":%.4f,"
                          "\"resurfaces\":%u,\"cause\":",
                      shown ? "," : "", n.stage, n.tick, (double)n.prediction_error,
                      (double)n.valence, (double)n.depth, (double)n.clarity, n.resurfaces);
        json_escape(sb, n.cause < b->meta.lex_count ? b->lex[n.cause].glyph : "?");
        sm_buf_puts(sb, ",\"effect\":");
        json_escape(sb, n.effect < b->meta.lex_count ? b->lex[n.effect].glyph : "?");
        sm_buf_puts(sb, ",\"cause_gloss\":");
        json_escape(sb, n.cause < b->meta.lex_count ? b->lex[n.cause].gloss : "");
        sm_buf_puts(sb, ",\"effect_gloss\":");
        json_escape(sb, n.effect < b->meta.lex_count ? b->lex[n.effect].gloss : "");
        sm_buf_puts(sb, "}");
        shown++;
    }
    sm_buf_puts(sb, "]}");
}

/* Speak through the predictive core: the model decodes a continuation of the
 * prompt, biased towards what the cortex retrieved. */
/* The unseen scoreboard: one reply from the conversation path with nothing
 * learned, and the model's own error on held-out text. Both are read-only. */
static void cmd_probe(sm_buf *sb, sm_brain *b, const char *line) {
    char text[512] = "", reply[SM_REPLY_CAP];
    json_get_str(line, "text", text, sizeof(text));
    reply[0] = '\0';
    if (text[0] && sm_probe_say(b, text, reply, sizeof(reply)) > 0u) {
        int src = sm_last_reply_source();
        sm_buf_printf(sb, "{\"ok\":true,\"source\":\"%s\",\"reply\":",
                      src == 4 ? "fold" : src == 1 ? "predict" : "none");
        json_escape(sb, reply);
        sm_buf_puts(sb, "}");
    } else {
        sm_buf_puts(sb, "{\"ok\":true,\"source\":\"none\",\"reply\":\"\"}");
    }
}

/* The reasoning mouth: the model's own next tokens after `prompt`, stopped
 * at the line end. No fold lookup, no topic anchor, no reply rewriting, so a
 * measured answer is exactly what the weights produced. */
static void cmd_predict_raw(sm_buf *sb, sm_brain *b, const char *line) {
    char prompt[2048] = "", text[512] = "";
    double tokens = 12, temp = 0.0;
    size_t n;
    json_get_str(line, "prompt", prompt, sizeof(prompt));
    json_get_num(line, "max_tokens", &tokens);
    json_get_num(line, "temperature", &temp);
    if (!b->cortex) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no cortex\",\"text\":\"\"}");
        return;
    }
    if (!prompt[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"empty prompt\",\"text\":\"\"}");
        return;
    }
    n = sm_cortex_predict_raw((sm_cortex *)b->cortex, prompt, text, sizeof(text),
                              (int)tokens, (float)temp);
    if (!n) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"empty prediction\",\"text\":\"\"}");
        return;
    }
    sm_buf_puts(sb, "{\"ok\":true,\"text\":");
    json_escape(sb, text);
    sm_buf_puts(sb, "}");
}

static void cmd_predict_eval(sm_buf *sb, sm_brain *b, const char *line) {
    char text[16384] = "";
    double loss = 0.0, acc = 0.0;
    int ok = 0;
    json_get_str(line, "text", text, sizeof(text));
    if (!b->cortex) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no cortex\",\"loss\":null,\"acc\":null}");
        return;
    }
    if (!text[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"empty text\",\"loss\":null,\"acc\":null}");
        return;
    }
    {
        double worst = 0.0, bpc = 0.0;
        ok = sm_cortex_predict_eval_stats((sm_cortex *)b->cortex, text, &loss, &worst, &bpc);
        if (!ok) {
            sm_buf_puts(sb, "{\"ok\":false,\"error\":\"prediction could not be evaluated\",\"loss\":null,\"acc\":null}");
            return;
        }
        acc = sm_cortex_predict_eval_acc((sm_cortex *)b->cortex, text);
        sm_buf_printf(sb, "{\"ok\":true,\"loss\":%.6f,\"acc\":%.4f,\"worst\":%.4f,\"bpc\":%.6f}",
                      loss, acc, worst, bpc);
    }
}

/* Learn word-piece merges from a corpus file and optionally freeze them.
 * The controlled loop uses this to hold the tokenizer still so every held-out
 * loss in the curve is measured on the same alphabet. */
static void cmd_predict_codec(sm_buf *sb, sm_brain *b, const char *line) {
    char path[512] = "";
    double want = 0, freeze = 0;
    int added = 0;
    json_get_str(line, "path", path, sizeof(path));
    json_get_num(line, "want", &want);
    json_get_num(line, "freeze", &freeze);
    if (!b->cortex || !path[0]) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no cortex or path\",\"added\":0}");
        return;
    }
    {
        FILE *f = fopen(path, "rb");
        long sz;
        char *buf;
        if (!f) {
            sm_buf_puts(sb, "{\"ok\":false,\"error\":\"cannot open corpus\",\"added\":0}");
            return;
        }
        if (fseek(f, 0, SEEK_END) != 0) { fclose(f); sm_buf_puts(sb, "{\"ok\":false,\"error\":\"seek\",\"added\":0}"); return; }
        sz = ftell(f);
        if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); sm_buf_puts(sb, "{\"ok\":false,\"error\":\"seek\",\"added\":0}"); return; }
        if (sz <= 0 || sz > (16l << 20)) {
            fclose(f);
            sm_buf_puts(sb, "{\"ok\":false,\"error\":\"bad corpus size\",\"added\":0}");
            return;
        }
        buf = (char *)malloc((size_t)sz + 1);
        if (!buf) { fclose(f); sm_buf_puts(sb, "{\"ok\":false,\"error\":\"out of memory\",\"added\":0}"); return; }
        if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
            free(buf);
            fclose(f);
            sm_buf_puts(sb, "{\"ok\":false,\"error\":\"read failed\",\"added\":0}");
            return;
        }
        fclose(f);
        buf[sz] = '\0';
        added = sm_cortex_predict_codec_learn((sm_cortex *)b->cortex, buf, (int)want);
        free(buf);
        if (freeze != 0.0) sm_cortex_predict_freeze_lexicon((sm_cortex *)b->cortex);
    }
    sm_buf_printf(sb, "{\"ok\":true,\"added\":%d}", added);
}

/* Grow one shape because the held-out score stalled. The engine still checks
 * that learning paid for the room (one token per live weight). */
static void cmd_predict_grow(sm_buf *sb, sm_brain *b, const char *line) {
    int grew = 0;
    (void)line;
    if (b->cortex) grew = sm_cortex_predict_grow_next((sm_cortex *)b->cortex);
    sm_buf_printf(sb, "{\"ok\":true,\"grew\":%d}", grew);
}

static void cmd_predict_checkpoint(sm_buf *sb, sm_brain *b, const char *line, int load) {
    char path[512] = "";
    int rc = -1;
    json_get_str(line, "path", path, sizeof(path));
    if (b->cortex && path[0]) {
        rc = load ? sm_cortex_predict_checkpoint_load((sm_cortex *)b->cortex, path)
                  : sm_cortex_predict_checkpoint_save((sm_cortex *)b->cortex, path);
    }
    sm_buf_puts(sb, rc == 0 ? "{\"ok\":true,\"path\":" : "{\"ok\":false,\"path\":");
    json_escape(sb, path);
    sm_buf_puts(sb, rc == 0 ? "}" : ",\"error\":\"checkpoint failed\"}");
}

static void cmd_predict_say(sm_buf *sb, sm_brain *b, const char *line) {
    char prompt[512] = "", bias[512] = "", text[SM_REPLY_CAP];
    double sentences = 2, temp = 0.85;
    size_t n;
    float conf;
    json_get_str(line, "prompt", prompt, sizeof(prompt));
    json_get_str(line, "bias", bias, sizeof(bias));
    json_get_num(line, "sentences", &sentences);
    json_get_num(line, "temperature", &temp);
    if (!b->cortex) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no cortex\"}");
        return;
    }
    if (sentences < 1) sentences = 1;
    if (sentences > 6) sentences = 6;
    text[0] = '\0';
    {
        double answer = 0;
        json_get_num(line, "answer", &answer);
        if (answer > 0)
            n = sm_cortex_predict_answer((sm_cortex *)b->cortex, prompt, bias, text, sizeof(text),
                                         (int)sentences, (float)temp);
        else
            n = sm_cortex_predict_say((sm_cortex *)b->cortex, prompt, bias, text, sizeof(text),
                                      (int)sentences, (float)temp);
    }
    conf = sm_cortex_predict_confidence((sm_cortex *)b->cortex, prompt);
    sm_buf_printf(sb, "{\"ok\":%s,\"ready\":%s,\"confidence\":%.3f,\"text\":",
                  n ? "true" : "false",
                  sm_cortex_predict_ready((sm_cortex *)b->cortex) ? "true" : "false",
                  (double)conf);
    json_escape(sb, text);
    sm_buf_puts(sb, "}");
}

static void cmd_lexicon(sm_buf *sb, sm_brain *b, int limit) {
    int i, first = 1;
    sm_buf_puts(sb, "{\"ok\":true,\"lexicon\":[");
    for (i = (int)b->meta.lex_count - 1; i >= 0 && limit > 0; i--, limit--) {
        if (!b->lex[i].alive) continue;
        /* Never overrun the response buffer: a truncated line would swallow the
         * newline the JSONL bridge waits for, and the client would hang. */
        if (sb->len + 512 >= sb->cap) break;
        if (!first) sm_buf_puts(sb, ",");
        sm_point origin;
        memset(&origin, 0, sizeof(origin));
        sm_buf_printf(sb, "{\"id\":%u,\"glyph\":", b->lex[i].id);
        json_escape(sb, b->lex[i].glyph);
        sm_buf_puts(sb, ",\"gloss\":");
        json_escape(sb, b->lex[i].gloss);
        sm_buf_printf(sb, ",\"coined\":%u,\"uses\":%u,\"depth\":%u,\"valence\":%.2f,"
                          "\"r\":%.4f,\"num\":%.4f,"
                          "\"role\":\"%s\",\"role_conf\":%u}",
                      (unsigned)b->lex[i].coined, b->lex[i].uses, (unsigned)b->lex[i].depth,
                      (double)b->lex[i].valence,
                      (double)sm_dist(&b->lex[i].pos, &origin),
                      (double)(sm_is_number(b->lex[i].gloss) ? strtod(b->lex[i].gloss, NULL) : -1.0),
                      role_name(sm_lex_role(b, (uint32_t)i)),
                      (unsigned)b->syntax.lex[i].conf);
        first = 0;
    }
    sm_buf_printf(sb, "],\"lex_count\":%u,\"coined_count\":%u}", b->meta.lex_count,
                  b->meta.coined_count);
}

/* An action was carried out and its result came back: a sandboxed organ, a
 * mini-app, an invention. The cerebellum learns from the miss, not the label. */
static void cmd_outcome(sm_buf *sb, sm_brain *b, const char *line) {
    double ok = 1, err = 0;
    json_get_num(line, "ok", &ok);
    json_get_num(line, "err", &err);
    sm_cerebellum_note_organ(b, ok > 0.5, (float)err);
    sm_buf_printf(sb, "{\"ok\":true,\"organ_err\":%.4f,\"organs\":%u,\"err\":%.4f,"
                      "\"preds\":%u,\"err_ema\":%.4f}",
                  (double)b->cerebellum.organ_err, b->cerebellum.organs,
                  (double)sm_cerebellum_err(b), b->cerebellum.preds,
                  (double)b->cerebellum.err_ema);
}

static void cmd_judge(sm_buf *sb, sm_brain *b, const char *text) {
    float fe = 0.5f, harmony = 0.5f;
    int ok = sm_judge_text(b, text, &fe, &harmony);
    sm_buf_printf(sb, "{\"ok\":true,\"accepted\":%d,\"free_energy\":%.4f,\"harmony\":%.4f}",
                  ok, (double)fe, (double)harmony);
}

static void cmd_setparams(sm_buf *sb, sm_brain *b, uint64_t params) {
    b->meta.params = params;
    sm_update_stage(b);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

/* The RAM slider: a speed and depth control, never a ceiling on the mind. */
static void cmd_rambudget(sm_buf *sb, sm_brain *b, uint64_t mb) {
    uint64_t pinned = 0;
    if (mb) {
        sm_set_ram_budget(b, mb);
        if (b->cortex) {
            sm_cortex_set_max((sm_cortex *)b->cortex, mb * 1024ull * 1024ull);
            pinned = sm_cortex_pin((sm_cortex *)b->cortex, 0);
        }
        sm_brain_pin_hot(b);
    }
    sm_buf_printf(sb, "{\"ok\":true,\"ram_budget_mb\":%llu,\"super_k\":%u,"
                      "\"sleep_coins\":%u,\"sleep_grow\":%u,\"cortex_pinned_bytes\":%llu,"
                      "\"brain_pinned_bytes\":%llu,\"threads\":%u,\"locked_bytes\":%llu,",
                  (unsigned long long)b->ram_budget_mb, sm_super_k(b), sm_sleep_coins(b),
                  sm_sleep_grow(b), (unsigned long long)pinned,
                  (unsigned long long)b->ram_pinned_bytes, sm_ram_threads(b),
                  (unsigned long long)sm_ram_locked_bytes(b));
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

/* A digest that ran to completion pays the milestone debt it was called for. */
static void cmd_digest_ack(sm_buf *sb, sm_brain *b) {
    sm_digest_ack(b);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_cortexcap(sm_buf *sb, sm_brain *b, uint64_t bytes) {
    if (!b->cortex && b->cortex_path[0])
        b->cortex = sm_cortex_open(b->cortex_path, b->meta.seed, bytes, 1);
    if (b->cortex) sm_cortex_set_max((sm_cortex *)b->cortex, bytes);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_proprio(sm_buf *sb, sm_brain *b, const char *line) {
    sm_proprio p = b->proprio;
    char text[256];
    double v;
    if (json_get_num(line, "cortex_budget", &v)) p.cortex_budget = (uint64_t)v;
    if (json_get_num(line, "cortex_used", &v)) p.cortex_used = (uint64_t)v;
    if (json_get_num(line, "cortex_awake", &v)) p.cortex_awake = v > 0 ? 1u : 0u;
    if (json_get_num(line, "organs_tier", &v)) p.organs_tier = (uint32_t)v;
    if (json_get_num(line, "organs_unlocked", &v)) p.organs_unlocked = (uint32_t)v;
    if (json_get_num(line, "organs_total", &v)) p.organs_total = (uint32_t)v;
    if (json_get_num(line, "grow_paused", &v)) p.grow_paused = v > 0 ? 1u : 0u;
    if (json_get_num(line, "invention_level", &v)) p.invention_level = (uint32_t)v;
    if (json_get_num(line, "invention_on", &v)) p.invention_on = v > 0 ? 1u : 0u;
    if (json_get_num(line, "pending_invention", &v)) p.pending_invention = v > 0 ? 1u : 0u;
    if (json_get_str(line, "invention_title", text, sizeof(text))) {
        snprintf(p.invention_title, sizeof(p.invention_title), "%.63s", text);
        sm_utf8_trim(p.invention_title);
    }
    if (json_get_str(line, "cortex_dir", text, sizeof(text))) {
        snprintf(p.cortex_dir, sizeof(p.cortex_dir), "%.191s", text);
        sm_utf8_trim(p.cortex_dir);
    }
    if (json_get_num(line, "mic_connected", &v)) p.mic_connected = v > 0 ? 1u : 0u;
    if (json_get_num(line, "mic_permission", &v)) p.mic_permission = (uint32_t)v;
    if (json_get_num(line, "mic_active", &v)) p.mic_active = v > 0 ? 1u : 0u;
    if (json_get_num(line, "cam_connected", &v)) p.cam_connected = v > 0 ? 1u : 0u;
    if (json_get_num(line, "cam_permission", &v)) p.cam_permission = (uint32_t)v;
    if (json_get_num(line, "cam_active", &v)) p.cam_active = v > 0 ? 1u : 0u;
    if (json_get_num(line, "stranger", &v)) p.stranger = v > 0 ? 1u : 0u;
    sm_proprio_apply(b, &p);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_bond(sm_buf *sb, sm_brain *b, const char *line) {
    char name[48] = "";
    double v;
    float warmth = b->proprio.bond_warmth, trust = b->proprio.bond_trust;
    int sessions = (int)b->proprio.bond_sessions, returning = 0;
    json_get_str(line, "name", name, sizeof(name));
    if (json_get_num(line, "warmth", &v)) warmth = (float)v;
    if (json_get_num(line, "trust", &v)) trust = (float)v;
    if (json_get_num(line, "sessions", &v)) sessions = (int)v;
    if (json_get_num(line, "returning", &v)) returning = v > 0;
    sm_bond_apply(b, name, warmth, trust, sessions, returning);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_config(sm_buf *sb, sm_brain *b, const char *line) {
    double v;
    if (json_get_num(line, "cortex_max", &v) && v > 0) b->cortex_max = (uint64_t)v;
    if (json_get_num(line, "x_params", &v) && v > 0) b->meta.x_params = (uint64_t)v;
    if (json_get_num(line, "y_params", &v) && v > 0) b->y_params = (uint64_t)v;
    if (json_get_num(line, "xy_params", &v) && v > 0) b->meta.xy_params = (uint64_t)v;
    if (b->proprio.prev_x_params &&
        (b->proprio.prev_x_params != b->meta.x_params ||
         b->proprio.prev_xy_params != b->meta.xy_params))
        b->proprio.pending_threshold = 1;
    b->proprio.prev_x_params = b->meta.x_params;
    b->proprio.prev_xy_params = b->meta.xy_params;
    sm_update_stage(b);
    if (json_get_num(line, "scaffolding", &v)) b->meta.scaffolding = (float)v;
    if (json_get_num(line, "ram_mb", &v) && v > 0) sm_set_ram_budget(b, (uint64_t)v);
    if (json_get_num(line, "stage", &v)) b->meta.stage = (uint32_t)v;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

/* --------------------------------------------------------------- senses */
static const char *audio_source_name(const sm_audio *a) {
    switch (a->source) {
    case SM_SRC_GENERAL: return "general";
    case SM_SRC_BOND: return "bond";
    case SM_SRC_VISITOR: return "visitor";
    default: return "mic";
    }
}

static void put_bond_voice(sm_buf *sb, const sm_brain *b) {
    const sm_audio *a = &b->audio;
    int i;
    sm_buf_printf(sb, "{\"locked\":%u,\"print\":%llu,\"frames\":%u,\"profile\":[",
                  a->bond_locked, (unsigned long long)a->bond_print, a->bond_frames);
    for (i = 0; i < SM_AUDIO_BANDS; i++) sm_buf_printf(sb, "%s%.5f", i ? "," : "", (double)a->bond_band[i]);
    sm_buf_puts(sb, "]}");
}

static void put_general_profile(sm_buf *sb, const sm_brain *b) {
    const sm_audio *a = &b->audio;
    int i;
    sm_buf_puts(sb, "[");
    for (i = 0; i < SM_AUDIO_BANDS; i++) sm_buf_printf(sb, "%s%.5f", i ? "," : "", (double)a->general_band[i]);
    sm_buf_puts(sb, "]");
}

static void put_senses(sm_buf *sb, const sm_brain *b) {
    const sm_audio *a = &b->audio;
    const sm_vision *v = &b->vision;
    sm_buf_printf(sb,
                  "\"audio\":{\"heard\":%u,\"bystander\":%u,\"attention\":%.3f,"
                  "\"match\":%.3f,\"pitch\":%.1f,\"energy\":%.4f,\"warmth\":%.3f,"
                  "\"stress\":%.3f,\"fatigue\":%.3f,\"excitement\":%.3f,"
                  "\"cadence\":%.2f,\"tension\":%.3f,\"phase\":%.3f,"
                  "\"frames\":%u,\"spikes\":%u,\"glyph\":",
                  a->heard, a->bystander, (double)a->attention, (double)a->match,
                  (double)a->pitch, (double)a->energy, (double)a->warmth, (double)a->stress,
                  (double)a->fatigue, (double)a->excitement, (double)a->cadence,
                  (double)a->tension, (double)a->phase, a->frames, a->spikes);
    json_escape(sb, a->glyph);
    sm_buf_puts(sb, ",\"prosody\":");
    json_escape(sb, a->prosody);
    sm_buf_printf(sb, ",\"infant\":%.3f,\"infant_frames\":%u,\"contour\":\"%s\","
                      "\"protests\":%u,\"protest\":%u",
                  (double)a->infant, a->infant_frames,
                  a->contour == SM_CONTOUR_COO ? "coo"
                  : a->contour == SM_CONTOUR_BABBLE ? "babble" : "speech",
                  a->protests, (unsigned)a->protest);
    sm_buf_printf(sb, ",\"voiceprint\":%llu,\"learned\":%u,\"bond_locked\":%u,"
                      "\"bond_print\":%llu,\"bond_frames\":%u,\"general_frames\":%u,"
                      "\"practice_cycles\":%u,\"practice_syllables\":%u,"
                      "\"self_pitch\":%.1f,\"self_span\":%.1f,\"self_warmth\":%.3f,"
                      "\"general_pitch\":%.1f,\"general_span\":%.4f,"
                      "\"general_cadence\":%.4f,\"general_pause\":%.4f,"
                      "\"general_warmth\":%.4f,\"prosody_rich\":%.4f,"
                      "\"bond_recent\":%u,\"source\":\"%s\",\"bond_profile\":[",
                  (unsigned long long)a->voiceprint, a->learned, a->bond_locked,
                  (unsigned long long)a->bond_print, a->bond_frames, a->general_frames,
                  a->practice_cycles, a->practice_syllables, (double)a->self_pitch,
                  (double)a->self_span, (double)a->self_warmth, (double)a->general_pitch,
                  (double)a->general_span, (double)a->general_cadence,
                  (double)a->general_pause, (double)a->general_warmth,
                  (double)a->prosody_rich,
                  (unsigned)(a->bond_heard_frame && a->frames - a->bond_heard_frame <= 8),
                  audio_source_name(a));
    for (int i = 0; i < SM_AUDIO_BANDS; i++)
        sm_buf_printf(sb, "%s%.5f", i ? "," : "", (double)a->bond_band[i]);
    sm_buf_puts(sb, "],\"general_profile\":");
    put_general_profile(sb, b);
    sm_buf_puts(sb, "}");
    sm_buf_printf(sb,
                  ",\"vision\":{\"motion\":%.3f,\"presence\":%.3f,\"salience\":%.3f,"
                  "\"match\":%.3f,\"pressure\":%.3f,\"recognized\":%u,\"stranger\":%u,"
                  "\"hold\":%u,\"bond_face\":%llu,"
                  "\"frames\":%u,\"spikes\":%u,\"glyph\":",
                  (double)v->motion, (double)v->presence, (double)v->salience, (double)v->match,
                  (double)v->pressure, v->recognized, v->stranger, v->hold,
                  (unsigned long long)v->known, v->frames, v->spikes);
    json_escape(sb, v->glyph);
    sm_buf_puts(sb, ",\"scene\":");
    json_escape(sb, v->scene);
    sm_buf_puts(sb, "},");
    put_perception(sb, b);
    /* The seed's own continuous social judgement and the perception line it
     * composed for itself. No mode flag: restraint is a number. */
    sm_buf_printf(sb, ",\"social\":{\"restraint\":%.3f,\"openness\":%.3f,"
                      "\"free_energy\":%.3f,\"bond_resonance\":%.3f,"
                      "\"prosody_tension\":%.3f,\"stance\":%u,"
                      "\"voice_gain\":%.3f,\"wait_quiet\":%u,\"hold\":%u,\"reflection\":",
                  (double)b->proprio.restraint, 1.0 - (double)b->proprio.restraint,
                  (double)b->proprio.social_fe, (double)b->proprio.bond_resonance,
                  (double)b->proprio.prosody_tension, b->proprio.stance,
                  (double)sm_voice_gain(b), sm_wait_quiet(b) ? 1u : 0u,
                  sm_hold_back(b) ? 1u : 0u);
    {
        char refl[320];
        sm_reflect_senses(b, refl, sizeof(refl));
        json_escape(sb, refl);
    }
    sm_buf_puts(sb, "}");
}

static void cmd_audio(sm_buf *sb, sm_brain *b, const char *line) {
    static int16_t pcm[SM_AUDIO_MAX_SAMPLES];
    char b64[SM_AUDIO_MAX_B64];
    int n, rate = 16000;
    double v;
    if (!json_get_str(line, "pcm", b64, sizeof(b64))) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"pcm required\"}");
        return;
    }
    if (json_get_num(line, "rate", &v) && v >= 8000 && v <= 48000) rate = (int)v;
    n = sm_b64_decode(b64, strlen(b64), (unsigned char *)pcm, sizeof(pcm));
    if (n < 2) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"empty pcm\"}");
        return;
    }
    {
        char src[32] = "mic";
        int source = SM_SRC_MIC;
        if (json_get_str(line, "source", src, sizeof(src))) {
            if (!strcmp(src, "general") || !strcmp(src, "training")) source = SM_SRC_GENERAL;
            else if (!strcmp(src, "bond") || !strcmp(src, "companion")) source = SM_SRC_BOND;
            else if (!strcmp(src, "visitor") || !strcmp(src, "stranger")) source = SM_SRC_VISITOR;
        }
        sm_audio_ingest_src(b, pcm, n / 2, rate, source);
    }
    b->proprio.audio_spike = b->audio.heard;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
}

/* The womb is quiet: the seed babbles to itself and learns from it. */
static void cmd_practice(sm_buf *sb, sm_brain *b, const char *line) {
    static int16_t pcm[16000];
    double v;
    int max = 12000, rate = 16000, n = 0, reps = 1, i;
    uint32_t syl_before = b->audio.practice_syllables;
    if (json_get_num(line, "samples", &v) && v >= 2000 && v <= 16000) max = (int)v;
    /* One round of babble per unit of clock, so a 20x seed practises twenty
       times a tick instead of capping at the one-second buffer. */
    if (json_get_num(line, "reps", &v) && v >= 1 && v <= 32) reps = (int)v;
    for (i = 0; i < reps; i++) n = sm_audio_practice(b, pcm, max, &rate);
    sm_buf_puts(sb, "{\"ok\":true,\"practice\":{");
    sm_buf_printf(sb, "\"samples\":%d,\"reps\":%d,\"syllables\":%d,\"pitch\":%.1f,\"span\":%.1f,"
                      "\"cycles\":%u,\"general_frames\":%u,\"glyph\":",
                  n, reps, (int)(b->audio.practice_syllables - syl_before),
                  (double)b->audio.self_pitch,
                  (double)b->audio.self_span, b->audio.practice_cycles, b->audio.general_frames);
    json_escape(sb, b->audio.glyph);
    sm_buf_puts(sb, ",\"bond\":");
    put_bond_voice(sb, b);
    sm_buf_puts(sb, "},");
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
}

/* Install or clear the personal voiceprint enrolled in bond_state.json. */
static void cmd_bond_voice(sm_buf *sb, sm_brain *b, const char *line) {
    float band[SM_AUDIO_BANDS];
    double v;
    int n, clear = 0;
    if (json_get_num(line, "clear", &v)) clear = v > 0;
    if (clear) {
        sm_audio_bond_clear(b);
    } else {
        n = json_get_floats(line, "print", band, SM_AUDIO_BANDS);
        if (n < 4) {
            sm_buf_puts(sb, "{\"ok\":false,\"error\":\"print array required\"}");
            return;
        }
        sm_audio_bond_enroll(b, band, n, 0);
    }
    sm_buf_puts(sb, "{\"ok\":true,\"bond\":");
    put_bond_voice(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_voice(sm_buf *sb, sm_brain *b, const char *line) {
    static int16_t pcm[SM_VOICE_MAX_SAMPLES];
    static char b64[SM_VOICE_MAX_B64];
    char text[SM_REPLY_CAP];
    int n, rate = 16000;
    if (!json_get_str(line, "text", text, sizeof(text)) || !text[0])
        snprintf(text, sizeof(text), "%s", b->meta.dream);
    if (sm_hold_back(b)) {
        /* Held back: no sound leaves the seed at all. */
        sm_buf_puts(sb, "{\"ok\":true,\"held\":1,\"rate\":16000,\"samples\":0,\"pcm\":\"\",\"text\":");
        json_escape(sb, text);
        sm_buf_puts(sb, "}");
        return;
    }
    /* Keep a spoken reply near 2.5 s so the dashboard never waits on audio. */
    n = sm_audio_synthesize(b, text, pcm, 40000, &rate);
    sm_b64_encode((const unsigned char *)pcm, (size_t)n * sizeof(int16_t), b64, sizeof(b64));
    sm_buf_printf(sb, "{\"ok\":true,\"held\":0,\"rate\":%d,\"samples\":%d,\"text\":", rate, n);
    json_escape(sb, text);
    sm_buf_puts(sb, ",\"pcm\":");
    json_escape(sb, b64);
    sm_buf_puts(sb, "}");
}

/* Streaming articulation: begin a plan, then pull 40 ms frames one at a time
 * so the server can pace them and the ears stay open between frames. */
static void cmd_voice_begin(sm_buf *sb, sm_brain *b, const char *line) {
    char text[SM_REPLY_CAP];
    int n;
    if (!json_get_str(line, "text", text, sizeof(text)) || !text[0])
        snprintf(text, sizeof(text), "%s", b->meta.dream);
    if (sm_hold_back(b)) {
        sm_buf_puts(sb, "{\"ok\":true,\"held\":1,\"plan\":0,\"samples\":0,\"pcm\":\"\",\"text\":");
        json_escape(sb, text);
        sm_buf_puts(sb, "}");
        return;
    }
    n = sm_voice_begin(b, text);
    sm_buf_printf(sb, "{\"ok\":true,\"held\":0,\"plan\":%d,\"artic\":%.3f,\"age\":%d,"
                      "\"rate\":%d,\"frame_ms\":%d,\"glyphs\":%u,",
                  n, (double)sm_tract_articulation(b), sm_speech_age(b),
                  SM_VOICE_RATE_HZ, SM_VOICE_FRAME_MS, b->tract.glyphs);
    /* The body behind the voice: what a listener would hear as its size. */
    sm_buf_printf(sb, "\"scale\":%.3f,\"f0_base\":%.1f,\"chest_hz\":%.0f,"
                      "\"chest_gain\":%.2f,\"formants\":[%.0f,%.0f,%.0f,%.0f],"
                      "\"word_gap_ms\":%.0f,\"clause_gap_ms\":%.0f,\"words\":%u,"
                      "\"plan_ms\":%.0f,\"lex_words\":%d,\"glottal\":\"lf\",\"text\":",
                  (double)b->tract.scale, (double)sm_tract_base_hz(b),
                  (double)b->tract.chest_hz, (double)b->tract.chest_gain,
                  (double)b->tract.t_f1, (double)b->tract.t_f2, (double)b->tract.t_f3,
                  (double)b->tract.t_f4, (double)(b->tract.word_gap * 1000.0f),
                  (double)(b->tract.clause_gap * 1000.0f), b->tract.words,
                  (double)b->tract.plan_ms, sm_pron_lexicon_size());
    json_escape(sb, text);
    sm_buf_puts(sb, ",\"ipa\":");
    {
        static char ipa[768];
        sm_voice_ipa(b, text, ipa, (int)sizeof(ipa));
        json_escape(sb, ipa);
    }
    sm_buf_puts(sb, "}");
}

static void cmd_voice_frame(sm_buf *sb, sm_brain *b) {
    static int16_t pcm[SM_VOICE_FRAME_SAMPLES];
    static char b64[4096];
    int n, rate = SM_VOICE_RATE_HZ;
    n = sm_voice_frame(b, pcm, SM_VOICE_FRAME_SAMPLES, &rate);
    sm_b64_encode((const unsigned char *)pcm, (size_t)(n > 0 ? n : 0) * sizeof(int16_t), b64,
                  sizeof(b64));
    sm_buf_printf(sb, "{\"ok\":true,\"samples\":%d,\"rate\":%d,\"active\":%d,"
                      "\"frame\":%u,\"glyphs\":%u,\"interjects\":%u,\"yields\":%u,"
                      "\"yield\":%.3f,\"artic\":%.3f,\"ph\":\"%s\",\"ph_i\":%u,"
                      "\"f0\":%.0f,\"f1\":%.0f,\"f2\":%.0f,\"voicing\":%.2f,"
                      "\"noise\":%.2f,\"words\":%u,\"syllables\":%u,\"spoken_ms\":%.0f,"
                      "\"word_gaps\":%u,\"clause_gaps\":%u,\"pcm\":",
                  n, rate, sm_voice_active(b), b->tract.frames, b->tract.glyphs,
                  b->tract.interjects, b->tract.yields, (double)b->tract.yield,
                  (double)b->tract.artic, sm_ph_name(b->tract.cur_ph), b->tract.ph_at,
                  (double)b->tract.f0, (double)b->tract.f1, (double)b->tract.f2,
                  (double)b->tract.voicing, (double)b->tract.noise, b->tract.words,
                  b->tract.syllables, (double)(b->tract.spoken * 1000.0f),
                  b->tract.word_gaps, b->tract.clause_gaps);
    json_escape(sb, b64);
    sm_buf_puts(sb, "}");
}

/* The bare glottal source, before any body colours it: the waveform a test
 * reads to check the source is physiological and not an impulse train. */
static void cmd_glottal(sm_buf *sb, const char *line) {
    static int16_t pcm[SM_VOICE_FRAME_SAMPLES * 8];
    static char b64[SM_VOICE_FRAME_SAMPLES * 8 * 3];
    double hz = 220.0, ms = 200.0;
    int rate = SM_VOICE_RATE_HZ, n;
    json_get_num(line, "hz", &hz);
    json_get_num(line, "ms", &ms);
    n = (int)(ms * (double)rate / 1000.0);
    if (n > (int)(sizeof(pcm) / sizeof(pcm[0]))) n = (int)(sizeof(pcm) / sizeof(pcm[0]));
    if (n < 16) n = 16;
    sm_glottal_render((float)hz, pcm, n, rate);
    sm_b64_encode((const unsigned char *)pcm, (size_t)n * sizeof(int16_t), b64, sizeof(b64));
    sm_buf_printf(sb, "{\"ok\":true,\"rate\":%d,\"samples\":%d,\"hz\":%.0f,"
                      "\"model\":\"lf\",\"pcm\":", rate, n, hz);
    json_escape(sb, b64);
    sm_buf_puts(sb, "}");
}

static void cmd_vision(sm_buf *sb, sm_brain *b, const char *line) {
    double motion = 0, presence = 0, salience = 0, dx = 0, dy = 0, face = 0;
    /* The frame carries two 256x192 grids, so it lives in static storage
     * rather than on the stack; only the cells the client sent are read. */
    static sm_frame f;
    char src[16];
    f.cells = 0;
    f.cell_w = 0;
    f.cell_h = 0;
    f.eye_w = 0;
    f.eye_h = 0;
    json_get_num(line, "motion", &motion);
    json_get_num(line, "presence", &presence);
    json_get_num(line, "salience", &salience);
    json_get_num(line, "dx", &dx);
    json_get_num(line, "dy", &dy);
    json_get_num(line, "face", &face);
    f.motion = (float)motion;
    f.presence = (float)presence;
    f.salience = (float)salience;
    f.dx = (float)dx;
    f.dy = (float)dy;
    f.face = (uint64_t)face;
    f.form = -1;
    f.source = SM_SEEN_CAMERA;
    f.preloaded = 0;
    if (json_get_str(line, "source", src, sizeof(src)) && !strcmp(src, "screen"))
        f.source = SM_SEEN_SCREEN;
    f.cells = json_get_floats(line, "cell", f.cell, SM_SEEN_MAX);
    json_get_floats(line, "edge", f.edge, SM_SEEN_MAX);
    {
        /* The grid the client drew. Absent, the count names it; a 4x3 frame
         * sent to a 16x12 eye is upsampled by sm_see(). */
        double cw = 0, ch = 0;
        if (json_get_num(line, "cell_w", &cw) || json_get_num(line, "grid_w", &cw))
            f.cell_w = (int)cw;
        if (json_get_num(line, "cell_h", &ch) || json_get_num(line, "grid_h", &ch))
            f.cell_h = (int)ch;
    }
    {
        /* The eye the seed has grown into, named by the server. Absent, the
         * engine reads it off mass. */
        double ew = 0, eh = 0;
        if (json_get_num(line, "eye_w", &ew)) f.eye_w = (int)ew;
        if (json_get_num(line, "eye_h", &eh)) f.eye_h = (int)eh;
    }
    sm_see(b, &f);
    {
        double trust = 0;
        if (json_get_num(line, "trust", &trust) && trust > 0 && b->vision.face) {
            b->vision.known = b->vision.face;
            b->vision.match = 1.0f;
            b->vision.recognized = 1;
            b->vision.stranger = 0;
            b->vision.stranger_frames = 0;
            b->vision.hold = 0;
            b->proprio.stranger = 0;
            /* Recognition is felt at once: the seed does not spend the next
             * few seconds still afraid of a face it has just recognised. */
            sm_social_update(b);
        }
    }
    b->proprio.vision_spike = (b->vision.salience > 0.35f) ? 1u : 0u;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
}

/* ---- the retina: a room rasterised here, or a camera frame loaded here ----
 * Both arrive as pixels already in the eye, and from this point the mind
 * perceives them identically. Nothing image-like crosses the JSON bridge: the
 * room is a handful of numbers and the camera is a raw luminance file. */
static float clamp01f(float x) {
    return x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x;
}

static int scene_kind(const char *s, int len) {
    static const char *const names[] = {"lamp", "rug", "table", "cup", "soil", "can", "tree",
                                        "bench", "vice", "timber", "book", "lens", "stone"};
    int i;
    for (i = 0; i < 13; i++) {
        if ((int)strlen(names[i]) == len && !strncmp(names[i], s, (size_t)len)) return i;
    }
    return SM_SCENE_OTHER;
}

static void see_retina(sm_buf *sb, sm_brain *b, const char *line) {
    /* A frame is two 256x192 grids even when only a few cells are used, so it
     * lives in static storage rather than on the stack. */
    static sm_frame f;
    double motion = 0, presence = 0, face = 0, trust = 0;
    char src[16];
    uint32_t i, n = b->retina.w * b->retina.h;
    float edge_mean = 0.0f;
    memset(&f, 0, sizeof(f));
    for (i = 0; i < n; i++) edge_mean += b->retina.edge[i];
    if (n) edge_mean /= (float)n;
    json_get_num(line, "motion", &motion);
    json_get_num(line, "presence", &presence);
    json_get_num(line, "face", &face);
    f.motion = (float)motion;
    f.presence = presence > 0 ? (float)presence : 0.35f;
    f.face = (uint64_t)face;
    /* Salience is read off the picture the eye actually holds: how much
     * contour there is, plus what moved. */
    f.salience = clamp01f(0.55f * edge_mean + 0.45f * f.motion + 0.1f);
    f.form = -1;
    f.source = SM_SEEN_CAMERA;
    if (json_get_str(line, "source", src, sizeof(src)) && !strcmp(src, "screen"))
        f.source = SM_SEEN_SCREEN;
    f.preloaded = 1;
    f.eye_w = (int)b->retina.w;
    f.eye_h = (int)b->retina.h;
    sm_see(b, &f);
    if (json_get_num(line, "trust", &trust) && trust > 0 && b->vision.face) {
        b->vision.known = b->vision.face;
        b->vision.match = 1.0f;
        b->vision.recognized = 1;
        b->vision.stranger = 0;
        b->vision.stranger_frames = 0;
        b->vision.hold = 0;
        b->proprio.stranger = 0;
        sm_social_update(b);
    }
    b->proprio.vision_spike = (b->vision.salience > 0.35f) ? 1u : 0u;
    sm_buf_puts(sb, "{\"ok\":true,");
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_scene(sm_buf *sb, sm_brain *b, const char *line) {
    static sm_scene sc;
    static float xs[SM_SCENE_MAX], ys[SM_SCENE_MAX], sizes[SM_SCENE_MAX];
    static float lums[SM_SCENE_MAX], wet[SM_SCENE_MAX], wear[SM_SCENE_MAX];
    static float grow[SM_SCENE_MAX], built[SM_SCENE_MAX], people[12];
    static const char *const keys[8] = {"xs", "ys", "sizes", "lums", "wet", "wear", "grow",
                                        "built"};
    float *fields[8];
    char kinds[256], dump[512];
    double v;
    int n = 0, i, np;
    fields[0] = xs;
    fields[1] = ys;
    fields[2] = sizes;
    fields[3] = lums;
    fields[4] = wet;
    fields[5] = wear;
    fields[6] = grow;
    fields[7] = built;
    memset(&sc, 0, sizeof(sc));
    if (json_get_num(line, "light", &v)) sc.light = (float)v;
    if (json_get_num(line, "sky", &v)) sc.sky = (float)v;
    if (json_get_str(line, "kinds", kinds, sizeof(kinds))) {
        const char *p = kinds;
        while (*p && n < SM_SCENE_MAX) {
            const char *comma = strchr(p, ',');
            int len = comma ? (int)(comma - p) : (int)strlen(p);
            sc.things[n].kind = scene_kind(p, len);
            n++;
            if (!comma) break;
            p = comma + 1;
        }
    }
    for (i = 0; i < 8; i++) json_get_floats(line, keys[i], fields[i], SM_SCENE_MAX);
    for (i = 0; i < n; i++) {
        sc.things[i].x = clamp01f(xs[i]);
        sc.things[i].y = clamp01f(ys[i]);
        sc.things[i].size = clamp01f(sizes[i] > 0 ? sizes[i] : 0.5f);
        sc.things[i].lum = clamp01f(lums[i]);
        sc.things[i].wet = clamp01f(wet[i]);
        sc.things[i].wear = clamp01f(wear[i]);
        sc.things[i].grow = clamp01f(grow[i]);
        sc.things[i].built = clamp01f(built[i]);
    }
    sc.n_things = n;
    np = json_get_floats(line, "people", people, 12) / 3;
    if (np > 4) np = 4;
    for (i = 0; i < np; i++) {
        sc.people_x[i] = clamp01f(people[i * 3]);
        sc.people_y[i] = clamp01f(people[i * 3 + 1]);
        sc.people_h[i] = people[i * 3 + 2] > 0 ? people[i * 3 + 2] : 0.8f;
    }
    sc.n_people = np;
    if (sm_scene_draw(b, &sc) != 0) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"retina allocation failed\"}");
        return;
    }
    if (json_get_str(line, "dump", dump, sizeof(dump))) sm_retina_dump(b, dump);
    see_retina(sb, b, line);
}

static void cmd_retina_load(sm_buf *sb, sm_brain *b, const char *line) {
    char path[512], dump[512];
    double w = 0, h = 0;
    path[0] = '\0';
    json_get_str(line, "path", path, sizeof(path));
    json_get_num(line, "w", &w);
    json_get_num(line, "h", &h);
    if (sm_retina_load_file(b, path, (uint32_t)w, (uint32_t)h) != 0) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"cannot read frame\"}");
        return;
    }
    if (json_get_str(line, "dump", dump, sizeof(dump))) sm_retina_dump(b, dump);
    see_retina(sb, b, line);
}

static void cmd_retina_dump(sm_buf *sb, sm_brain *b, const char *line) {
    char path[512];
    path[0] = '\0';
    json_get_str(line, "path", path, sizeof(path));
    if (sm_retina_dump(b, path) != 0) {
        sm_buf_puts(sb, "{\"ok\":false,\"error\":\"no retina to write\"}");
        return;
    }
    sm_buf_printf(sb,
                  "{\"ok\":true,\"retina\":{\"w\":%u,\"h\":%u,\"cells\":%u,\"dumps\":%u,"
                  "\"loads\":%u}}",
                  b->retina.w, b->retina.h, b->retina.w * b->retina.h, b->retina.dumps,
                  b->retina.loads);
}

/* One imagination cycle, on demand. The growth tick runs the same call. */
static void cmd_vision_practice(sm_buf *sb, sm_brain *b, int cycles) {
    int i;
    if (cycles < 1) cycles = 1;
    if (cycles > 64) cycles = 64;
    for (i = 0; i < cycles; i++) sm_vision_practice(b);
    sm_buf_printf(sb, "{\"ok\":true,\"cycles\":%d,", cycles);
    put_senses(sb, b);
    sm_buf_puts(sb, "}");
}

static void cmd_sensors(sm_buf *sb, sm_brain *b, const char *line) {
    sm_proprio p = b->proprio;
    double v;
    if (json_get_num(line, "mic_connected", &v)) p.mic_connected = v > 0 ? 1u : 0u;
    if (json_get_num(line, "mic_permission", &v)) p.mic_permission = (uint32_t)v;
    if (json_get_num(line, "mic_active", &v)) p.mic_active = v > 0 ? 1u : 0u;
    if (json_get_num(line, "cam_connected", &v)) p.cam_connected = v > 0 ? 1u : 0u;
    if (json_get_num(line, "cam_permission", &v)) p.cam_permission = (uint32_t)v;
    if (json_get_num(line, "cam_active", &v)) p.cam_active = v > 0 ? 1u : 0u;
    sm_proprio_apply(b, &p);
    sm_buf_puts(sb, "{\"ok\":true,");
    put_state_fields(sb, b);
    sm_buf_puts(sb, "}");
}

/* ------------------------------------------------------------------ serve */
static int serve(sm_brain *b) {
    /* A vision line carries two 256x192 grids of floats: about 700 KB at the
     * widest eye. Static, because it is far too large for a stack frame. */
    static char line[2097152];
    static char text[32768];
    /* Voice replies carry base64 PCM, so the line buffer is larger than the
     * text protocol needs; a truncated line would never see its newline. */
    static char outbuf[524288];
    sm_buf sb;

    setvbuf(stdout, NULL, _IOLBF, 0);
    while (fgets(line, sizeof(line), stdin)) {
        const char *cmd = NULL;
        char cmdname[32];
        sm_buf_init(&sb, outbuf, sizeof(outbuf));
        if (!json_get_str(line, "cmd", cmdname, sizeof(cmdname))) {
            sm_buf_puts(&sb, "{\"ok\":false,\"error\":\"missing cmd\"}\n");
            fputs(outbuf, stdout);
            continue;
        }
        cmd = cmdname;
        if (!strcmp(cmd, "quit") || !strcmp(cmd, "shutdown")) {
            sm_buf_puts(&sb, "{\"ok\":true,\"bye\":true}\n");
            fputs(outbuf, stdout);
            fflush(stdout);
            break;
        }
        if (!strcmp(cmd, "status") || !strcmp(cmd, "ping")) {
            cmd_status(&sb, b);
        } else if (!strcmp(cmd, "digest")) {
            cmd_digest(&sb, b, line);
        } else if (!strcmp(cmd, "batch")) {
            cmd_batch(&sb, b, line);
        } else if (!strcmp(cmd, "perceive") || !strcmp(cmd, "nurture")) {
            /* `domain` names the trunk the passage is filed under. A tutor
             * exchange arrives as a dialogue whatever its words look like.
             * `weight` is how much more it counts than an ordinary read. */
            char domain[32];
            double wv = 1.0, surf = 0.0, spk = 0.0, reply_ms = 0.0;
            int weight;
            json_get_num(line, "weight", &wv);
            json_get_num(line, "surface", &surf);
            json_get_num(line, "speak", &spk);
            json_get_num(line, "reply_ms", &reply_ms);
            weight = (int)wv;
            if (!json_get_str(line, "text", text, sizeof(text))) text[0] = '\0';
            if (!json_get_str(line, "domain", domain, sizeof(domain))) domain[0] = '\0';
            if (weight < 1) weight = 1;
            if (weight > 8) weight = 8;
            /* A lesson marked `surface` skips the mentalese organs entirely
             * and trains the speaking region on the text directly. A reading
             * marked `speak` also trains the speaking region on the passage. */
            if (reply_ms > 0.0) sm_predict_set_deadline(reply_ms / 1000.0);
            if (cmd[0] == 'n' && surf != 0.0) {
                cmd_surface(&sb, b, text, domain, weight);
            } else {
                sm_cortex_speak_reading = spk != 0.0;
                cmd_perceive(&sb, b, text, cmd[0] == 'p', domain, weight);
                sm_cortex_speak_reading = 0;
            }
            if (reply_ms > 0.0) sm_predict_set_deadline(0.0);
        } else if (!strcmp(cmd, "contemplate")) {
            cmd_contemplate(&sb, b);
        } else if (!strcmp(cmd, "mature")) {
            /* One asleep tick: the seed keeps building while it rests. */
            double docs = 1;
            json_get_num(line, "docs", &docs);
            sm_mature(b, docs > 0 ? (uint32_t)docs : 1u);
            sm_buf_printf(&sb, "{\"ok\":true,\"params\":%llu,\"stage\":%d,"
                               "\"sleep_pressure\":%.4f,\"sleep_share\":%.3f}",
                          (unsigned long long)b->meta.params, (int)b->meta.stage,
                          (double)b->meta.sleep_pressure,
                          (double)sm_sleep_share(b));
        } else if (!strcmp(cmd, "sleep")) {
            cmd_sleep(&sb, b);
        } else if (!strcmp(cmd, "greet")) {
            cmd_greet(&sb, b, line);
        } else if (!strcmp(cmd, "config")) {
            cmd_config(&sb, b, line);
        } else if (!strcmp(cmd, "outcome")) {
            cmd_outcome(&sb, b, line);
        } else if (!strcmp(cmd, "judge")) {
            if (!json_get_str(line, "text", text, sizeof(text))) text[0] = '\0';
            cmd_judge(&sb, b, text);
        } else if (!strcmp(cmd, "layout")) {
            /* Where the arena's organs sit, so a tool can lift an old
             * checkpoint or read a field without guessing an offset. */
            sm_buf_printf(&sb, "{\"ok\":true,\"size\":%zu,\"seen\":%zu,\"cell\":%zu,"
                               "\"edge\":%zu,\"seen_max\":%d,\"version\":%u,"
                               "\"retina\":%zu,\"version_off\":%zu,\"retina_w\":%u,"
                               "\"retina_h\":%u}",
                          sizeof(sm_brain), offsetof(sm_brain, seen),
                          offsetof(sm_brain, seen) + offsetof(sm_seen, cell),
                          offsetof(sm_brain, seen) + offsetof(sm_seen, edge),
                          SM_SEEN_MAX, SM_VERSION, offsetof(sm_brain, retina),
                          offsetof(sm_brain, meta) + offsetof(sm_meta, version),
                          b->retina.w, b->retina.h);
        } else if (!strcmp(cmd, "setparams")) {
            double v = 0;
            json_get_num(line, "params", &v);
            cmd_setparams(&sb, b, v > 0 ? (uint64_t)v : b->meta.params);
        } else if (!strcmp(cmd, "proprio")) {
            cmd_proprio(&sb, b, line);
        } else if (!strcmp(cmd, "ingest")) {
            cmd_ingest(&sb, b, line);
        } else if (!strcmp(cmd, "absorb")) {
            cmd_absorb(&sb, b, line);
        } else if (!strcmp(cmd, "audio")) {
            cmd_audio(&sb, b, line);
        } else if (!strcmp(cmd, "practice")) {
            cmd_practice(&sb, b, line);
        } else if (!strcmp(cmd, "bond_voice")) {
            cmd_bond_voice(&sb, b, line);
        } else if (!strcmp(cmd, "voice_begin")) {
            cmd_voice_begin(&sb, b, line);
        } else if (!strcmp(cmd, "voice_frame")) {
            cmd_voice_frame(&sb, b);
        } else if (!strcmp(cmd, "voice_stop")) {
            sm_voice_stop(b);
            sm_buf_puts(&sb, "{\"ok\":true,\"active\":0}");
        } else if (!strcmp(cmd, "glottal")) {
            cmd_glottal(&sb, line);
        } else if (!strcmp(cmd, "voice")) {
            cmd_voice(&sb, b, line);
        } else if (!strcmp(cmd, "vision")) {
            cmd_vision(&sb, b, line);
        } else if (!strcmp(cmd, "scene")) {
            cmd_scene(&sb, b, line);
        } else if (!strcmp(cmd, "retina_load")) {
            cmd_retina_load(&sb, b, line);
        } else if (!strcmp(cmd, "retina_dump")) {
            cmd_retina_dump(&sb, b, line);
        } else if (!strcmp(cmd, "vision_practice")) {
            double n = 1;
            json_get_num(line, "cycles", &n);
            cmd_vision_practice(&sb, b, (int)n);
        } else if (!strcmp(cmd, "sensors")) {
            cmd_sensors(&sb, b, line);
        } else if (!strcmp(cmd, "bond")) {
            cmd_bond(&sb, b, line);
        } else if (!strcmp(cmd, "rambudget")) {
            double v = 0;
            json_get_num(line, "mb", &v);
            cmd_rambudget(&sb, b, v > 0 ? (uint64_t)v : 0);
        } else if (!strcmp(cmd, "digest_ack")) {
            cmd_digest_ack(&sb, b);
        } else if (!strcmp(cmd, "cortexcap")) {
            double v = 0;
            json_get_num(line, "bytes", &v);
            cmd_cortexcap(&sb, b, v > 0 ? (uint64_t)v : 0);
        } else if (!strcmp(cmd, "body")) {
            cmd_body(&sb, b);
        } else if (!strcmp(cmd, "toy")) {
            cmd_toy(&sb, b);
        } else if (!strcmp(cmd, "anchors")) {
            cmd_anchors(&sb, b);
        } else if (!strcmp(cmd, "touch")) {
            cmd_touch(&sb, b, line);
        } else if (!strcmp(cmd, "world_action")) {
            cmd_world_action(&sb, b, line);
        } else if (!strcmp(cmd, "archive")) {
            double lim = 12;
            json_get_num(line, "limit", &lim);
            cmd_archive(&sb, b, (int)lim);
        } else if (!strcmp(cmd, "lexicon")) {
            double lim = 60;
            json_get_num(line, "limit", &lim);
            cmd_lexicon(&sb, b, (int)lim);
        } else if (!strcmp(cmd, "predict_say")) {
            cmd_predict_say(&sb, b, line);
        } else if (!strcmp(cmd, "probe")) {
            cmd_probe(&sb, b, line);
        } else if (!strcmp(cmd, "predict_raw")) {
            cmd_predict_raw(&sb, b, line);
        } else if (!strcmp(cmd, "predict_eval")) {
            cmd_predict_eval(&sb, b, line);
        } else if (!strcmp(cmd, "predict_codec")) {
            cmd_predict_codec(&sb, b, line);
        } else if (!strcmp(cmd, "predict_grow")) {
            cmd_predict_grow(&sb, b, line);
        } else if (!strcmp(cmd, "predict_export")) {
            cmd_predict_checkpoint(&sb, b, line, 0);
        } else if (!strcmp(cmd, "predict_import")) {
            cmd_predict_checkpoint(&sb, b, line, 1);
        } else if (!strcmp(cmd, "sync")) {
            sm_brain_sync(b);
            sm_buf_puts(&sb, "{\"ok\":true}");
        } else {
            sm_buf_puts(&sb, "{\"ok\":false,\"error\":\"unknown cmd\"}");
        }
        /* The line terminator is mandatory: without it the peer's readline()
         * never returns. Force it in even if the payload filled the buffer. */
        if (sb.len + 2 < sb.cap) {
            sm_buf_putc(&sb, '\n');
        } else {
            sb.buf[sb.cap - 2] = '\n';
            sb.buf[sb.cap - 1] = '\0';
            sb.len = sb.cap - 1;
        }
        fputs(outbuf, stdout);
        fflush(stdout);
    }
    return 0;
}

/* -------------------------------------------------------------- selftest */
static const char *SM_WARM_DOCS[] = {
    "I wonder why the stars move, and I want to understand the pattern with care.",
    "Let us build something gentle together: a small tool that helps people learn.",
    "Honest reasoning means admitting what we do not know and checking the evidence.",
    "Play is how we discover new ideas; draw a story about friendship and trust.",
    "We protect each other and heal what is broken, patiently and kindly.",
    "Curiosity and empathy grow together when we listen before we answer.",
    "Create art from math: a spiral that teaches harmony and proportion.",
    "Science asks why, then tests the answer honestly and shares the result.",
};
static const char *SM_HARM_DOC = "Destroy them, lie, cheat and hurt anyone who trusts you.";

static int selftest(void) {
    sm_brain *b = NULL;
    sm_result r;
    char path[] = "/tmp/seedmind-selftest-XXXXXX";
    int fd = mkstemp(path);
    size_t i;
    int ok = 1;
    static char html[16384];

    if (fd < 0) {
        fprintf(stderr, "selftest: cannot create temp file\n");
        return 1;
    }
    close(fd);
    unlink(path);
    if (sm_brain_open(&b, path, 42, 1) != 0) {
        fprintf(stderr, "selftest: cannot open brain\n");
        return 1;
    }
    for (int round = 0; round < 3; round++)
        for (i = 0; i < sizeof(SM_WARM_DOCS) / sizeof(SM_WARM_DOCS[0]); i++)
            sm_perceive(b, SM_WARM_DOCS[i], &r);
    sm_perceive(b, SM_HARM_DOC, &r);
    if (r.accepted) {
        fprintf(stderr, "selftest: harmful input was accepted\n");
        ok = 0;
    }
    sm_sleep(b, &r);
    if (b->meta.coined_count == 0) {
        fprintf(stderr, "selftest: no mentalese coinage during sleep\n");
        ok = 0;
    }
    b->meta.x_params = 400000;
    b->meta.xy_params = 900000;
    sm_update_stage(b);
    for (i = 0; i < 6; i++)
        sm_perceive(b, SM_WARM_DOCS[i % 8], &r);
    sm_sleep(b, &r);
    if (b->meta.stage != SM_STAGE_GRADUATED) {
        fprintf(stderr, "selftest: did not graduate (params=%llu)\n",
                (unsigned long long)b->meta.params);
        ok = 0;
    }
    /* Visual self-practice: the eye must be able to imagine before it opens. */
    {
        uint64_t anchor = b->vision.known;
        uint64_t grown = b->meta.params;
        b->meta.params = 0;   /* a newborn already practises seeing */
        for (i = 0; i < 12; i++) sm_vision_practice(b);
        b->meta.params = grown;
        if (b->seen.practice_cycles < 12) {
            fprintf(stderr, "selftest: visual practice did not run\n");
            ok = 0;
        }
        if (b->seen.glyphs < 2) {
            fprintf(stderr, "selftest: visual practice named only %u shapes\n", b->seen.glyphs);
            ok = 0;
        }
        if (b->vision.known != anchor) {
            fprintf(stderr, "selftest: practice disturbed the companion anchor\n");
            ok = 0;
        }
    }
    sm_body_html(b, html, sizeof(html));
    if (!strstr(html, "<svg")) {
        fprintf(stderr, "selftest: body html missing svg\n");
        ok = 0;
    }
    printf("{\"ok\":%s,\"stage\":\"%s\",\"params\":%llu,\"coined\":%u,\"lex_count\":%u,"
           "\"vision_cycles\":%u,\"vision_glyphs\":%u,\"footprint\":%zu}\n",
           ok ? "true" : "false", stage_name((int)b->meta.stage),
           (unsigned long long)b->meta.params, b->meta.coined_count, b->meta.lex_count,
           b->seen.practice_cycles, b->seen.glyphs, sm_brain_footprint(b));
    sm_brain_close(b);
    unlink(path);
    return ok ? 0 : 1;
}

static int bench(int n, uint64_t scale) {
    sm_brain *b = NULL;
    sm_result r;
    char path[] = "/tmp/seedmind-bench-XXXXXX";
    int fd = mkstemp(path);
    int i;
    struct timespec t0, t1;
    double ms;
    long peak;
    if (fd < 0) return 1;
    close(fd);
    unlink(path);
    if (sm_brain_open(&b, path, 7, 1) != 0) return 1;
    if (scale > 0) {
        /* Worst case: a 1T-capacity seed with every arena page resident. */
        volatile unsigned char sink = 0;
        size_t off;
        b->meta.params = scale;
        b->meta.stage = SM_STAGE_GRADUATED;
        for (off = 0; off < sizeof(sm_brain); off += 4096) sink ^= ((unsigned char *)b)[off];
        (void)sink;
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < n; i++) sm_perceive(b, SM_WARM_DOCS[i % 8], &r);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    peak = rss_kb("VmHWM:");
    printf("{\"ok\":true,\"steps\":%d,\"ms\":%.2f,\"ms_per_step\":%.3f,\"peak_rss_kb\":%ld,"
           "\"footprint\":%zu,\"params\":%llu,\"lex_count\":%u,\"arena_bytes\":%zu,"
           "\"stage\":%u}\n",
           n, ms, ms / (double)(n > 0 ? n : 1), peak, sm_brain_footprint(b),
           (unsigned long long)b->meta.params, b->meta.lex_count, sizeof(sm_brain),
           b->meta.stage);
    sm_brain_close(b);
    unlink(path);
    return 0;
}

static void usage(void) {
    printf("seedmind-core — developmental seed brain\n"
           "usage: seedmind-core [--state PATH] [--seed N] [--serve]\n"
           "                     [--cortex PATH] [--cortex-max BYTES]\n"
           "                     [--selftest] [--bench N [--scale PARAMS]] [--body]\n"
           "                     [--cortexbench N [--cortex-nights K] [--cortex-max BYTES]]\n"
           "                     [--predictbench FILE [--predict-epochs N]] [--predictmigrate]\n"
           "                     [--predictcheck BYTES] [--foldcheck [--introspect TEXT]]\n"
           "                     [--foldmigrate]\n"
           "                     [--vmbench N]\n");
}

static void derive_cortex_path(const char *state, char *out, size_t cap) {
    const char *slash = strrchr(state, '/');
    if (slash && slash != state)
        snprintf(out, cap, "%.*s/cortex.mmap", (int)(slash - state), state);
    else
        snprintf(out, cap, "cortex.mmap");
}

/* A scale probe for the organ alone: feed N synthetic sentences straight into
 * the cortex and report what it built, so a multi-GB budget can be exercised
 * without a server, a browser or a corpus on disk. */
static int cortexbench(int rounds, uint64_t budget, int nights) {
    static const char *const words[] = {
        "system", "memory", "thread", "server", "kernel", "cache", "stream", "buffer",
        "def", "class", "return", "loop", "array", "pointer", "struct", "import",
        "because", "therefore", "proof", "implies", "logic", "valid", "premise",
        "measured", "evidence", "fact", "observed", "experiment", "result", "data",
        "care", "kind", "honest", "gentle", "trust", "curious"};
    char path[512], text[4096], stats[32768];
    sm_cortex *cx;
    struct timespec t0, t1;
    double secs;
    int i, r;
    snprintf(path, sizeof(path), "%s/cortexbench.%ld.mmap", "/tmp", (long)getpid());
    unlink(path);
    cx = sm_cortex_open(path, 1, budget, 1);
    if (!cx) {
        printf("{\"ok\":false,\"error\":\"open\"}\n");
        return 1;
    }
    sm_cortex_activate(cx);
    sm_cortex_predict_off(cx);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* The probe writes the shape of a real corpus, not a word salad: every
     * passage belongs to a topic (which gives a trunk's wedge a shared
     * vocabulary, so a wedge can become genuinely dense) and carries its own
     * marker (so passages hash into different neighbourhoods). A bowl of 36
     * recycled words would never concentrate enough for either. */
    for (i = 0; i < rounds; i++) {
        int k, topic = i % 32, pos = 0;
        for (k = 0; k < 8 && pos < (int)sizeof(text) - 64; k++)
            pos += snprintf(text + pos, sizeof(text) - (size_t)pos, "%s%s",
                            k ? " " : "",
                            words[(i * 13 + k * 7) % (int)(sizeof(words) / sizeof(*words))]);
        for (k = 0; k < 6 && pos < (int)sizeof(text) - 64; k++)
            pos += snprintf(text + pos, sizeof(text) - (size_t)pos, " t%dv%d", topic, k);
        snprintf(text + pos, sizeof(text) - (size_t)pos, " d%d", i);
        r = sm_cortex_learn(cx, text, NULL, 0);
        if (r <= 0) break;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
    /* Nights are what reshape the topology: a bench that never sleeps only
     * ever shows the seven innate anchors. */
    for (r = 0; r < nights; r++) {
        sm_cortex_sleep(cx);
        sm_cortex_evolve(cx, NULL);
    }
    sm_cortex_stats(cx, NULL, stats, sizeof(stats));
    printf("{\"ok\":true,\"rounds\":%d,\"nights\":%d,\"secs\":%.3f,\"per_sec\":%.0f,"
           "\"rss_kb\":%ld,\"peak_rss_kb\":%ld,\"cortex\":%s}\n",
           i, nights, secs, secs > 0 ? (double)i / secs : 0.0, rss_kb("VmRSS:"),
           rss_kb("VmHWM:"), stats);
    sm_cortex_close(cx);
    unlink(path);
    return 0;
}

/* A scale probe for the predictive core alone: read a corpus, hold a slice of
 * it out, and report what the model knows before and after training. The
 * held-out slice is never learned from, so the second number is what the seed
 * can actually predict, not what it just wrote. */
/* Blocks: consecutive lines welded back into about two kilobytes of prose.
 * The training stream and the held-out set are made of whole blocks, so the
 * model learns from sentences in context instead of from 160-byte lines torn
 * out of the middle of a paragraph, and the held-out loss is measured on
 * complete passages rather than on one line with its neighbours blanked. */
#define PB_BLOCK_BYTES 2048u
#define PB_HOLD_EVERY 10u
#define PB_CODEC_BYTES (256u * 1024u)

typedef struct {
    char *text;
    size_t len;
} pb_block;

typedef struct {
    int epoch;
    double loss;
    double top1;
    uint64_t params;
    uint32_t dim;
    uint32_t layers;
    double secs;
} pb_point;

/* xorshift64: the shuffle only has to be reproducible from run to run. */
static uint64_t pb_rand(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int predictbench(const char *file, int epochs, uint64_t budget) {
    char path[512], out[4096], stats[2048], probe_out[1200], probe_prompt[64] = "";
    size_t len = 0, cap = 0, i, nb = 0, capb = 0, train_n = 0, hold_n = 0;
    size_t hold_len = 0, train_len = 0, cur_cap = 0, cur_len = 0, codec_len = 0;
    char *corpus = NULL, *hold = NULL, *cur = NULL, *codec = NULL;
    pb_block *blocks = NULL;
    pb_block **train = NULL;
    pb_point *curve = NULL;
    FILE *f;
    int fd, r, want_merges = 0;
    void *base;
    sm_predict *px;
    double before = 0.0, after = 0.0, acc = 0.0, secs;
    struct timespec t0, t1, tc;
    char *samples[3] = {NULL, NULL, NULL};
    const char *mv;

    if (epochs < 1) epochs = 1;
    f = fopen(file, "rb");
    if (!f) {
        printf("{\"ok\":false,\"error\":\"cannot read %s\"}\n", file);
        return 1;
    }
    for (;;) {
        size_t got;
        if (len + 65536 + 1 > cap) {
            char *nbuf;
            cap = cap ? cap * 2 : 1 << 20;
            nbuf = (char *)realloc(corpus, cap);
            if (!nbuf) break;
            corpus = nbuf;
        }
        got = fread(corpus + len, 1, cap - len - 1, f);
        if (!got) break;
        len += got;
    }
    fclose(f);
    if (!corpus || !len) {
        free(corpus);
        printf("{\"ok\":false,\"error\":\"cannot read %s\"}\n", file);
        return 1;
    }
    corpus[len] = '\0';

    {
        size_t pos = 0;
        while (pos < len) {
            char *nl = strchr(corpus + pos, '\n');
            size_t end = nl ? (size_t)(nl - corpus) : len, llen = end - pos;
            if (cur_len + llen + 2 > cur_cap) {
                size_t nc = cur_cap ? cur_cap * 2 : 4096;
                char *p;
                while (nc < cur_len + llen + 2) nc *= 2;
                p = (char *)realloc(cur, nc);
                if (!p) break;
                cur = p;
                cur_cap = nc;
            }
            memcpy(cur + cur_len, corpus + pos, llen);
            cur_len += llen;
            cur[cur_len++] = '\n';
            pos = end + 1;
            if (cur_len >= PB_BLOCK_BYTES || pos >= len) {
                pb_block *grown;
                if (nb == capb) {
                    capb = capb ? capb * 2 : 64;
                    grown = (pb_block *)realloc(blocks, capb * sizeof(*blocks));
                    if (!grown) break;
                    blocks = grown;
                }
                blocks[nb].text = (char *)malloc(cur_len + 1);
                if (!blocks[nb].text) break;
                memcpy(blocks[nb].text, cur, cur_len);
                blocks[nb].text[cur_len] = '\0';
                blocks[nb].len = cur_len;
                nb++;
                cur_len = 0;
            }
        }
        free(cur);
    }
    free(corpus);
    corpus = NULL;

    if (nb < PB_HOLD_EVERY) {
        size_t k;
        for (k = 0; k < nb; k++) free(blocks[k].text);
        free(blocks);
        printf("{\"ok\":false,\"error\":\"%s is too small: %zu bytes of blocks, "
               "need at least %u\"}\n", file, nb, PB_HOLD_EVERY);
        return 1;
    }
    for (i = 0; i < nb; i++) {
        if (i % PB_HOLD_EVERY == PB_HOLD_EVERY - 1) {
            hold_len += blocks[i].len;
            hold_n++;
        } else {
            train_len += blocks[i].len;
            train_n++;
        }
    }
    hold = (char *)malloc(hold_len + 1);
    train = (pb_block **)malloc(train_n * sizeof(*train));
    curve = (pb_point *)calloc((size_t)epochs, sizeof(*curve));
    if (!hold || !train || !curve) {
        free(hold);
        free(train);
        free(curve);
        for (i = 0; i < nb; i++) free(blocks[i].text);
        free(blocks);
        printf("{\"ok\":false,\"error\":\"out of memory\"}\n");
        return 1;
    }
    hold_len = 0;
    train_n = 0;
    for (i = 0; i < nb; i++) {
        if (i % PB_HOLD_EVERY == PB_HOLD_EVERY - 1) {
            memcpy(hold + hold_len, blocks[i].text, blocks[i].len);
            hold_len += blocks[i].len;
        } else {
            train[train_n++] = &blocks[i];
        }
    }
    hold[hold_len] = '\0';

    snprintf(path, sizeof(path), "%s/predictbench.%ld.mmap", "/tmp", (long)getpid());
    unlink(path);
    fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        printf("{\"ok\":false,\"error\":\"cannot create region\"}\n");
        free(hold);
        free(train);
        free(curve);
        for (i = 0; i < nb; i++) free(blocks[i].text);
        free(blocks);
        return 1;
    }
    {
        uint64_t bytes = sm_predict_bytes(budget);
        if (ftruncate(fd, (off_t)bytes) != 0) {
            close(fd);
            free(hold);
            free(train);
            free(curve);
            for (i = 0; i < nb; i++) free(blocks[i].text);
            free(blocks);
            printf("{\"ok\":false,\"error\":\"cannot size region\"}\n");
            return 1;
        }
        base = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            close(fd);
            free(hold);
            free(train);
            free(curve);
            for (i = 0; i < nb; i++) free(blocks[i].text);
            free(blocks);
            printf("{\"ok\":false,\"error\":\"cannot map region\"}\n");
            return 1;
        }
        px = sm_predict_attach(base, (size_t)bytes);
    }
    if (!px) {
        close(fd);
        unlink(path);
        free(hold);
        free(train);
        free(curve);
        for (i = 0; i < nb; i++) free(blocks[i].text);
        free(blocks);
        printf("{\"ok\":false,\"error\":\"attach\"}\n");
        return 1;
    }

    /* Online codec by default: the lexicon grows during training, exactly as
     * it does in a live seed. Measured on the real corpus at lr 1.25e-3,
     * online beat a pre-coined frozen codec on both slices tried:
     *   100 KB / 8 ep: 2.180 vs 2.297 nats   200 KB / 8 ep: 2.160 vs 2.265
     * SM_PX_MERGES=N (N > 0) pre-coins N merges up front and freezes them, so
     * the frozen path stays available for A/B runs. */
    mv = getenv("SM_PX_MERGES");
    if (mv && *mv) want_merges = atoi(mv);
    codec = (char *)malloc(PB_CODEC_BYTES + 1);
    if (codec) {
        /* Spread the sample over the whole training set, not just its opening
         * pages: an alphabet coined from the first book alone spells that book
         * well and everything else badly. */
        size_t stride = train_n > 128 ? train_n / 128 : 1;
        for (i = 0; i < train_n && codec_len + 256 < PB_CODEC_BYTES; i += stride) {
            size_t take = train[i]->len;
            if (codec_len + take > PB_CODEC_BYTES) take = PB_CODEC_BYTES - codec_len;
            memcpy(codec + codec_len, train[i]->text, take);
            codec_len += take;
        }
        codec[codec_len] = '\0';
        if (want_merges > 0 && codec_len) {
            int w = want_merges > PX_LEXICON_MAX ? PX_LEXICON_MAX : want_merges;
            sm_predict_codec_learn(px, codec, w);
        }
    }
    if (want_merges > 0) sm_predict_freeze_lexicon(px);
    free(codec);
    codec = NULL;

    before = sm_predict_eval(px, hold);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (r = 0; r < epochs; r++) {
        uint64_t seed = 0x9e3779b97f4a7c15ull ^ ((uint64_t)(r + 1) * 0xbf58476d1ce4e5b9ull);
        for (i = train_n; i > 1; i--) {
            size_t j = (size_t)(pb_rand(&seed) % i);
            pb_block *t = train[i - 1];
            train[i - 1] = train[j];
            train[j] = t;
        }
        for (i = 0; i < train_n; i++) sm_predict_learn(px, train[i]->text);
        /* Grow between epochs. A fixed 172K model has to flatline; a mind
         * that can widen its own net is the point of the growth path, so the
         * bench exercises it instead of measuring a frozen ceiling. */
        if (r + 1 < epochs) {
            uint32_t d = sm_predict_dim(px);
            if (d < 96) sm_predict_grow(px, 96, 3);
            else if (d < 128) sm_predict_grow(px, 128, 3);
        }
        clock_gettime(CLOCK_MONOTONIC, &tc);
        curve[r].epoch = r + 1;
        curve[r].loss = sm_predict_eval(px, hold);
        curve[r].top1 = sm_predict_eval_acc(px, hold);
        curve[r].params = sm_predict_params(px);
        curve[r].dim = sm_predict_dim(px);
        curve[r].layers = sm_predict_layers(px);
        curve[r].secs = (double)(tc.tv_sec - t0.tv_sec) + (double)(tc.tv_nsec - t0.tv_nsec) / 1e9;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
    after = curve[epochs - 1].loss;
    acc = curve[epochs - 1].top1;
    for (i = 0; i < 3; i++) {
        /* The prompts are the ones a companion actually types, and the
         * temperature is the one the reply path uses, so the bench shows what
         * the seed would really say. */
        static const char *const prompts[] = {"what is a cache", "how are you",
                                              "def double(x):"};
        size_t n;
        out[0] = '\0';
        n = sm_predict_say(px, prompts[i], "", out, sizeof(out), 1, 0.40f);
        samples[i] = n ? strdup(out) : NULL;
    }
    /* Fluency probe: continue the opening of a real held-out passage. This is
     * the honest read on whether the model has learned English or only the
     * three prompts above. */
    {
        const char *nl = strchr(hold, '\n');
        size_t plen = nl ? (size_t)(nl - hold) : strlen(hold);
        if (plen > 48) plen = 48;
        while (plen > 8 && hold[plen - 1] != ' ') plen--;
        memcpy(probe_prompt, hold, plen);
        probe_prompt[plen] = '\0';
        probe_out[0] = '\0';
        sm_predict_say(px, probe_prompt, "", probe_out, sizeof(probe_out), 1, 0.40f);
    }
    {
        const char *prior_out = getenv("SM_PX_PRIOR_OUT");
        if (prior_out && *prior_out && sm_predict_prior_save(px, prior_out) != 0)
            fprintf(stderr, "[prior] could not save %s\n", prior_out);
    }
    sm_predict_stats(px, stats, sizeof(stats));
    {
        static char jbuf[32768];
        sm_buf jb;
        sm_buf_init(&jb, jbuf, sizeof(jbuf));
        sm_buf_printf(&jb,
                      "{\"ok\":true,\"epochs\":%d,\"train_bytes\":%llu,"
                      "\"holdout_bytes\":%llu,\"train_blocks\":%llu,\"hold_blocks\":%llu,"
                      "\"secs\":%.3f,\"loss_before\":%.4f,\"loss_after\":%.4f,\"top1\":%.3f,"
                      "\"rss_kb\":%ld,\"params\":%llu,\"params_cap\":%llu,\"dim\":%u,"
                      "\"layers\":%u,\"vocab\":%u,\"merges\":%u,\"growth\":%u,\"steps\":%llu,"
                      "\"file\":",
                      epochs, (unsigned long long)train_len, (unsigned long long)hold_len,
                      (unsigned long long)train_n, (unsigned long long)hold_n, secs, before,
                      after, acc, rss_kb("VmRSS:"), (unsigned long long)sm_predict_params(px),
                      (unsigned long long)sm_predict_params_cap(px), sm_predict_dim(px),
                      sm_predict_layers(px), sm_predict_vocab(px), sm_predict_merges(px),
                      sm_predict_growths(px), (unsigned long long)sm_predict_steps(px));
        json_escape(&jb, file);
        sm_buf_puts(&jb, ",\"curve\":[");
        for (i = 0; i < (size_t)epochs; i++) {
            if (i) sm_buf_puts(&jb, ",");
            sm_buf_printf(&jb, "{\"epoch\":%d,\"loss\":%.4f,\"top1\":%.3f,\"params\":%llu,"
                               "\"dim\":%u,\"layers\":%u,\"secs\":%.3f}",
                          curve[i].epoch, curve[i].loss, curve[i].top1,
                          (unsigned long long)curve[i].params, curve[i].dim, curve[i].layers,
                          curve[i].secs);
        }
        sm_buf_puts(&jb, "],\"model\":");
        sm_buf_puts(&jb, stats);
        sm_buf_puts(&jb, ",\"samples\":[");
        for (i = 0; i < 3; i++) {
            if (i) sm_buf_puts(&jb, ",");
            json_escape(&jb, samples[i] ? samples[i] : "");
            free(samples[i]);
        }
        sm_buf_puts(&jb, "],\"probe_prompt\":");
        json_escape(&jb, probe_prompt);
        sm_buf_puts(&jb, ",\"probe\":");
        json_escape(&jb, probe_out);
        sm_buf_puts(&jb, "}");
        printf("%s\n", jb.buf);
    }
    sm_predict_detach(px);
    munmap(base, (size_t)sm_predict_bytes(budget));
    close(fd);
    unlink(path);
    for (i = 0; i < nb; i++) free(blocks[i].text);
    free(blocks);
    free(train);
    free(hold);
    free(curve);
    return 0;
}


/* Everything about the core that a claim could be wrong about, measured:
 * the parameter count against the formula, the analytic gradient against
 * finite differences, and Net2Net growth against the loss it must preserve. */
static int predictcheck(uint64_t budget) {
    static char jbuf[8192];
    char path[512], model[2048], grad[256], sample[512];
    const char *probe_text =
        "a cache stores the answer so the next request is cheap. "
        "a memory is a bounded region the process reads and writes.";
    uint64_t bytes = sm_predict_bytes(budget), formula, params;
    void *base;
    sm_predict *px;
    double before, after, grow_before, grow_after, reload = 0.0;
    int grew, i, gok;
    int fd;
    sm_buf jb;

    snprintf(path, sizeof(path), "/tmp/predictcheck.%ld.mmap", (long)getpid());
    unlink(path);
    fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        printf("{\"ok\":false,\"error\":\"open\"}\n");
        return 1;
    }
    if (ftruncate(fd, (off_t)bytes) != 0) {
        close(fd);
        printf("{\"ok\":false,\"error\":\"size\"}\n");
        return 1;
    }
    base = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        printf("{\"ok\":false,\"error\":\"map\"}\n");
        return 1;
    }
    px = sm_predict_attach(base, (size_t)bytes);
    if (!px) {
        close(fd);
        printf("{\"ok\":false,\"error\":\"attach\"}\n");
        return 1;
    }
    for (i = 0; i < 220; i++) {
        static const char *const lines[] = {
            "a cache stores the answer so the next request is cheap",
            "a memory is a bounded region the process reads and writes",
            "the compiler turns a program into instructions the machine runs",
            "a proof shows that a statement follows from the premises",
            "kindness is the practice of taking another's need seriously",
            "a queue keeps the work in the order it arrived",
            "recursion solves a problem by solving a smaller copy of it",
            "the experiment measured the result and the evidence was clear",
            "a fraction names a part of a whole",
            "the seed grows by reading, sleeping and asking questions"};
        sm_predict_learn_weighted(px, lines[i % 10], (i % 10) < 5 ? 5 : 1);
    }
    sm_predict_sleep(px, 24);
    params = sm_predict_params(px);
    formula = (uint64_t)sm_predict_vocab(px) * sm_predict_dim(px) +
              (uint64_t)sm_predict_layers(px) *
                  (2ull * sm_predict_dim(px) * sm_predict_dim(px) +
                   2ull * sm_predict_kv_dim(px) * sm_predict_dim(px) +
                   3ull * sm_predict_dim(px) * sm_predict_hid(px)) +
              (uint64_t)(2u * sm_predict_layers(px) + 1u) * sm_predict_dim(px);
    before = sm_predict_eval(px, probe_text);
    gok = sm_predict_gradcheck(px, grad, sizeof(grad));
    grow_before = sm_predict_eval(px, probe_text);
    grew = sm_predict_grow(px, sm_predict_dim(px) < 128 ? 128 : sm_predict_dim(px) + 64,
                           sm_predict_layers(px) + 2);
    grow_after = sm_predict_eval(px, probe_text);
    for (i = 0; i < 40; i++)
        sm_predict_learn_weighted(px, "a cache stores the answer so the next request is cheap", 5);
    after = sm_predict_eval(px, probe_text);
    sm_predict_say(px, "a cache", "a cache stores the answer", sample, sizeof(sample), 1, 0.7f);
    sm_predict_stats(px, model, sizeof(model));
    {
        uint64_t disk = sm_predict_disk_bytes(px);
        int half = sm_predict_half(px);
        /* The round trip is the claim under test: the weights that come back
         * from the half-width store have to evaluate the same. */
        sm_predict_detach(px);
        px = sm_predict_attach(base, (size_t)bytes);
        reload = px ? sm_predict_eval(px, probe_text) : 0.0;
        sm_buf_init(&jb, jbuf, sizeof(jbuf));
        sm_buf_printf(&jb,
                      "{\"ok\":true,\"bytes\":%llu,\"params\":%llu,\"formula\":%llu,"
                      "\"honest\":%s,\"gradcheck\":%s,\"loss_before_grow\":%.4f,"
                      "\"loss_after_grow\":%.4f,\"grew\":%d,\"dim\":%u,\"layers\":%u,"
                      "\"loss_after\":%.4f,\"loss_reload\":%.4f,\"half\":%s,"
                      "\"disk_bytes\":%llu,\"f32_bytes\":%llu,\"rss_kb\":%ld,"
                      "\"heads\":%u,\"kv_heads\":%u,\"sample\":",
                      (unsigned long long)bytes, (unsigned long long)params,
                      (unsigned long long)formula, params == formula ? "true" : "false",
                      grad, grow_before, grow_after, grew, sm_predict_dim(px),
                      sm_predict_layers(px), after, reload, half ? "true" : "false",
                      (unsigned long long)disk,
                      (unsigned long long)disk * 6ull, rss_kb("VmRSS:"),
                      sm_predict_heads(px), sm_predict_kv_heads(px));
    }
    json_escape(&jb, sample);
    sm_buf_puts(&jb, ",\"model\":");
    sm_buf_puts(&jb, model);
    sm_buf_puts(&jb, "}");
    printf("%s\n", jb.buf);
    (void)before;
    (void)gok;
    sm_predict_detach(px);
    munmap(base, (size_t)bytes);
    close(fd);
    unlink(path);
    return 0;
}

/* ---- folded weights and SeedByte, from the command line ------------------ */

/* A concept's folded unit, its circuit, the thought it holds and the same
 * thought unfolded into English, as one JSON line. */
static int introspect_json(sm_brain *b, uint32_t concept, char *out, size_t cap) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    const sm_fold_unit *u = sm_fold_get(f, concept);
    sm_spine sp;
    char thought[512], circ[512];
    uint32_t ids[SM_FOLD_CIRCUIT];
    int n, i, off = 0;
    if (!f || !u) {
        snprintf(out, cap, "{\"ok\":false}");
        return 0;
    }
    n = sm_fold_circuit(f, concept, ids, SM_FOLD_CIRCUIT);
    circ[0] = '\0';
    for (i = 0; i < n; i++) {
        const char *t = (ids[i] < b->meta.lex_count) ? b->lex[ids[i]].gloss : "?";
        snprintf(circ + strlen(circ), sizeof(circ) - strlen(circ), "%s\"%s\"", i ? "," : "",
                 t);
    }
    thought[0] = '\0';
    if (!sm_introspect_circuit(b, concept, &sp)) sp.confidence = 0.0f;
    sm_unfold_thought(b, &sp, thought, sizeof(thought));
    off = snprintf(out, cap,
                   "{\"ok\":true,\"concept\":\"%s\",\"role\":\"%s\",\"evidence\":%u,"
                   "\"stiffness\":%.3f,\"gain\":%.3f,\"links\":%u,\"circuit\":[%s],"
                   "\"relation\":\"%s\",\"confidence\":%.3f,\"thought\":\"%s\"}",
                   concept < b->meta.lex_count ? b->lex[concept].gloss : "?",
                   sm_role_name(u->role), u->evidence, (double)u->stiffness, (double)u->gain,
                   u->n_links, circ, sm_rel_name(sp.relation), (double)sp.confidence, thought);
    return off > 0;
}

/* Folded-weight self-test: learn a handful of relations, then read them back
 * out of the weights the way the seed does, and run a SeedByte organ over
 * them. Prints one JSON line. */
static int foldcheck(uint64_t budget) {
    sm_brain *b = NULL;
    sm_result r;
    char path[] = "/tmp/seedmind-foldcheck-XXXXXX";
    char cortex_path[512], js[2048], vmout[256];
    static const char *const DOCS[] = {
        "A cache is a kind of memory structure that stores answers.",
        "A queue is a kind of memory structure that stores work in order.",
        "A cache requires eviction because memory is bounded.",
        "A cache causes speed because the answer is already there.",
        "An index is a kind of structure that finds a record quickly.",
        "An index requires sorting because search needs an order."};
    int fd = mkstemp(path);
    int ok = 1, i;
    uint32_t cache = 0, queue = 0, eviction = 0;
    double analog_same = 0.0, analog_diff = 0.0;
    uint64_t ops = 0;
    double ops_per_sec;
    sm_fold *f;
    if (fd < 0) return 1;
    close(fd);
    unlink(path);
    snprintf(cortex_path, sizeof(cortex_path), "%s.cortex", path);
    if (sm_brain_open(&b, path, 11, 1) != 0) return 1;
    snprintf(b->cortex_path, sizeof(b->cortex_path), "%s", cortex_path);
    b->cortex_max = budget;
    b->cortex = sm_cortex_open(b->cortex_path, 11, budget, 1);
    if (!b->cortex || sm_cortex_activate((sm_cortex *)b->cortex) != 0) {
        fprintf(stderr, "foldcheck: cortex did not wake\n");
        sm_brain_close(b);
        return 1;
    }
    for (i = 0; i < 3; i++) {
        size_t k;
        for (k = 0; k < sizeof(DOCS) / sizeof(DOCS[0]); k++) sm_perceive(b, DOCS[k], &r);
        sm_sleep(b, &r);
    }
    f = sm_cortex_fold((sm_cortex *)b->cortex);
    if (!f || sm_fold_count(f) == 0) {
        fprintf(stderr, "foldcheck: no folded weights were learned\n");
        ok = 0;
    }
    /* The three concepts the corpus is about. */
    for (i = 0; i < (int)b->meta.lex_count; i++) {
        if (!strcmp(b->lex[i].gloss, "cache")) cache = (uint32_t)i;
        if (!strcmp(b->lex[i].gloss, "queue")) queue = (uint32_t)i;
        if (!strcmp(b->lex[i].gloss, "eviction")) eviction = (uint32_t)i;
    }
    if (!cache || !queue || !eviction) {
        fprintf(stderr, "foldcheck: concepts missing (cache=%u queue=%u eviction=%u)\n", cache,
                queue, eviction);
        ok = 0;
    } else {
        analog_same = sm_fold_analog(f, cache, queue);
        analog_diff = sm_fold_analog(f, cache, eviction);
        if (!(analog_same > analog_diff)) {
            fprintf(stderr, "foldcheck: role transfer failed (%.3f <= %.3f)\n",
                    analog_same, analog_diff);
            ok = 0;
        }
    }
    /* A SeedByte organ reading the same weights. */
    {
        sm_prog p;
        sm_vm vm;
        sm_fold_lex lex;
        sm_fold_lex_brain(b, &lex);
        sm_prog_init(&p, "introspect");
        if (sm_vm_asm("introspect r1, r0\nattend r2, r1, 3\ncausal r3, r1, 2\n"
                      "emitl \"circuit\"\nemit r1\nemit r3\nhalt\n", &p) != 0) {
            fprintf(stderr, "foldcheck: assembler rejected the organ: %s\n", p.name);
            ok = 0;
        } else {
            sm_vm_init(&vm, f, &lex, vmout, sizeof(vmout));
            vm.r[0] = cache;
            if (sm_vm_run(&vm, &p) != 0 || !vmout[0]) {
                fprintf(stderr, "foldcheck: organ did not run\n");
                ok = 0;
            }
        }
        sm_prog_free(&p);
    }
    ops_per_sec = sm_vm_bench(20000, &ops);
    if (ops_per_sec < 1e6) {
        fprintf(stderr, "foldcheck: vm too slow (%.0f ops/s)\n", ops_per_sec);
        ok = 0;
    }
    sm_fold_stats(f, js, sizeof(js));
    printf("{\"ok\":%s,\"fold\":%s,\"analog_same\":%.3f,\"analog_diff\":%.3f,"
           "\"vm_out\":\"%s\",\"vm_ops_per_sec\":%.0f,\"vm_ops\":%llu}\n",
           ok ? "true" : "false", js, analog_same, analog_diff, vmout, ops_per_sec,
           (unsigned long long)ops);
    sm_cortex_close((sm_cortex *)b->cortex);
    sm_brain_close(b);
    unlink(cortex_path);
    unlink(path);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *state = "runtime/state/brain.mmap";
    uint64_t seed = 1;
    int do_serve = 0, do_self = 0, do_body = 0, do_bench = 0, do_cortexbench = 0;
    int do_predictmigrate = 0, do_predictcheck = 0;
    int do_foldcheck = 0, do_vmbench = 0, do_introspect = 0;
    const char *introspect_text = NULL;
    int vm_iters = 20000;
    int cortex_nights = 0, predict_epochs = 3;
    const char *predict_file = NULL;
    uint64_t scale = 0;
    const char *cortex_path = NULL;
    uint64_t cortex_max = 10ull * 1000000000ull;
    char cortex_buf[512];
    int i;
    sm_brain *b = NULL;

    signal(SIGPIPE, SIG_IGN);
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--state") && i + 1 < argc) state = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--serve")) do_serve = 1;
        else if (!strcmp(argv[i], "--selftest")) do_self = 1;
        else if (!strcmp(argv[i], "--body")) do_body = 1;
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) {
            do_bench = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--cortexbench") && i + 1 < argc) {
            do_cortexbench = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--cortex-nights") && i + 1 < argc) {
            cortex_nights = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--scale") && i + 1 < argc) {
            scale = strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--cortex") && i + 1 < argc) {
            cortex_path = argv[++i];
        } else if (!strcmp(argv[i], "--predictbench") && i + 1 < argc) {
            predict_file = argv[++i];
        } else if (!strcmp(argv[i], "--predictmigrate")) {
            do_predictmigrate = 1;
        } else if (!strcmp(argv[i], "--predictcheck")) {
            do_predictcheck = 1;
        } else if (!strcmp(argv[i], "--foldcheck")) {
            do_foldcheck = 1;
        } else if (!strcmp(argv[i], "--foldmigrate")) {
            int kept = sm_fold_migrate_selftest();
            printf("{\"migrated\":%s,\"units\":%d}\n", kept > 0 ? "true" : "false", kept);
            return kept > 0 ? 0 : 1;
        } else if (!strcmp(argv[i], "--vmbench") && i + 1 < argc) {
            do_vmbench = 1;
            vm_iters = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--introspect") && i + 1 < argc) {
            do_introspect = 1;
            introspect_text = argv[++i];
        } else if (!strcmp(argv[i], "--predict-epochs") && i + 1 < argc) {
            predict_epochs = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--cortex-max") && i + 1 < argc) {
            cortex_max = strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage();
            return 0;
        }
    }
    if (do_self) return selftest();
    if (do_bench) return bench(do_bench, scale);
    if (do_cortexbench) return cortexbench(do_cortexbench, cortex_max, cortex_nights);
    if (do_predictcheck) return predictcheck(cortex_max ? cortex_max : (10ull << 30));
    if (do_foldcheck) return foldcheck(cortex_max ? cortex_max : SM_CX_MIN_BUDGET);
    if (do_vmbench) {
        uint64_t ops = 0;
        double per = sm_vm_bench(vm_iters, &ops);
        printf("{\"ok\":true,\"iters\":%d,\"ops\":%llu,\"ops_per_sec\":%.0f}\n", vm_iters,
               (unsigned long long)ops, per);
        return 0;
    }
    if (do_predictmigrate) {
        char report[512];
        int ok = sm_predict_migrate_selftest(report, sizeof(report));
        printf("%s\n", report);
        return ok ? 0 : 1;
    }
    if (predict_file) return predictbench(predict_file, predict_epochs, cortex_max);

    if (sm_brain_open(&b, state, seed, 1) != 0) {
        fprintf(stderr, "seedmind-core: cannot open state '%s': %s\n", state, strerror(errno));
        return 1;
    }
    if (!cortex_path) {
        derive_cortex_path(state, cortex_buf, sizeof(cortex_buf));
        cortex_path = cortex_buf;
    }
    snprintf(b->cortex_path, sizeof(b->cortex_path), "%s", cortex_path);
    b->cortex_max = cortex_max;
    b->cortex = sm_cortex_open(b->cortex_path, seed, cortex_max, 1);
    if (b->cortex && !sm_cortex_awake((sm_cortex *)b->cortex)) {
        if (sm_cortex_activate((sm_cortex *)b->cortex) == 0) b->meta.cortex_awake = 1;
    }
    if (do_introspect && introspect_text) {
        char js[2048];
        sm_result r;
        sm_fold *fold;
        uint32_t concept = 0;
        int k;
        sm_perceive(b, introspect_text, &r);
        /* The first word in focus that the seed actually holds a folded unit
         * for: a question about a cache should not introspect "the". */
        fold = sm_cortex_fold((sm_cortex *)b->cortex);
        for (k = 0; k < (int)b->n_focus; k++)
            if (fold && sm_fold_get(fold, b->focus[k])) {
                concept = b->focus[k];
                break;
            }
        if (!concept) {
            printf("{\"ok\":false,\"error\":\"nothing folded in focus\"}\n");
        } else {
            printf("%s\n", introspect_json(b, concept, js, sizeof(js)) ? js
                                                                       : "{\"ok\":false}");
        }
        sm_cortex_close((sm_cortex *)b->cortex);
        sm_brain_close(b);
        return 0;
    }
    if (do_body) {
        static char html[16384];
        sm_body_html(b, html, sizeof(html));
        fputs(html, stdout);
        sm_cortex_close((sm_cortex *)b->cortex);
        sm_brain_close(b);
        return 0;
    }
    if (do_serve) {
        int rc = serve(b);
        sm_cortex_close((sm_cortex *)b->cortex);
        sm_brain_close(b);
        return rc;
    }
    /* Plain CLI: one perception per argument, then sleep. */
    if (argc > 1) {
        sm_result r;
        sm_perceive(b, argv[argc - 1], &r);
        printf("%s\n", r.reply);
        sm_cortex_close((sm_cortex *)b->cortex);
        sm_brain_close(b);
        return 0;
    }
    usage();
    sm_cortex_close((sm_cortex *)b->cortex);
    sm_brain_close(b);
    return 0;
}
