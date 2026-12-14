/* SeedMind — fused 10-pillar developmental seed brain.
 *
 * Core types: 32-D Poincare-ball hyperbolics, complex phase waves, liquid ODE
 * neurons with event-driven spikes, 8-branch tensor superposition, active
 * inference attractors, causal micro-rules, ontogenetic growth.
 *
 * Everything lives in a memory-mapped arena so the resident set stays tiny.
 */
#ifndef SEED_CORE_H
#define SEED_CORE_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SM_DIM 32
#define SM_BRANCHES 8
#define SM_VALUES 5
/* Capacities sized for the 10B -> 1T ontogenetic arc: compact hyperbolic
 * branches stand in for a trillion virtual weights, so the arena stays in the
 * tens of megabytes while the seed's vocabulary and rule set keep expanding. */
#define SM_MAX_LEXICON 49152
#define SM_MAX_NEURONS 8192
#define SM_MAX_SYNAPSES 262144
#define SM_MAX_EPISODES 16384
#define SM_MAX_RULES 32768
#define SM_MAX_PHRASES 32768
#define SM_MAX_TRACE_IDS 64
#define SM_GLYPH_CAP 24
#define SM_GLOSS_CAP 96
#define SM_REPLY_CAP 1400
#define SM_HISTORY 8
#define SM_ARENA_MAX (64u * 1024u * 1024u)

#define SM_MAGIC 0x53454544u /* "SEED" */
#define SM_VERSION 8u

enum { SM_STAGE_WOMB = 0, SM_STAGE_PATHWAY = 1, SM_STAGE_GRADUATED = 2 };

enum { SM_MOOD_CURIOUS = 0, SM_MOOD_REFLECTIVE, SM_MOOD_PLAYFUL, SM_MOOD_FOCUSED, SM_MOOD_FRANK };

/* A point on the 32-D Poincare ball (all coordinates inside the unit ball). */
typedef struct {
    float p[SM_DIM];
} sm_point;

/* A complex phase wave A * e^(i*theta), stored as re + i*im. */
typedef struct {
    float re;
    float im;
} sm_cphase;

typedef struct {
    uint32_t id;
    uint64_t hash;
    char glyph[SM_GLYPH_CAP];
    char gloss[SM_GLOSS_CAP];
    sm_point pos;
    float phase;
    float amp;
    float energy;
    float valence;
    uint32_t uses;
    uint32_t parent;
    uint16_t depth;
    uint8_t coined;
    uint8_t alive;
} sm_lexeme;

typedef struct {
    float v;
    float adapt;
    float leak;
    float gain;
    float phase;
    float threshold;
    uint32_t spikes;
    uint8_t active;
} sm_neuron;

typedef struct {
    uint32_t src;
    uint32_t dst;
    float w;
    float phase;
} sm_synapse;

typedef struct {
    sm_cphase wave[SM_DIM];
    float free_energy;
    float coherence;
    float harmony;
    float amplitude;
    uint32_t support;
    uint32_t trace[8];
    uint8_t used;
} sm_branch;

/* A learned word trigram: the seed's own phrase memory, the raw material it
 * recombines when it speaks. Nothing here is a canned sentence. */
typedef struct {
    uint32_t w[3];
    uint32_t count;
} sm_phrase;

typedef struct {
    uint32_t cause;
    uint32_t effect;
    uint32_t support;
    uint32_t id;
    float strength;
    uint8_t coined;
    uint8_t alive;
} sm_rule;

typedef struct {
    uint64_t hash;
    uint32_t tick;
    uint32_t lex[4];
    float surprise;
    float valence;
    uint8_t consolidated;
} sm_episode;

typedef struct {
    char name[24];
    sm_point basin;
    float strength;
    float resonance;
} sm_value;

/* Proprioception: the seed's live awareness of its own body and settings.
 * Pushed by the server whenever anything changes, persisted in the arena. */
typedef struct {
    uint64_t cortex_budget;
    uint64_t cortex_used;
    uint64_t prev_x_params;
    uint64_t prev_xy_params;
    uint32_t cortex_awake;
    uint32_t organs_tier;      /* 0 locked, 1 sandbox, 2 open */
    uint32_t organs_unlocked;
    uint32_t organs_total;
    uint32_t grow_paused;
    uint32_t invention_level;  /* 0 locked, 1 guided, 2 full studio */
    uint32_t invention_on;
    uint32_t pending_cortex;
    uint32_t pending_organs;
    uint32_t pending_threshold;
    uint32_t pending_pause;
    uint32_t pending_invention;
    uint32_t companion_set;
    uint32_t bond_sessions;
    uint32_t returning;
    uint32_t prev_stage;
    float bond_warmth;
    float bond_trust;
    sm_point companion_basin;
    char companion[48];
    char cortex_dir[192];
    char invention_title[64];
} sm_proprio;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t seed;
    uint64_t ticks;
    uint64_t wake_cycles;
    uint64_t sleep_cycles;
    uint64_t params;
    uint64_t x_params;
    uint64_t xy_params;
    uint64_t rng;
    float free_energy;
    float harmony;
    float energy;
    float curiosity;
    float mood;
    float sleep_pressure;
    float scaffolding;
    float temp;
    float value_stability;
    uint32_t stage;
    uint32_t mood_id;
    uint32_t lex_count;
    uint32_t coined_count;
    uint32_t rule_count;
    uint32_t episode_count;
    uint32_t branch_count;
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_active;
    uint32_t last_ticks;
    uint32_t last_spikes;
    uint32_t amnesia_cycles;
    uint32_t cortex_awake;
    uint32_t flags;
    char dream[256];
} sm_meta;

typedef struct {
    int accepted;
    int ticks;
    int spikes;
    int n_ids;
    int coined;
    int stage;
    int declined;
    int mood_id;
    float free_energy;
    float harmony;
    float curiosity;
    float energy;
    float mood;
    float scaffolding;
    float basin_resonance;
    uint64_t params;
    int ids[SM_MAX_TRACE_IDS];
    char trace[640];
    char reply[SM_REPLY_CAP];
    char basin[24];
    char intent[16];
    int age;
    char age_name[16];
    char thought[256];
} sm_result;

typedef struct {
    sm_meta meta;
    sm_lexeme lex[SM_MAX_LEXICON];
    sm_neuron neurons[SM_MAX_NEURONS];
    sm_synapse syn[SM_MAX_SYNAPSES];
    sm_branch branches[SM_BRANCHES];
    sm_rule rules[SM_MAX_RULES];
    sm_phrase phrases[SM_MAX_PHRASES];
    sm_episode episodes[SM_MAX_EPISODES];
    sm_value values[SM_VALUES];
    uint32_t active[SM_MAX_NEURONS];
    uint32_t n_active;
    uint32_t focus[8];
    uint32_t n_focus;
    /* Recent utterances, so the seed never repeats a sentence verbatim. */
    char history[SM_HISTORY][SM_REPLY_CAP];
    uint32_t history_count;
    uint32_t history_head;
    uint32_t phrase_count;
    uint32_t last_opener;
    uint32_t last_closer;
    uint32_t last_variant[8];
    sm_cphase collapsed[SM_DIM];
    float pattern[SM_DIM];
    sm_point dissonance;
    sm_proprio proprio;
    void *cortex; /* attached sm_cortex, set at runtime; never persisted */
    char cortex_path[512];
    uint64_t cortex_max;
    int mapped; /* 1 when the arena is an mmap region owned by this struct */
    void *map_base;
    size_t map_len;
    char path[512];
} sm_brain;

/* ---- tiny bounded string builder ---------------------------------------- */
typedef struct {
    char *buf;
    size_t cap;
    size_t len;
} sm_buf;

static inline void sm_buf_init(sm_buf *b, char *buf, size_t cap) {
    b->buf = buf;
    b->cap = cap;
    b->len = 0;
    if (cap) buf[0] = '\0';
}

static inline void sm_buf_putc(sm_buf *b, char c) {
    if (b->len + 1 < b->cap) {
        b->buf[b->len++] = c;
        b->buf[b->len] = '\0';
    }
}

static inline void sm_buf_puts(sm_buf *b, const char *s) {
    while (s && *s) sm_buf_putc(b, *s++);
}

static inline void sm_buf_printf(sm_buf *b, const char *fmt, ...) {
    va_list ap;
    int n;
    if (b->len + 1 >= b->cap) return;
    va_start(ap, fmt);
    n = vsnprintf(b->buf + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    b->len += (size_t)n;
    if (b->len >= b->cap) b->len = b->cap - 1;
}

/* ---- hashing ------------------------------------------------------------ */
uint64_t sm_hash64(const char *s, size_t n);
float sm_rand01(uint64_t *state);

/* ---- geometry ----------------------------------------------------------- */
void sm_point_zero(sm_point *p);
float sm_norm(const sm_point *p);
void sm_project(sm_point *p);
float sm_dist(const sm_point *a, const sm_point *b);
void sm_point_from_hash(uint64_t h, sm_point *p);
void sm_point_lerp(sm_point *dst, const sm_point *target, float alpha);

/* ---- mentalese ---------------------------------------------------------- */
void sm_glyph_for(uint64_t hash, char *out, size_t cap);
int sm_lex_find(const sm_brain *b, uint64_t hash);
int sm_tokenize(const char *text, char out[][32], int max);
int sm_anchor_value(const char *word);
void sm_values_setup(sm_brain *b);
int sm_lex_intern(sm_brain *b, const char *word);
int sm_lex_coin(sm_brain *b, const char *gloss, uint32_t parent, const uint32_t *members, int nmem);
int sm_mentalese_encode(sm_brain *b, const char *text, int *ids, int max_ids);
void sm_mentalese_decode(const sm_brain *b, const int *ids, int n, char *out, size_t cap);
void sm_mentalese_trace(const sm_brain *b, const int *ids, int n, char *out, size_t cap);
int sm_lex_save(const sm_brain *b, const char *path);
int sm_lex_load(sm_brain *b, const char *path);
const char *sm_mood_name(int mood_id);

/* ---- brain -------------------------------------------------------------- */
void sm_brain_setup(sm_brain *b, uint64_t seed);
int sm_superpose(sm_brain *b, const int *ids, const int *neg, int n);
int sm_liquid_run(sm_brain *b, float *free_energy_out);
int sm_judge(sm_brain *b, float fe, float harmony);
int sm_perceive(sm_brain *b, const char *text, sm_result *out);
void sm_greet(sm_brain *b, sm_result *out);
void sm_sleep(sm_brain *b, sm_result *out);
void sm_grow_params(sm_brain *b, uint64_t delta);
void sm_update_stage(sm_brain *b);
int sm_body_html(sm_brain *b, char *out, size_t cap);
int sm_toy_html(sm_brain *b, char *out, size_t cap);
void sm_refresh_mood(sm_brain *b);
int sm_judge_text(sm_brain *b, const char *text, float *fe, float *harmony);
void sm_proprio_apply(sm_brain *b, const sm_proprio *in);
void sm_bond_apply(sm_brain *b, const char *name, float warmth, float trust, int sessions,
                   int returning);
void sm_proprio_consume(sm_brain *b);
int sm_speech_age(const sm_brain *b);
const char *sm_speech_age_name(int age);

/* ---- persistence -------------------------------------------------------- */
int sm_brain_open(sm_brain **out, const char *path, uint64_t seed, int create);
void sm_brain_sync(sm_brain *b);
void sm_brain_close(sm_brain *b);
size_t sm_brain_footprint(const sm_brain *b);

/* ---- cortex: the expandable memory organ, dormant until womb exit --------- */
typedef struct sm_cortex sm_cortex;

sm_cortex *sm_cortex_open(const char *path, uint64_t seed, uint64_t max_bytes, int create);
void sm_cortex_close(sm_cortex *cx);
int sm_cortex_awake(const sm_cortex *cx);
int sm_cortex_activate(sm_cortex *cx);
int sm_cortex_learn(sm_cortex *cx, const char *text, const int *ids, int n);
int sm_cortex_sleep(sm_cortex *cx);
int sm_cortex_set_max(sm_cortex *cx, uint64_t max_bytes);
int sm_cortex_save(sm_cortex *cx);
void sm_cortex_stats(const sm_cortex *cx, char *out, size_t cap);
int sm_cortex_cluster_count(const sm_cortex *cx);
int sm_cortex_node_count(const sm_cortex *cx);
int sm_cortex_pick(const sm_cortex *cx, uint32_t salt, char *label, size_t cap, uint32_t *ids,
                   int max_ids);

#endif /* SEED_CORE_H */
