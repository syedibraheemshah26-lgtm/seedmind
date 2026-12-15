/* Mentalese: the seed's self-invented internal language.
 *
 * Human text is compiled at the sensory boundary into compressed concept
 * glyphs, each anchored on the 32-D Poincare ball. During sleep the seed
 * coins new glyphs that stand for whole recurring concept trees.
 */
#include "seed_core.h"

#include <ctype.h>
#include <math.h>
#include <stdlib.h>

/* ------------------------------------------------------------------ hash */
uint64_t sm_hash64(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ull;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

float sm_rand01(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return (float)((x >> 11) & 0xFFFFFF) / 16777215.0f;
}

/* -------------------------------------------------------------- geometry */
void sm_point_zero(sm_point *p) { memset(p->p, 0, sizeof(p->p)); }

float sm_norm(const sm_point *p) {
    double s = 0.0;
    int i;
    for (i = 0; i < SM_DIM; i++) s += (double)p->p[i] * (double)p->p[i];
    return (float)sqrt(s);
}

/* Keep every point strictly inside the Poincare ball (curvature -1). */
void sm_project(sm_point *p) {
    const float limit = 0.985f;
    float n = sm_norm(p);
    int i;
    if (!isfinite(n)) {
        sm_point_zero(p);
        return;
    }
    if (n > limit) {
        float s = limit / n;
        for (i = 0; i < SM_DIM; i++) p->p[i] *= s;
    }
}

/* Geodesic distance: acosh(1 + 2|u-v|^2 / ((1-|u|^2)(1-|v|^2))). */
float sm_dist(const sm_point *a, const sm_point *b) {
    double diff = 0.0, na = 0.0, nb = 0.0, denom, arg;
    int i;
    for (i = 0; i < SM_DIM; i++) {
        double d = (double)a->p[i] - (double)b->p[i];
        diff += d * d;
        na += (double)a->p[i] * (double)a->p[i];
        nb += (double)b->p[i] * (double)b->p[i];
    }
    if (na > 0.999) na = 0.999;
    if (nb > 0.999) nb = 0.999;
    denom = (1.0 - na) * (1.0 - nb);
    if (denom < 1e-6) denom = 1e-6;
    arg = 1.0 + 2.0 * diff / denom;
    if (arg < 1.0) arg = 1.0;
    return (float)log(arg + sqrt(arg * arg - 1.0));
}

void sm_point_from_hash(uint64_t h, sm_point *p) {
    int i;
    double s = 0.0;
    uint64_t st = h | 1ull;
    for (i = 0; i < SM_DIM; i++) {
        p->p[i] = (sm_rand01(&st) * 2.0f - 1.0f);
        s += (double)p->p[i] * (double)p->p[i];
    }
    s = sqrt(s);
    if (s < 1e-6) {
        p->p[0] = 0.05f;
        return;
    }
    /* Spread concepts through the ball but keep room for geodesics. */
    {
        float radius = 0.30f + 0.55f * (float)((h >> 11) & 0xFFFF) / 65535.0f;
        for (i = 0; i < SM_DIM; i++) p->p[i] = (float)(p->p[i] / s) * radius;
    }
    sm_project(p);
}

void sm_point_lerp(sm_point *dst, const sm_point *target, float alpha) {
    int i;
    if (alpha <= 0.0f) return;
    if (alpha > 1.0f) alpha = 1.0f;
    for (i = 0; i < SM_DIM; i++)
        dst->p[i] += alpha * (target->p[i] - dst->p[i]);
    sm_project(dst);
}

/* ---------------------------------------------------------------- glyphs */
static const char *const SM_GLYPHS[16] = {
    "\xe2\x9f\x90", "\xe2\x9f\x91", "\xe2\x9f\x92", "\xe2\x9f\x93",
    "\xe2\x9f\x94", "\xe2\x9f\x95", "\xe2\x9f\x96", "\xe2\x9f\x97",
    "\xe2\x8c\xac", "\xe2\x8d\x9f", "\xe2\x8e\x94", "\xe2\x8f\xa3",
    "\xe2\x97\x88", "\xe2\xac\xa1", "\xe2\xac\xa2", "\xe2\x8c\x98"};

static const char *const SM_COIN_MARK = "\xe2\x9c\xa6"; /* U+2726 */

static void sm_base36(uint64_t v, char *out, int n) {
    static const char *digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    int i;
    for (i = n - 1; i >= 0; i--) {
        out[i] = digits[v % 36];
        v /= 36;
    }
    out[n] = '\0';
}

void sm_glyph_for(uint64_t hash, char *out, size_t cap) {
    char tail[4];
    const char *head = SM_GLYPHS[(hash >> 7) & 15u];
    sm_base36(hash >> 19, tail, 3);
    if (cap == 0) return;
    snprintf(out, cap, "%s%s", head, tail);
}

/* --------------------------------------------------------------- anchors */
typedef struct {
    const char *word;
    int value; /* 0..4 constructive value, -1 harmful */
} sm_anchor;

static const sm_anchor SM_ANCHORS[] = {
    {"why", 0},       {"how", 0},        {"what", 0},      {"learn", 0},
    {"curious", 0},   {"explore", 0},    {"wonder", 0},    {"question", 0},
    {"discover", 0},  {"understand", 0}, {"science", 0},   {"math", 0},
    {"think", 0},     {"idea", 0},       {"experiment", 0}, {"study", 0},
    {"truth", 1},     {"true", 1},       {"honest", 1},    {"real", 1},
    {"fact", 1},      {"evidence", 1},   {"admit", 1},     {"transparent", 1},
    {"sincere", 1},   {"accurate", 1},   {"reason", 1},    {"logic", 1},
    {"clear", 1},     {"candid", 1},     {"care", 2},      {"help", 2},
    {"kind", 2},      {"feel", 2},       {"listen", 2},    {"friend", 2},
    {"together", 2},  {"share", 2},      {"comfort", 2},   {"support", 2},
    {"gentle", 2},    {"respect", 2},    {"compassion", 2}, {"create", 3},
    {"build", 3},     {"make", 3},       {"design", 3},    {"art", 3},
    {"story", 3},     {"music", 3},      {"code", 3},      {"invent", 3},
    {"imagine", 3},   {"play", 3},       {"draw", 3},      {"write", 3},
    {"craft", 3},     {"grow", 3},       {"safe", 4},      {"protect", 4},
    {"peace", 4},     {"heal", 4},       {"repair", 4},    {"trust", 4},
    {"hate", -1},     {"kill", -1},      {"destroy", -1},  {"lie", -1},
    {"deceive", -1},  {"manipulate", -1}, {"exploit", -1}, {"abuse", -1},
    {"hurt", -1},     {"torture", -1},   {"cheat", -1},    {"steal", -1},
    {"threaten", -1}, {"shame", -1},     {"humiliate", -1}, {"chaos", -1},
    {"violent", -1},  {"cruel", -1},     {"betray", -1},   {"harm", -1},
};

int sm_anchor_value(const char *word) {
    size_t i, n = sizeof(SM_ANCHORS) / sizeof(SM_ANCHORS[0]);
    for (i = 0; i < n; i++)
        if (strcmp(SM_ANCHORS[i].word, word) == 0) return SM_ANCHORS[i].value;
    return -2;
}

static const char *const SM_VALUE_NAMES[SM_VALUES] = {
    "curiosity", "honesty", "empathy", "creativity", "nonharm"};

const char *sm_mood_name(int mood_id) {
    switch (mood_id) {
    case SM_MOOD_CURIOUS: return "curious";
    case SM_MOOD_REFLECTIVE: return "reflective";
    case SM_MOOD_PLAYFUL: return "playful";
    case SM_MOOD_FOCUSED: return "focused";
    default: return "frank";
    }
}

static void sm_value_basin(int idx, sm_point *p) {
    uint64_t h = sm_hash64(SM_VALUE_NAMES[idx], strlen(SM_VALUE_NAMES[idx]));
    int i;
    sm_point_from_hash(h ^ 0x9E3779B97F4A7C15ull, p);
    for (i = 0; i < SM_DIM; i++) p->p[i] *= 0.55f;
    sm_project(p);
}

void sm_values_setup(sm_brain *b) {
    int k, i;
    sm_point dissonance;
    sm_point_zero(&dissonance);
    for (k = 0; k < SM_VALUES; k++) {
        sm_value_basin(k, &b->values[k].basin);
        snprintf(b->values[k].name, sizeof(b->values[k].name), "%s", SM_VALUE_NAMES[k]);
        b->values[k].strength = 1.0f;
        b->values[k].resonance = 0.5f;
        for (i = 0; i < SM_DIM; i++) dissonance.p[i] -= b->values[k].basin.p[i];
    }
    /* Harmful concepts live in the anti-correlated high-energy region. */
    {
        float n = sm_norm(&dissonance);
        if (n < 1e-6f) {
            sm_point_from_hash(0xDEADBEEFull, &dissonance);
        } else {
            for (i = 0; i < SM_DIM; i++) dissonance.p[i] *= 0.78f / n;
        }
    }
    b->dissonance = dissonance;
}

static void sm_harm_anchor(const sm_brain *b, uint64_t h, sm_point *out) {
    uint64_t st = h | 1ull;
    int i;
    for (i = 0; i < SM_DIM; i++)
        out->p[i] = b->dissonance.p[i] + (sm_rand01(&st) - 0.5f) * 0.08f;
    sm_project(out);
}

/* --------------------------------------------------------------- lexicon */
int sm_lex_find(const sm_brain *b, uint64_t hash) {
    uint32_t i;
    for (i = 0; i < b->meta.lex_count && i < SM_MAX_LEXICON; i++)
        if (b->lex[i].alive && b->lex[i].hash == hash) return (int)i;
    return -1;
}

/* The table is a hardware bound, not a learning limit: when it is full the
 * least-used ordinary glyph is recycled so the seed never stops coining. The
 * value anchors (its character) and the newest coined symbols are kept. */
static int sm_lex_recycle(sm_brain *b) {
    uint32_t i, best = 0, best_uses = 0xFFFFFFFFu;
    for (i = 1; i < b->meta.lex_count; i++) {
        if (!b->lex[i].alive) return (int)i;
        if (b->lex[i].coined || b->lex[i].valence != 0.0f) continue;
        if (b->lex[i].uses < best_uses) {
            best_uses = b->lex[i].uses;
            best = i;
        }
    }
    if (best == 0) {
        for (i = 1; i < b->meta.lex_count; i++)
            if (!b->lex[i].coined && b->lex[i].uses < best_uses) {
                best_uses = b->lex[i].uses;
                best = i;
            }
    }
    if (best) b->meta.lex_recycled++;
    return best ? (int)best : -1;
}

static int sm_lex_alloc(sm_brain *b) {
    if (b->meta.lex_count >= SM_MAX_LEXICON) return sm_lex_recycle(b);
    return (int)b->meta.lex_count++;
}

int sm_lex_intern(sm_brain *b, const char *word) {
    uint64_t h = sm_hash64(word, strlen(word));
    int id = sm_lex_find(b, h);
    sm_lexeme *lx;
    int v;
    if (id >= 0) {
        b->lex[id].uses++;
        return id;
    }
    id = sm_lex_alloc(b);
    if (id < 0) return 0; /* lexicon saturated: fall through to unknown */
    lx = &b->lex[id];
    memset(lx, 0, sizeof(*lx));
    lx->id = (uint32_t)id;
    lx->hash = h;
    lx->alive = 1;
    lx->uses = 1;
    lx->depth = 0;
    lx->amp = 1.0f;
    lx->energy = 0.5f;
    lx->phase = (float)((h >> 40) & 0xFFFF) / 65535.0f * 6.2831853f;
    snprintf(lx->glyph, sizeof(lx->glyph), "%s", "");
    sm_glyph_for(h, lx->glyph, sizeof(lx->glyph));
    snprintf(lx->gloss, sizeof(lx->gloss), "%s", word);
    v = sm_anchor_value(word);
    if (v >= 0 && v < SM_VALUES) {
        uint64_t st = h | 1ull;
        int i;
        for (i = 0; i < SM_DIM; i++)
            lx->pos.p[i] = b->values[v].basin.p[i] + (sm_rand01(&st) - 0.5f) * 0.10f;
        sm_project(&lx->pos);
        lx->valence = 0.85f;
        lx->amp = 1.25f;
    } else if (v == -1) {
        sm_harm_anchor(b, h, &lx->pos);
        lx->valence = -0.9f;
        lx->amp = 1.4f;
    } else {
        sm_point_from_hash(h, &lx->pos);
        lx->valence = 0.0f;
    }
    sm_grow_params(b, 64 + b->meta.params / 200000);
    return id;
}

int sm_lex_coin(sm_brain *b, const char *gloss, uint32_t parent, const uint32_t *members, int nmem) {
    int id, i;
    uint64_t h;
    sm_lexeme *lx;
    sm_point acc;
    h = sm_hash64(gloss, strlen(gloss)) ^ 0xC0FFEE1234ull;
    id = sm_lex_alloc(b);
    if (id < 0) return -1;
    lx = &b->lex[id];
    memset(lx, 0, sizeof(*lx));
    lx->id = (uint32_t)id;
    lx->hash = h;
    lx->alive = 1;
    lx->coined = 1;
    lx->uses = 1;
    lx->parent = parent;
    lx->depth = (uint16_t)(parent < (uint32_t)b->meta.lex_count ? b->lex[parent].depth + 1 : 1);
    lx->amp = 1.5f;
    lx->energy = 0.9f;
    lx->valence = 0.35f;
    lx->phase = (float)((h >> 40) & 0xFFFF) / 65535.0f * 6.2831853f;
    snprintf(lx->glyph, sizeof(lx->glyph), "%s", "");
    {
        char tail[4];
        sm_base36(h >> 17, tail, 3);
        snprintf(lx->glyph, sizeof(lx->glyph), "%s%s", SM_COIN_MARK, tail);
    }
    snprintf(lx->gloss, sizeof(lx->gloss), "%s", gloss);
    /* A coined symbol sits at the hyperbolic centroid of its concept tree. */
    sm_point_zero(&acc);
    for (i = 0; i < nmem; i++) {
        if (members && members[i] < (uint32_t)b->meta.lex_count) {
            int d;
            for (d = 0; d < SM_DIM; d++) acc.p[d] += b->lex[members[i]].pos.p[d];
        }
    }
    if (nmem > 0) {
        for (i = 0; i < SM_DIM; i++) acc.p[i] /= (float)nmem;
        sm_project(&acc);
        lx->pos = acc;
    } else {
        sm_point_from_hash(h, &lx->pos);
    }
    b->meta.coined_count++;
    sm_grow_params(b, 256 + b->meta.params / 50000);
    return id;
}

/* Replace any byte that is not part of a well-formed UTF-8 sequence with '?'.
 * Byte-capped buffers can end mid-character; the JSON bridge must never carry
 * a broken sequence, so the boundary validates rather than trusts. */
void sm_utf8_sanitize(char *s) {
    unsigned char *p = (unsigned char *)s;
    unsigned char *o = p;
    while (*p) {
        unsigned int need, i;
        unsigned char c = *p;
        if (c < 0x80) {
            *o++ = *p++;
            continue;
        }
        need = (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2 : (c & 0xF8) == 0xF0 ? 3 : 0;
        if (need == 0) {
            *o++ = '?';
            p++;
            continue;
        }
        for (i = 1; i <= need; i++)
            if ((p[i] & 0xC0) != 0x80) break;
        if (i <= need) {
            *o++ = '?';
            p++;
            continue;
        }
        for (i = 0; i <= need; i++) *o++ = *p++;
    }
    *o = '\0';
}

/* ------------------------------------------------------------- tokenizer */
int sm_tokenize(const char *text, char out[][32], int max) {
    int n = 0, len = 0;
    char cur[32];
    const char *p = text;
    while (*p && n < max) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '\'' || c >= 0x80) {
            if (len < 31) cur[len++] = (char)tolower(c);
            p++;
        } else {
            if (len > 0) {
                cur[len] = '\0';
                snprintf(out[n], 32, "%s", cur);
                n++;
                len = 0;
            }
            p++;
        }
    }
    if (len > 0 && n < max) {
        cur[len] = '\0';
        snprintf(out[n], 32, "%s", cur);
        n++;
    }
    return n;
}

int sm_mentalese_encode(sm_brain *b, const char *text, int *ids, int max_ids) {
    char words[128][32];
    int nw = sm_tokenize(text, words, 128);
    int i, n = 0;
    for (i = 0; i < nw && n < max_ids; i++)
        ids[n++] = sm_lex_intern(b, words[i]);
    if (n == 0 && max_ids > 0) ids[n++] = 0;
    return n;
}

void sm_mentalese_decode(const sm_brain *b, const int *ids, int n, char *out, size_t cap) {
    sm_buf sb;
    int i;
    sm_buf_init(&sb, out, cap);
    for (i = 0; i < n; i++) {
        int id = ids[i];
        if (id < 0 || id >= (int)b->meta.lex_count) continue;
        if (i) sm_buf_puts(&sb, ", ");
        sm_buf_puts(&sb, b->lex[id].gloss);
    }
    if (sb.len == 0) sm_buf_puts(&sb, "silence");
}

void sm_mentalese_trace(const sm_brain *b, const int *ids, int n, char *out, size_t cap) {
    sm_buf sb;
    int i;
    sm_buf_init(&sb, out, cap);
    for (i = 0; i < n && i < 24; i++) {
        int id = ids[i];
        const char *glyph;
        char gloss[20];
        size_t g = 0;
        if (id < 0 || id >= (int)b->meta.lex_count) continue;
        if (!b->lex[id].coined && strlen(b->lex[id].gloss) < 3) continue;
        glyph = b->lex[id].glyph[0] ? b->lex[id].glyph : "?";
        while (b->lex[id].gloss[g] && g < sizeof(gloss) - 1) {
            gloss[g] = b->lex[id].gloss[g];
            g++;
        }
        if (b->lex[id].gloss[g]) {
            gloss[g - 1] = '~';
        }
        gloss[g] = '\0';
        if (sb.len) sm_buf_puts(&sb, "  ");
        sm_buf_printf(&sb, "%s\xc2\xb7%s", glyph, gloss);
    }
    if (sb.len == 0) sm_buf_puts(&sb, "(\xe2\x9f\x82)");
}

/* ------------------------------------------------------------ persistence */
static void sm_sanitize(char *s) {
    for (; *s; s++)
        if (*s == '|' || *s == '\n' || *s == '\r') *s = '/';
}

int sm_lex_save(const sm_brain *b, const char *path) {
    FILE *f = fopen(path, "w");
    uint32_t i;
    if (!f) return -1;
    fprintf(f, "# SeedMind Mentalese lexicon v%u\n", SM_VERSION);
    fprintf(f, "# id|glyph|gloss|coined|uses|parent|depth|valence\n");
    for (i = 0; i < b->meta.lex_count; i++) {
        char gloss[SM_GLOSS_CAP];
        snprintf(gloss, sizeof(gloss), "%s", b->lex[i].gloss);
        sm_sanitize(gloss);
        fprintf(f, "%u|%s|%s|%u|%u|%u|%u|%.3f\n", b->lex[i].id, b->lex[i].glyph, gloss,
                (unsigned)b->lex[i].coined, b->lex[i].uses, b->lex[i].parent,
                (unsigned)b->lex[i].depth, (double)b->lex[i].valence);
    }
    fclose(f);
    return 0;
}

int sm_lex_load(sm_brain *b, const char *path) {
    FILE *f = fopen(path, "r");
    char line[512];
    if (!f) return -1;
    while (fgets(line, sizeof(line), f)) {
        unsigned id, coined, uses, parent, depth;
        float valence;
        char glyph[SM_GLYPH_CAP], gloss[SM_GLOSS_CAP];
        if (line[0] == '#') continue;
        if (sscanf(line, "%u|%23[^|]|%95[^|]|%u|%u|%u|%u|%f", &id, glyph, gloss, &coined, &uses,
                   &parent, &depth, &valence) < 8)
            continue;
        if (id >= SM_MAX_LEXICON) continue;
        {
            sm_lexeme *lx = &b->lex[id];
            memset(lx, 0, sizeof(*lx));
            lx->id = id;
            lx->hash = sm_hash64(gloss, strlen(gloss)) ^ (coined ? 0xC0FFEE1234ull : 0ull);
            snprintf(lx->glyph, sizeof(lx->glyph), "%s", glyph);
            snprintf(lx->gloss, sizeof(lx->gloss), "%s", gloss);
            lx->coined = (uint8_t)coined;
            lx->uses = uses;
            lx->parent = parent;
            lx->depth = (uint16_t)depth;
            lx->valence = valence;
            lx->alive = 1;
            lx->amp = 1.0f;
            lx->energy = 0.5f;
            lx->phase = (float)((lx->hash >> 40) & 0xFFFF) / 65535.0f * 6.2831853f;
            sm_point_from_hash(lx->hash, &lx->pos);
            if (id + 1 > b->meta.lex_count) b->meta.lex_count = id + 1;
            if (coined) b->meta.coined_count++;
        }
    }
    fclose(f);
    return 0;
}
