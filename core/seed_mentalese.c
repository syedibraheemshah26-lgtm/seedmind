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

/* ------------------------------------------------- resonant faculty anchors */
/* Each faculty owns a disjoint 4-D block of the ball, so no two wedges share a
 * direction and none of them sits near the centre. The radii differ as well:
 * the ball is read outward-in, and a faculty that has grown deep moves further
 * out along its own axis rather than into another's. */
const float sm_anchor_omega_base[ANCHOR_COUNT] = {0.15f, 0.35f, 0.75f, 0.55f,
                                                  1.10f, 1.65f, 2.20f};
const float sm_anchor_orbit[ANCHOR_COUNT] = {0.30f, 0.38f, 0.46f,
                                             0.42f, 0.54f, 0.62f, 0.70f};
const float sm_anchor_radius0[ANCHOR_COUNT] = {0.20f, 0.22f, 0.24f,
                                               0.22f, 0.26f, 0.28f, 0.30f};

const char *sm_anchor_name(int which) {
    static const char *const names[ANCHOR_COUNT] = {
        "grounding", "sensory", "agency", "bond", "expression", "insight", "integration"};
    if (which < 0 || which >= ANCHOR_COUNT) return "none";
    return names[which];
}

int sm_anchor_index(const char *name) {
    int i;
    if (!name) return -1;
    for (i = 0; i < ANCHOR_COUNT; i++)
        if (!strcmp(name, sm_anchor_name(i))) return i;
    return -1;
}

void sm_anchor_identity_refresh(sm_brain *b) {
    sm_point c;
    float n;
    int k, d;
    sm_point_zero(&c);
    for (k = 0; k < SM_VALUES; k++)
        for (d = 0; d < SM_DIM; d++) c.p[d] += b->values[k].basin.p[d] / (float)SM_VALUES;
    n = sm_norm(&c);
    /* The root is a centroid, not a wedge: it is held close to the origin so
     * that no faculty can drag the seed's sense of itself off centre. */
    if (n > 1e-6f)
        for (d = 0; d < SM_DIM; d++) c.p[d] *= 0.10f / n;
    else
        sm_point_zero(&c);
    if (sm_norm(&b->field.identity) > 1e-6f) {
        /* The root moves, but only by two percent a step: a seed is changed by
         * what it lives through without becoming a different seed. */
        for (d = 0; d < SM_DIM; d++)
            b->field.identity.p[d] = 0.98f * b->field.identity.p[d] + 0.02f * c.p[d];
    } else {
        b->field.identity = c;
    }
    b->field.identity_drift = sm_norm(&b->field.identity);
}

void sm_anchor_field_init(sm_brain *b) {
    int i, k;
    memset(&b->field, 0, sizeof(b->field));
    b->field.last_capture = -1;
    b->field.pending_salience = 0.5f;
    for (i = 0; i < ANCHOR_COUNT; i++) {
        sm_faculty_anchor *a = &b->field.anchors[i];
        sm_point_zero(&a->pos);
        for (k = 0; k < 4; k++) {
            float ang = 6.2831853f * (float)k / 4.0f + 0.7f * (float)i;
            a->pos.p[i * 4 + k] = cosf(ang) * sm_anchor_orbit[i] * 0.70710678f;
        }
        /* The 4-D circle above already carries the orbit's radius; the small
         * sine component gives each wedge its own tilt so the seven are not
         * mirror images of one another. */
        for (k = 0; k < 4; k++) {
            float ang = 6.2831853f * (float)k / 4.0f + 0.7f * (float)i;
            a->pos.p[i * 4 + k] += sinf(ang) * 0.06f;
        }
        sm_project(&a->pos);
        a->omega_base = sm_anchor_omega_base[i];
        a->phase = 0.9f * (float)i;
        a->depth = 0.05f;
        a->pull = 0.30f + 0.05f * (float)i;
        a->radius = sm_anchor_radius0[i];
        a->clarity = 1.0f;
        a->strain = 0.0f;
    }
    sm_anchor_identity_refresh(b);
    /* The trunk is rooted from birth: the three primary tips are etched into
     * the heart map before the seed has lived a single day. */
    sm_trunk_init(b);
}

static void sm_harm_anchor(const sm_brain *b, uint64_t h, sm_point *out) {
    uint64_t st = h | 1ull;
    int i;
    for (i = 0; i < SM_DIM; i++)
        out->p[i] = b->dissonance.p[i] + (sm_rand01(&st) - 0.5f) * 0.08f;
    sm_project(out);
}

/* --------------------------------------------------------------- lexicon */
/* Open addressing over the lexeme hashes. The index is derived state: it is
 * rebuilt whenever the lexicon changes shape (a word interned or recycled),
 * and a lookup against a stale index falls back to the exact scan rather than
 * ever answering from a moved entry. */
static uint32_t sm_lex_slot(uint64_t hash) {
    return (uint32_t)(hash ^ (hash >> 32)) & (SM_LEX_INDEX - 1u);
}

void sm_lex_index_sync(sm_brain *b) {
    uint32_t i;
    if (b->lex_index_n == b->meta.lex_count && b->lex_index_rec == b->meta.lex_recycled)
        return;
    memset(b->lex_index, 0, sizeof(b->lex_index));
    for (i = 1; i < b->meta.lex_count && i < SM_MAX_LEXICON; i++) {
        uint32_t j, probes = 0;
        if (!b->lex[i].alive) continue;
        j = sm_lex_slot(b->lex[i].hash);
        while (probes++ < SM_LEX_INDEX && b->lex_index[j]) j = (j + 1u) & (SM_LEX_INDEX - 1u);
        if (!b->lex_index[j]) b->lex_index[j] = i + 1u;
    }
    b->lex_index_n = b->meta.lex_count;
    b->lex_index_rec = b->meta.lex_recycled;
}

int sm_lex_find(const sm_brain *b, uint64_t hash) {
    uint32_t i;
    if (b->lex_index_n == b->meta.lex_count && b->lex_index_rec == b->meta.lex_recycled) {
        uint32_t j = sm_lex_slot(hash), probes = 0;
        while (probes++ < SM_LEX_INDEX) {
            uint32_t slot = b->lex_index[j];
            if (!slot) return -1;
            if (b->lex[slot - 1u].alive && b->lex[slot - 1u].hash == hash) return (int)(slot - 1u);
            j = (j + 1u) & (SM_LEX_INDEX - 1u);
        }
        return -1;
    }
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

/* Numbers are a concept class of their own: digits only, at most one point. */
int sm_is_number(const char *word) {
    int digits = 0, dots = 0;
    const char *p = word;
    if (!p || !*p) return 0;
    for (; *p; p++) {
        if (isdigit((unsigned char)*p)) digits++;
        else if (*p == '.' && !dots++) continue;
        else return 0;
    }
    return digits > 0 && dots <= 1;
}

/* One radial axis for every number: zero at the centre, magnitude outward,
 * so 3 < 42 < 100 in hyperbolic distance and the seed can compare sizes. */
static void sm_number_anchor(double v, sm_point *out) {
    sm_point axis;
    double mag = log10(1.0 + (v < 0.0 ? -v : v));
    double r = 0.10 + 0.145 * mag;
    int i;
    if (r > 0.94) r = 0.94;
    if (r < 0.04) r = 0.04;
    sm_point_from_hash(0x6e756d626572ull, &axis);   /* "number" */
    for (i = 0; i < SM_DIM; i++) out->p[i] = axis.p[i] * (float)r;
    if (v < 0.0) out->p[0] = -out->p[0];
    sm_project(out);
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
    if (sm_is_number(word)) {
        sm_number_anchor(strtod(word, NULL), &lx->pos);
        lx->valence = 0.05f;
        lx->amp = 0.9f;
        b->syntax.numbers++;
    } else if (v >= 0 && v < SM_VALUES) {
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
/* A decimal point belongs to the number it sits inside: 3.14 is one concept. */
static int sm_decimal_dot(const char *p, int len, const char *cur) {
    return p[0] == '.' && p[1] && isdigit((unsigned char)p[1]) && len > 0 &&
           isdigit((unsigned char)cur[len - 1]);
}

int sm_tokenize(const char *text, char out[][32], int max) {
    int n = 0, len = 0;
    char cur[32];
    const char *p = text;
    while (*p && n < max) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '\'' || c >= 0x80 || sm_decimal_dot(p, len, cur)) {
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

/* --------------------------------------------------------------- grammar */
/* Tokenize exactly like sm_tokenize, but also mark which tokens open and close
 * a clause. Same character loop, so index i here is index i in the id array. */
int sm_tokenize_marks(const char *text, char out[][32], int max, uint8_t *start, uint8_t *end) {
    int n = 0, len = 0, next_start = 1;
    char cur[32];
    const char *p = text;
    while (*p && n < max) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '\'' || c >= 0x80 || sm_decimal_dot(p, len, cur)) {
            if (len < 31) cur[len++] = (char)tolower(c);
            p++;
            continue;
        }
        if (len > 0) {
            cur[len] = '\0';
            snprintf(out[n], 32, "%s", cur);
            if (start) start[n] = (uint8_t)next_start;
            if (end) end[n] = 0;
            next_start = 0;
            n++;
            len = 0;
        }
        if (c == '.' || c == '!' || c == '?' || c == ';' || c == ',' || c == ':') {
            if (n > 0 && end) end[n - 1] = 1;
            next_start = 1;
        }
        p++;
    }
    if (len > 0 && n < max) {
        cur[len] = '\0';
        snprintf(out[n], 32, "%s", cur);
        if (start) start[n] = (uint8_t)next_start;
        if (end) end[n] = 1;
        n++;
    }
    if (n > 0 && end) end[n - 1] = 1;
    return n;
}

/* A word the seed has met far more often than the average word is glue: it
 * carries no topic of its own and can appear anywhere in a clause. This is the
 * only definition of a function word in the engine, and it is a frequency. */
static uint32_t sm_hub_cut(const sm_brain *b) {
    uint32_t cut = b->syntax.hub_uses;
    if (!cut) cut = 24u;
    return cut;
}

static int sm_is_hub(const sm_brain *b, int id) {
    if (id <= 0 || id >= (int)b->meta.lex_count || !b->lex[id].alive) return 0;
    return b->lex[id].uses >= sm_hub_cut(b);
}

static void sm_bump(uint16_t *c) {
    if (*c < 60000u) (*c)++;
}

/* Score one passage's word order. Nothing here knows what a noun is: a word
 * that keeps opening clauses is treated as the thing thought about, a word
 * that keeps sitting between a name and what follows it as an action, and a
 * word that keeps closing clauses as the thing arrived at. */
void sm_syntax_observe(sm_brain *b, const char *text, const int *ids, int n) {
    char words[128][32];
    uint8_t st[128], en[128];
    int nw, i, clauses = 0;

    if (!b || !text || !ids || n <= 0) return;
    nw = sm_tokenize_marks(text, words, 128, st, en);
    if (nw > n) nw = n;
    if (nw <= 0) return;

    for (i = 0; i < nw; i++) {
        int id = ids[i];
        sm_role *r;
        int ph, nh;
        if (id <= 0 || id >= (int)b->meta.lex_count || !b->lex[id].alive) continue;
        if (b->lex[id].coined) continue;
        if (strlen(b->lex[id].gloss) < 2) continue;
        r = &b->syntax.lex[id];
        ph = i > 0 && sm_is_hub(b, ids[i - 1]);
        nh = i + 1 < nw && sm_is_hub(b, ids[i + 1]);
        if (st[i]) { sm_bump(&r->first); clauses++; }
        if (en[i]) sm_bump(&r->last);
        if (!st[i] && !en[i]) sm_bump(&r->mid);
        if (ph) sm_bump(&r->prev_hub);
        if (nh) sm_bump(&r->next_hub);
        sm_bump(&r->total);
        b->syntax.tokens++;
    }
    b->syntax.clauses += (uint32_t)clauses;
    if (!b->syntax.next_induce) b->syntax.next_induce = b->syntax.clauses + 256u;
    if (b->syntax.clauses >= b->syntax.next_induce) sm_syntax_induce(b);
}

/* Turn the position counts into roles. Called every few hundred clauses, so
 * the grammar keeps improving as the seed reads, and cheap enough to run at
 * any age. */
void sm_syntax_induce(sm_brain *b) {
    uint32_t i, hub;
    if (!b) return;
    /* Function words are the top of the frequency curve, an order of
     * magnitude above the average word, not merely a few times above it. */
    hub = b->meta.lex_count ? (10u * b->syntax.tokens) / b->meta.lex_count : 0u;
    if (hub < 16u) hub = 16u;
    b->syntax.hub_uses = hub;
    for (i = 1; i < b->meta.lex_count && i < SM_MAX_LEXICON; i++) {
        sm_role *r = &b->syntax.lex[i];
        float t = (float)r->total, first, last, ph, nh;
        int role = SM_ROLE_CONTENT, conf = 0;
        if (!b->lex[i].alive || t < 3.0f) {
            r->role = SM_ROLE_CONTENT;
            r->conf = 0;
            continue;
        }
        first = (float)r->first / t;
        last = (float)r->last / t;
        ph = (float)r->prev_hub / t;
        nh = (float)r->next_hub / t;
        if (b->lex[i].uses >= hub && t >= 5.0f) {
            role = SM_ROLE_HUB;
            conf = 70 + (int)(20.0f * (1.0f - first));
        } else if (first >= 0.34f) {
            role = SM_ROLE_ENTITY;
            conf = (int)(first * 130.0f);
        } else if (last >= 0.30f) {
            role = SM_ROLE_OBJECT;
            conf = (int)(last * 130.0f);
        } else if (nh >= 0.26f && ph <= 0.34f) {
            role = SM_ROLE_VERB;
            conf = (int)(nh * 130.0f);
        } else if (ph >= 0.44f) {
            role = SM_ROLE_MODIFIER;
            conf = (int)(ph * 110.0f);
        } else if (ph >= 0.26f) {
            role = SM_ROLE_ENTITY;
            conf = (int)(ph * 110.0f);
        } else {
            role = SM_ROLE_CONTENT;
            conf = 15;
        }
        r->role = (uint8_t)role;
        r->conf = (uint8_t)(conf > 100 ? 100 : conf);
    }
    b->syntax.induced++;
    b->syntax.next_induce = b->syntax.clauses + 256u;
}

int sm_lex_role(const sm_brain *b, uint32_t id) {
    if (!b || id == 0 || id >= b->meta.lex_count || id >= SM_MAX_LEXICON) return SM_ROLE_CONTENT;
    if (b->syntax.lex[id].conf < 35) return SM_ROLE_CONTENT;
    return (int)b->syntax.lex[id].role;
}

/* The thought's anchor: the hyperbolic centroid of what is being talked about.
 * Rare words weigh more, because a common word is mostly glue. */
void sm_topic_anchor(const sm_brain *b, const uint32_t *ids, int n, sm_point *out) {
    int i, k;
    float wsum = 0.0f;
    sm_point_zero(out);
    for (i = 0; i < n; i++) {
        uint32_t id = ids[i];
        float w;
        if (id == 0 || id >= b->meta.lex_count || !b->lex[id].alive) continue;
        if (b->lex[id].coined) continue;
        if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;   /* glue carries no topic */
        w = 1.0f / (1.0f + (float)b->lex[id].uses / 160.0f);
        if (w < 0.06f) w = 0.06f;
        for (k = 0; k < SM_DIM; k++) out->p[k] += w * b->lex[id].pos.p[k];
        wsum += w;
    }
    if (wsum <= 0.0f) {
        for (i = 0; i < (int)b->n_focus && i < 8; i++) {
            uint32_t id = b->focus[i];
            if (id == 0 || id >= b->meta.lex_count || !b->lex[id].alive) continue;
            for (k = 0; k < SM_DIM; k++) out->p[k] += b->lex[id].pos.p[k];
            wsum += 1.0f;
        }
    }
    if (wsum > 0.0f) {
        for (k = 0; k < SM_DIM; k++) out->p[k] /= wsum;
        sm_project(out);
    }
}

/* How wide the current thought is: the spread of its own words around the
 * anchor. A clause may wander to twice that spread and no further. */
float sm_topic_gate(const sm_brain *b, const uint32_t *ids, int n, const sm_point *topic) {
    float sum = 0.0f, gate;
    int i, c = 0;
    for (i = 0; i < n; i++) {
        uint32_t id = ids[i];
        if (id == 0 || id >= b->meta.lex_count || !b->lex[id].alive) continue;
        if (b->lex[id].coined) continue;
        if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;
        sum += sm_dist(&b->lex[id].pos, topic);
        c++;
    }
    if (!c) return 2.4f;
    gate = 1.1f + 2.1f * (sum / (float)c);
    if (gate < 1.4f) gate = 1.4f;
    if (gate > 4.0f) gate = 4.0f;
    return gate;
}

int sm_mentalese_encode(sm_brain *b, const char *text, int *ids, int max_ids) {
    char words[128][32];
    int nw = sm_tokenize(text, words, 128);
    int i, n = 0;
    sm_lex_index_sync(b);
    for (i = 0; i < nw && n < max_ids; i++) {
        ids[n] = sm_lex_intern(b, words[i]);
        /* The word has just been compiled; anything that fired within the
         * binding window becomes part of what this word means. */
        if (ids[n] > 0) sm_bind_note_word(b, (uint32_t)ids[n]);
        n++;
    }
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
