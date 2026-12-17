/* Folded weights: a weight that carries its own meaning. See seed_fold.h. */
#include "seed_fold.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define FOLD_MAGIC 0x464c4431u /* "FLD1" */
#define FOLD_VERSION 1u
#define FOLD_MIN_UNITS 4096u
#define FOLD_MAX_UNITS 65536u
#define FOLD_STIFF_MAX 0.99f

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t cap;
    uint32_t count;
    uint32_t circuits;
    uint32_t pad;
    uint64_t seed;
    uint64_t tick;
    uint64_t touches;
    uint64_t pruned;
    uint64_t hardened;
} fold_header;

struct sm_fold {
    fold_header *h;
    sm_fold_unit *u;
    uint32_t cap;
    uint64_t seed;
};

static const char *const REL_NAMES[SM_REL_KIND] = {
    "none", "is-a", "causes", "requires", "transforms", "contradicts"};
static const char *const ROLE_NAMES[SM_FROLE_COUNT] = {
    "unknown", "entity",   "callable", "container", "action", "property",
    "cause",   "condition", "self",     "other",     "quantity", "kind"};

const char *sm_rel_name(uint32_t rel) {
    return rel < SM_REL_KIND ? REL_NAMES[rel] : "none";
}

const char *sm_role_name(uint32_t role) {
    return role < SM_FROLE_COUNT ? ROLE_NAMES[role] : "unknown";
}

uint32_t sm_rel_from_cue(const char *word) {
    static const struct {
        const char *w;
        uint32_t rel;
    } cues[] = {
        {"is", SM_REL_IS_A},         {"are", SM_REL_IS_A},
        {"kind", SM_REL_IS_A},       {"type", SM_REL_IS_A},
        {"instance", SM_REL_IS_A},   {"because", SM_REL_CAUSES},
        {"causes", SM_REL_CAUSES},   {"cause", SM_REL_CAUSES},
        {"makes", SM_REL_CAUSES},    {"leads", SM_REL_CAUSES},
        {"produces", SM_REL_CAUSES}, {"requires", SM_REL_REQUIRES},
        {"needs", SM_REL_REQUIRES},  {"depends", SM_REL_REQUIRES},
        {"must", SM_REL_REQUIRES},   {"becomes", SM_REL_TRANSFORMS},
        {"turns", SM_REL_TRANSFORMS},{"converts", SM_REL_TRANSFORMS},
        {"transforms", SM_REL_TRANSFORMS},
        {"contradicts", SM_REL_CONTRADICTS},
        {"but", SM_REL_CONTRADICTS},{"however", SM_REL_CONTRADICTS},
        {"unlike", SM_REL_CONTRADICTS}};
    size_t i;
    if (!word || !*word) return SM_REL_NONE;
    for (i = 0; i < sizeof(cues) / sizeof(cues[0]); i++)
        if (!strcmp(word, cues[i].w)) return cues[i].rel;
    return SM_REL_NONE;
}

/* A word's shape, read before any context is: this is the prior the reading
 * votes move away from. */
uint32_t sm_role_from_cues(const char *word, const char *left, const char *right) {
    size_t n, i;
    if (!word || !*word) return SM_FROLE_UNKNOWN;
    n = strlen(word);
    if (word[n - 1] == ')' || (right && right[0] == '(')) return SM_FROLE_CALLABLE;
    if (!strcmp(word, "def") || !strcmp(word, "fn") || !strcmp(word, "class"))
        return SM_FROLE_CALLABLE;
    if (!strcmp(word, "i") || !strcmp(word, "me") || !strcmp(word, "you") ||
        !strcmp(word, "we"))
        return SM_FROLE_SELF;
    for (i = 0; i < n; i++)
        if (word[i] < '0' || word[i] > '9') break;
    if (i == n && n) return SM_FROLE_QUANTITY;
    if (left) {
        if (!strcmp(left, "a") || !strcmp(left, "an") || !strcmp(left, "the") ||
            !strcmp(left, "every") || !strcmp(left, "each"))
            return SM_FROLE_ENTITY;
        if (!strcmp(left, "because") || !strcmp(left, "if") || !strcmp(left, "when"))
            return SM_FROLE_CONDITION;
        if (!strcmp(left, "def") || !strcmp(left, "call") || !strcmp(left, "invoke"))
            return SM_FROLE_CALLABLE;
        if (!strcmp(left, "in") || !strcmp(left, "inside") || !strcmp(left, "into"))
            return SM_FROLE_CONTAINER;
    }
    return SM_FROLE_UNKNOWN;
}

/* ------------------------------------------------------------- the table */
static uint64_t fold_mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

size_t sm_fold_bytes(uint64_t budget) {
    uint64_t cap = budget / (64ull * 1024ull);
    if (cap < FOLD_MIN_UNITS) cap = FOLD_MIN_UNITS;
    if (cap > FOLD_MAX_UNITS) cap = FOLD_MAX_UNITS;
    return (size_t)((sizeof(fold_header) + 63ull) & ~63ull) +
           (size_t)cap * sizeof(sm_fold_unit);
}

static uint32_t fold_cap_for(size_t len) {
    size_t head = (sizeof(fold_header) + 63u) & ~(size_t)63u;
    if (len <= head) return 0;
    return (uint32_t)((len - head) / sizeof(sm_fold_unit));
}

int sm_fold_format(void *base, size_t len, uint64_t seed) {
    fold_header *h;
    uint32_t cap = fold_cap_for(len);
    if (!base || cap < 64) return -1;
    memset(base, 0, len);
    h = (fold_header *)base;
    h->magic = FOLD_MAGIC;
    h->version = FOLD_VERSION;
    h->cap = cap;
    h->seed = seed;
    return 0;
}

/* The view is a handle, not state: several cortices can be open in one
 * process, so each region gets its own handle and re-attaching returns the
 * same one. */
#define FOLD_VIEWS 8
sm_fold *sm_fold_attach(void *base, size_t len, uint64_t seed) {
    static sm_fold views[FOLD_VIEWS];
    static void *bases[FOLD_VIEWS];
    static int next;
    fold_header *h = (fold_header *)base;
    sm_fold *view = NULL;
    uint32_t cap;
    int i;
    if (!base || len < sizeof(fold_header)) return NULL;
    if (h->magic != FOLD_MAGIC) {
        if (sm_fold_format(base, len, seed) != 0) return NULL;
        h = (fold_header *)base;
    }
    cap = fold_cap_for(len);
    if (!cap) return NULL;
    if (h->cap > cap) h->cap = cap;
    for (i = 0; i < FOLD_VIEWS; i++)
        if (bases[i] == base) view = &views[i];
    if (!view) {
        view = &views[next];
        bases[next] = base;
        next = (next + 1) % FOLD_VIEWS;
    }
    view->h = h;
    view->cap = h->cap;
    view->u = (sm_fold_unit *)((char *)base + ((sizeof(fold_header) + 63u) & ~(size_t)63u));
    view->seed = h->seed ? h->seed : seed;
    return view;
}

static sm_fold_unit *fold_slot(sm_fold *f, uint32_t concept) {
    uint32_t mask = f->cap - 1u;
    uint32_t i = (uint32_t)(fold_mix(concept) & mask), probes;
    for (probes = 0; probes < 64u; probes++) {
        sm_fold_unit *u = &f->u[i];
        if (!u->used) return NULL;
        if (u->used == 1 && u->concept == concept) return u;
        i = (i + 1u) & mask;
    }
    return NULL;
}

/* Get or create. A new unit is born with the role prior and a fresh stamp. */
static sm_fold_unit *fold_upsert(sm_fold *f, uint32_t concept) {
    uint32_t mask = f->cap - 1u;
    uint32_t i = (uint32_t)(fold_mix(concept) & mask), probes;
    sm_fold_unit *dead = NULL;
    if (!concept) return NULL;
    for (probes = 0; probes < 128u; probes++) {
        sm_fold_unit *u = &f->u[i];
        if (!u->used) {
            sm_fold_unit *slot = dead ? dead : u;
            if (!dead && slot == u) f->h->count++;
            memset(slot, 0, sizeof(*slot));
            slot->concept = concept;
            slot->used = 1;
            slot->stamp = f->h->tick;
            return slot;
        }
        if (u->used == 1 && u->concept == concept) return u;
        if (u->used == 2 && !dead) dead = u;
        i = (i + 1u) & mask;
    }
    if (dead) {
        memset(dead, 0, sizeof(*dead));
        dead->concept = concept;
        dead->used = 1;
        dead->stamp = f->h->tick;
        return dead;
    }
    return NULL;
}

/* The 256-bit structural signature, as SimHash over the unit's features: its
 * role, and every (relation, role-of-target) pair it carries. Each bit is the
 * sign of a random projection of the feature set, so two units that hold the
 * same structure land on the same bits and two that hold different structure
 * land about half apart - which is what makes `popcount(a ^ b)` an analogy
 * test rather than a coincidence.
 *
 *   features: role
 *             (rel, role_of_target) for each link
 */
#define FOLD_SIG_FEATS 20
static void fold_sig_rebuild(sm_fold *f, sm_fold_unit *u) {
    uint64_t feat[FOLD_SIG_FEATS];
    int nf = 0, i, b;
    int16_t acc[256];
    feat[nf++] = 0x100u | (u->role & 0xffu);
    for (i = 0; i < (int)u->n_links && nf + 4 <= FOLD_SIG_FEATS; i++) {
        const sm_fold_unit *t = fold_slot(f, u->tgt[i]);
        uint32_t tgt_role = t ? t->role : SM_FROLE_UNKNOWN;
        uint32_t bucket = u->tgt[i] % 97u;
        /* Four views of one link: its relation, the role it points at, the
         * relation/role pair and the object itself. One view is too coarse to
         * tell two structures apart; four make the popcount meaningful. */
        feat[nf++] = 0x200u | (u->rel[i] & 0xffu);
        feat[nf++] = 0x300u | (tgt_role & 0xffu);
        feat[nf++] = 0x400u | ((uint64_t)(u->rel[i] & 0xffu) << 8) | (tgt_role & 0xffu);
        feat[nf++] = 0x500u | ((uint64_t)(u->rel[i] & 0xffu) << 8) | bucket;
    }
    memset(acc, 0, sizeof(acc));
    for (i = 0; i < nf; i++) {
        for (b = 0; b < 256; b++) {
            uint64_t h = fold_mix(feat[i] * 256ull + (uint64_t)b);
            acc[b] += (int16_t)((h & 1ull) ? 1 : -1);
        }
    }
    memset(u->sig, 0, sizeof(u->sig));
    for (b = 0; b < 256; b++)
        if (acc[b] > 0) u->sig[b >> 6] |= 1ull << (b & 63);
}

/* Join a unit into a circuit: insert it right after the head so a walk is
 * head, then the most recent members. */
static void fold_join(sm_fold *f, sm_fold_unit *u, uint32_t circuit) {
    sm_fold_unit *head;
    if (!u || !circuit || u->circuit == circuit) return;
    u->circuit = circuit;
    if (u->concept == circuit) {
        u->next = 0;
        return;
    }
    head = fold_slot(f, circuit);
    if (!head) {
        u->next = 0;
        return;
    }
    u->next = head->next;
    head->next = u->concept;
}

uint32_t sm_fold_touch(sm_fold *f, uint32_t concept, uint32_t role, uint32_t rel,
                       uint32_t target, float w) {
    sm_fold_unit *a, *b = NULL;
    uint32_t slot;
    int i;
    if (!f || !concept) return 0;
    a = fold_upsert(f, concept);
    if (!a) return 0;
    if (target && target != concept) b = fold_upsert(f, target);
    if (role && role < SM_FROLE_COUNT) a->votes[role] = (uint32_t)(a->votes[role] + 1u + (uint32_t)(w * 2.0f));
    /* The role is the class the reading has voted for most: induced, not
     * assigned. A tie keeps the older answer. */
    {
        uint32_t best = a->role, k;
        for (k = 1; k < SM_FROLE_COUNT; k++)
            if (a->votes[k] > a->votes[best]) best = k;
        a->role = best;
    }
    /* The relation is also evidence about what kind of thing each concept is:
     * having a kind makes a concept an instance, being the kind of two others
     * makes it a category, causing makes it a cause, being required makes it a
     * condition. This is role induction from structure, not a part-of-speech
     * table. */
    switch (rel) {
    case SM_REL_IS_A:
        /* Naming a kind is the strongest statement of what a concept is, so
         * it outweighs the effects it happens to be part of. */
        if (target) {
            a->votes[SM_FROLE_ENTITY] += 4u;
            if (b) b->votes[SM_FROLE_KIND] += 4u;
        }
        break;
    case SM_REL_CAUSES:
        a->votes[SM_FROLE_CAUSE] += 1u;
        break;
    case SM_REL_REQUIRES:
        a->votes[SM_FROLE_ACTION] += 1u;
        if (b) b->votes[SM_FROLE_CONDITION] += 1u;
        break;
    case SM_REL_TRANSFORMS:
        a->votes[SM_FROLE_ACTION] += 2u;
        break;
    default:
        break;
    }
    if (b) {
        uint32_t bk = 0;
        for (i = 0; i < (int)SM_FROLE_COUNT; i++)
            if (b->votes[i] > b->votes[bk]) bk = (uint32_t)i;
        b->role = bk;
    }
    a->evidence++;
    a->stamp = f->h->tick;
    a->weight = a->weight * 0.9f + w * 0.1f;
    if (w > 0.0f) a->gain = a->gain * 0.95f + w * 0.05f;
    if (rel && target) {
        int found = -1;
        for (i = 0; i < (int)a->n_links; i++)
            if (a->rel[i] == rel && a->tgt[i] == target) found = i;
        if (found < 0 && a->n_links < SM_FOLD_LINKS) {
            found = (int)a->n_links++;
            a->rel[found] = rel;
            a->tgt[found] = target;
        }
        if (found >= 0) a->lw[found] = a->lw[found] * 0.9f + w * 0.1f + 0.01f;
        if (b) {
            uint32_t ca = a->circuit ? a->circuit : a->concept;
            uint32_t cb = b->circuit ? b->circuit : b->concept;
            uint32_t c = ca < cb ? ca : cb;
            fold_join(f, a, c);
            fold_join(f, b, c);
            b->stamp = f->h->tick;
        }
    }
    fold_sig_rebuild(f, a);
    f->h->touches++;
    f->h->tick++;
    slot = (uint32_t)(a - f->u);
    return slot + 1u;
}

void sm_fold_vote(sm_fold *f, uint32_t concept, uint32_t role, float w) {
    sm_fold_unit *u;
    uint32_t best, k;
    if (!f || !concept || role >= SM_FROLE_COUNT) return;
    u = fold_upsert(f, concept);
    if (!u) return;
    u->votes[role] = (uint32_t)(u->votes[role] + 1u + (uint32_t)(w * 2.0f));
    u->stamp = f->h->tick;
    best = u->role;
    for (k = 1; k < SM_FROLE_COUNT; k++)
        if (u->votes[k] > u->votes[best]) best = k;
    u->role = best;
    fold_sig_rebuild(f, u);
}

const sm_fold_unit *sm_fold_get(const sm_fold *f, uint32_t concept) {
    if (!f) return NULL;
    return fold_slot((sm_fold *)f, concept);
}

int sm_fold_circuit(const sm_fold *f, uint32_t concept, uint32_t *out, int max) {
    const sm_fold_unit *u;
    uint32_t head, cur;
    int n = 0, guard = 0;
    if (!f || !concept || !out || max <= 0) return 0;
    u = sm_fold_get(f, concept);
    if (!u) return 0;
    head = u->circuit ? u->circuit : u->concept;
    out[n++] = head;
    cur = head;
    while (n < max && guard++ < 64) {
        const sm_fold_unit *h = sm_fold_get(f, cur);
        int seen = 0, i;
        if (!h || !h->next) break;
        cur = h->next;
        for (i = 0; i < n; i++)
            if (out[i] == cur) seen = 1;
        if (seen) break;
        out[n++] = cur;
    }
    return n;
}

uint32_t sm_fold_role(const sm_fold *f, uint32_t concept) {
    const sm_fold_unit *u = sm_fold_get(f, concept);
    return u ? u->role : SM_FROLE_UNKNOWN;
}

float sm_fold_similarity(const uint64_t a[4], const uint64_t b[4]) {
    uint64_t x[4];
    int i, bits = 0;
    for (i = 0; i < 4; i++) x[i] = a[i] ^ b[i];
    for (i = 0; i < 4; i++) bits += __builtin_popcountll(x[i]);
    return 1.0f - (float)bits / 256.0f;
}

float sm_fold_analog(const sm_fold *f, uint32_t a, uint32_t b) {
    const sm_fold_unit *ua = sm_fold_get(f, a), *ub = sm_fold_get(f, b);
    float sim, role_bonus = 0.0f;
    if (!ua || !ub) return 0.0f;
    sim = sm_fold_similarity(ua->sig, ub->sig);
    if (ua->role && ua->role == ub->role) role_bonus = 0.25f;
    sim += role_bonus * (1.0f - sim);
    return sim > 1.0f ? 1.0f : sim;
}

void sm_fold_harden(sm_fold *f, uint32_t concept, float delta) {
    sm_fold_unit *u;
    if (!f || !concept) return;
    u = fold_slot(f, concept);
    if (!u) return;
    u->stiffness += delta;
    if (u->stiffness > FOLD_STIFF_MAX) u->stiffness = FOLD_STIFF_MAX;
    if (u->stiffness < 0.0f) u->stiffness = 0.0f;
    f->h->hardened++;
}

int sm_fold_prune(sm_fold *f, uint64_t now, uint64_t idle, uint32_t *hardened) {
    uint32_t i, pruned = 0, stiff = 0;
    if (!f) return 0;
    for (i = 0; i < f->cap; i++) {
        sm_fold_unit *u = &f->u[i];
        if (u->used != 1) continue;
        /* A weight that has been reused often is a foundation: harden it. */
        if (u->evidence >= 4u && u->gain > 0.02f) {
            float before = u->stiffness;
            sm_fold_harden(f, u->concept, 0.02f);
            if (u->stiffness > before) stiff++;
            continue;
        }
        /* A weight that has never helped and has not been touched since the
         * last night is noise: set it down instead of carrying it. */
        if (u->evidence <= 1u && u->gain <= 0.0f && now > u->stamp + idle) {
            u->used = 2;
            f->h->count--;
            pruned++;
        }
    }
    f->h->pruned += pruned;
    if (hardened) *hardened = stiff;
    return (int)pruned;
}

int sm_fold_spine(const sm_fold *f, uint32_t concept, const sm_fold_lex *lex, sm_spine *out) {
    const sm_fold_unit *u;
    int best = -1, cond = -1, i;
    uint32_t circ[SM_FOLD_CIRCUIT];
    (void)lex;
    if (!f || !concept || !out) return 0;
    memset(out, 0, sizeof(*out));
    u = sm_fold_get(f, concept);
    if (!u) return 0;
    /* A concept with no links of its own speaks through its circuit: the
     * strongest member is the one that knows something. */
    if (!u->n_links) {
        int n = sm_fold_circuit(f, concept, circ, SM_FOLD_CIRCUIT);
        for (i = 0; i < n; i++) {
            const sm_fold_unit *m = sm_fold_get(f, circ[i]);
            if (m && m->n_links && (!u || m->evidence > u->evidence)) {
                u = m;
                break;
            }
        }
    }
    if (!u || !u->n_links) return 0;
    /* What a thing *is* comes before what it does: a definition reads better
     * as "a cache is a kind of memory" than as a list of its effects. */
    for (i = 0; i < (int)u->n_links; i++) {
        if (best < 0 || u->lw[i] > u->lw[best]) best = i;
        if (u->rel[i] == SM_REL_IS_A && (best < 0 || u->rel[best] != SM_REL_IS_A)) best = i;
        else if (u->rel[i] == SM_REL_IS_A && u->rel[best] == SM_REL_IS_A &&
                 u->lw[i] > u->lw[best])
            best = i;
    }
    /* A precondition is what the definition depends on. Effects are not
     * second clauses: a rule-table co-occurrence is not a fact about what a
     * thing causes, and saying so would put noise in the seed's mouth. */
    for (i = 0; i < (int)u->n_links; i++) {
        if (i == best || u->rel[i] != SM_REL_REQUIRES) continue;
        if (cond < 0 || u->lw[i] > u->lw[cond]) cond = i;
    }
    out->subject = u->concept;
    out->relation = u->rel[best];
    out->object = u->tgt[best];
    out->condition = cond >= 0 ? u->tgt[cond] : 0;
    out->second = 0;
    out->second_rel = 0;
    out->n_circuit = sm_fold_circuit(f, u->concept, out->circuit, SM_FOLD_CIRCUIT);
    out->stiffness = u->stiffness;
    {
        float ev = (float)u->evidence / ((float)u->evidence + 4.0f);
        float g = u->gain > 0.0f ? (u->gain > 1.0f ? 1.0f : u->gain) : 0.0f;
        out->confidence = ev * (0.5f + 0.5f * u->stiffness) * (0.6f + 0.4f * g);
        if (out->confidence > 0.99f) out->confidence = 0.99f;
    }
    return 1;
}

/* ------------------------------------------------------------ unfolding */
static const char *fold_word(const sm_fold_lex *lex, uint32_t id) {
    const char *t = NULL;
    if (lex && lex->text) t = lex->text(lex->ctx, id);
    if (!t || !*t) return "that";
    return t;
}

/* The clause one relation makes, with the object in place. */
static void fold_clause(uint32_t rel, const char *s, const char *o, int pronoun, char *out,
                        size_t cap) {
    const char *subj = pronoun ? "it" : s;
    switch (rel) {
    case SM_REL_IS_A:
        snprintf(out, cap, "%s %s a kind of %s", subj, pronoun ? "is" : "is", o);
        break;
    case SM_REL_CAUSES:
        snprintf(out, cap, "%s causes %s", subj, o);
        break;
    case SM_REL_REQUIRES:
        snprintf(out, cap, "%s requires %s", subj, o);
        break;
    case SM_REL_TRANSFORMS:
        snprintf(out, cap, "%s becomes %s", subj, o);
        break;
    case SM_REL_CONTRADICTS:
        snprintf(out, cap, "%s contradicts %s", subj, o);
        break;
    default:
        snprintf(out, cap, "%s is bound to %s", subj, o);
        break;
    }
}

static void fold_cap_first(char *s) {
    if (s && s[0] >= 'a' && s[0] <= 'z') s[0] = (char)(s[0] - 'a' + 'A');
}

static size_t fold_put(char *out, size_t cap, size_t at, const char *s) {
    size_t n = strlen(s);
    if (at >= cap) return at;
    if (at + n >= cap) n = cap - 1u - at;
    memcpy(out + at, s, n);
    out[at + n] = '\0';
    return at + n;
}

int sm_fold_unfold(const sm_fold *f, const sm_fold_lex *lex, const sm_spine *sp, char *out,
                   size_t cap) {
    char clause[192];
    const char *s, *o;
    size_t at = 0;
    (void)f;
    if (!sp || !out || cap < 32) return 0;
    out[0] = '\0';
    s = fold_word(lex, sp->subject);
    o = fold_word(lex, sp->object);
    fold_clause(sp->relation, s, o, 0, clause, sizeof(clause));
    fold_cap_first(clause);
    at = fold_put(out, cap, at, clause);
    at = fold_put(out, cap, at, ".");
    /* A second relation says one more true thing; a precondition says what
     * the first clause depends on. */
    if (sp->second) {
        char sub[192];
        snprintf(sub, sizeof(sub), " It %s %s.",
                 sp->second_rel == SM_REL_TRANSFORMS ? "becomes"
                 : sp->second_rel == SM_REL_CONTRADICTS ? "contradicts"
                                                        : "causes",
                 fold_word(lex, sp->second));
        at = fold_put(out, cap, at, sub);
    }
    if (sp->condition) {
        char sub[192];
        snprintf(sub, sizeof(sub), " This holds only while %s.",
                 fold_word(lex, sp->condition));
        at = fold_put(out, cap, at, sub);
    }
    /* The circuit is what the seed is aware of around the thought: naming it
     * is the difference between one fact and a context. */
    if (sp->n_circuit >= 3) {
        char line[256];
        int i, named = 0;
        size_t used = (size_t)snprintf(line, sizeof(line), " In the same circuit:");
        for (i = 0; i < sp->n_circuit && used + 40 < sizeof(line); i++) {
            if (sp->circuit[i] == sp->subject) continue;
            used += (size_t)snprintf(line + used, sizeof(line) - used, "%s %s",
                                     named ? "," : "",
                                     fold_word(lex, sp->circuit[i]));
            named++;
        }
        used += (size_t)snprintf(line + used, sizeof(line) - used, ".");
        at = fold_put(out, cap, at, line);
    }
    return out[0] ? 1 : 0;
}

int sm_fold_unfold_code(const sm_fold *f, const sm_fold_lex *lex, const sm_spine *sp, char *out,
                        size_t cap) {
    const char *s, *o;
    (void)f;
    if (!sp || !out || cap < 64) return 0;
    s = fold_word(lex, sp->subject);
    o = fold_word(lex, sp->object);
    if (sp->relation == SM_REL_IS_A && sm_fold_role(f, sp->subject) == SM_FROLE_CALLABLE)
        snprintf(out, cap, "def %s(value):\n    return %s(value)\n", s, o);
    else
        snprintf(out, cap, "# %s %s %s\n", s, sm_rel_name(sp->relation), o);
    return out[0] ? 1 : 0;
}

uint32_t sm_fold_count(const sm_fold *f) { return f ? f->h->count : 0u; }
uint32_t sm_fold_circuits(const sm_fold *f) {
    uint32_t i, heads = 0;
    if (!f) return 0;
    for (i = 0; i < f->cap; i++)
        if (f->u[i].used == 1 && f->u[i].circuit == f->u[i].concept) heads++;
    return heads;
}

uint64_t sm_fold_bytes_used(const sm_fold *f) {
    if (!f) return 0;
    return ((sizeof(fold_header) + 63ull) & ~63ull) + (uint64_t)f->cap * sizeof(sm_fold_unit);
}

void sm_fold_stats(const sm_fold *f, char *out, size_t cap) {
    uint32_t i, stiff = 0, linked = 0, heads = 0;
    float mean_stiff = 0.0f;
    if (!f) {
        snprintf(out, cap, "{\"units\":0}");
        return;
    }
    for (i = 0; i < f->cap; i++) {
        const sm_fold_unit *u = &f->u[i];
        if (u->used != 1) continue;
        if (u->n_links) linked++;
        if (u->circuit == u->concept) heads++;
        if (u->stiffness >= 0.5f) stiff++;
        mean_stiff += u->stiffness;
    }
    if (f->h->count) mean_stiff /= (float)f->h->count;
    snprintf(out, cap,
             "{\"units\":%u,\"cap\":%u,\"linked\":%u,\"circuits\":%u,\"stiff\":%u,"
             "\"mean_stiffness\":%.3f,\"touches\":%llu,\"pruned\":%llu,"
             "\"hardened\":%llu,\"bytes\":%llu}",
             f->h->count, f->cap, linked, heads, stiff, (double)mean_stiff,
             (unsigned long long)f->h->touches, (unsigned long long)f->h->pruned,
             (unsigned long long)f->h->hardened,
             (unsigned long long)sm_fold_bytes_used(f));
}
