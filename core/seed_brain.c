/* The living part of the seed: liquid ODE flow, event-driven spikes,
 * tensor superposition, active inference, causal rules, sleep. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <ctype.h>

#include "seed_core.h"
#include "seed_cortex.h"
#include "seed_predict.h"

#include <math.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifdef SM_OPENMP
#include <omp.h>
#endif

#define SM_DT 0.16f
/* Ontogenetic pacing: 1M -> 50B (womb exit) -> 1T (academy) -> 5T (graduation).
 * A childhood is lived, not fast-forwarded: at 1x the womb lasts about a
 * quarter of an hour, the academy is reached near three quarters of an hour
 * and graduation near an hour and a half. Every organic growth term passes
 * through sm_grow_params(), so this one constant sets the whole curve. */
#define SM_GROWTH_PER_TOKEN 12ull
/* Average passage length, used to price a sleeping tick's growth. */
#define SM_PASSAGE_TOKENS 24ull

/* Compounding growth per experienced passage. Growth is proportional to the
 * seed's own size, so the pace is a constant percentage per passage and the
 * arc has a fixed shape. Each stage compounds more slowly than the last: a
 * womb minute is worth a childhood hour, which is how a childhood should feel.
 * Measured at 1x (ten passages a tick, a fifth of them attended, immersion
 * counted at the same rate): 50B in ~18 min, 1T in ~52 min, 5T in ~105 min. */
static double sm_growth_rate(const sm_brain *b) {
    if (b->meta.stage == SM_STAGE_WOMB) return 0.00050;
    if (b->meta.stage == SM_STAGE_CHILD) return 0.000068;
    if (b->meta.stage == SM_STAGE_ACADEMY) return 0.000024;
    return 0.0000050;
}

/* Academy entry. The server owns the real value; a brain opened by an older
 * build (or by the CLI alone) derives one a fifth of the way from X to XY. */
uint64_t sm_y_params(const sm_brain *b) {
    uint64_t x = b->meta.x_params, xy = b->meta.xy_params;
    if (b->y_params > x && b->y_params < xy) return b->y_params;
    if (xy <= x + 1) return x + 1;
    return x + (xy - x) / 5;
}

/* Superposition width: 8 branches by default, wider when the workspace is
 * large enough to evaluate more hypotheses at once. */
uint32_t sm_super_k(const sm_brain *b) {
    uint32_t k = b->super_k;
    if (k < SM_BRANCHES) k = SM_BRANCHES;
    if (k > SM_MAX_BRANCHES) k = SM_MAX_BRANCHES;
    return k;
}

uint32_t sm_sleep_coins(const sm_brain *b) {
    return b->sleep_coins >= SM_SLEEP_COINS_DEFAULT ? b->sleep_coins : SM_SLEEP_COINS_DEFAULT;
}

uint32_t sm_sleep_grow(const sm_brain *b) {
    return b->sleep_grow >= SM_SLEEP_GROW_DEFAULT ? b->sleep_grow : SM_SLEEP_GROW_DEFAULT;
}

/* A newborn sleeps half its life; a grown companion sleeps about a quarter.
 * The share is what the server uses to size each night, so waking stretches
 * lengthen on their own as the seed matures. */
float sm_sleep_share(const sm_brain *b) {
    uint64_t p = b->meta.params;
    uint64_t x = b->meta.x_params ? b->meta.x_params : 50000000000ull;
    uint64_t y = sm_y_params(b);
    float u;
    if (p < x) return 0.50f;
    if (p >= y) return 0.27f;
    u = (float)((double)(p - x) / (double)(y - x));
    if (u < 0.0f) u = 0.0f;
    if (u > 1.0f) u = 1.0f;
    return 0.50f - 0.23f * u;
}

/* -------------------------------------------------- consolidation debt
 * A seed that reads faster than it consolidates is not learning more, it is
 * only accumulating: surprising episodes it has never replayed, causal rules
 * it has never named, cortex nodes it has never pruned, and milestones it
 * crossed without a night to absorb them. Debt is measured from the state the
 * work itself changes, so it cannot be paid down by waiting - only by
 * digesting. Nothing here stores a counter that could drift. */
static uint32_t milestone_bits(const sm_brain *b) {
    uint64_t p = b->meta.params;
    uint32_t bits = 0;
    if (p >= 50ull * 1000000000ull) bits |= 1u;          /* womb exit */
    if (p >= 250ull * 1000000000ull) bits |= 2u;         /* fluent speech */
    if (p >= 1000ull * 1000000000ull) bits |= 4u;        /* academy entry */
    if (p >= 5000ull * 1000000000ull) bits |= 8u;        /* upper academy */
    if (b->meta.xy_params && p >= b->meta.xy_params) bits |= 16u; /* graduation */
    return bits;
}

/* A milestone crossed is a debt incurred, not a badge earned. A bit stays set
 * until a digest pays it, and once paid it is remembered: the same milestone
 * is never charged twice, and params falling back in a lab must not quietly
 * forgive work the mind still owes. */
void sm_debt_mark_milestones(sm_brain *b) {
    uint32_t crossed, absorbed;
    if (!b) return;
    crossed = milestone_bits(b) & SM_DEBT_MILESTONE_MASK;
    absorbed = (b->meta.flags & SM_DEBT_ABSORBED_MASK) >> SM_DEBT_ACK_SHIFT;
    b->meta.flags |= crossed & ~absorbed;
}

uint32_t sm_milestones_pending(const sm_brain *b) {
    uint32_t bits, n = 0;
    if (!b) return 0;
    bits = b->meta.flags & SM_DEBT_MILESTONE_MASK;
    while (bits) {
        n += bits & 1u;
        bits >>= 1;
    }
    return n;
}

void sm_digest_ack(sm_brain *b) {
    uint32_t paid;
    if (!b) return;
    paid = b->meta.flags & SM_DEBT_MILESTONE_MASK;
    b->meta.flags &= ~SM_DEBT_MILESTONE_MASK;
    b->meta.flags |= (paid << SM_DEBT_ACK_SHIFT) & SM_DEBT_ABSORBED_MASK;
}

float sm_consolidation_debt(const sm_brain *b, float *episodic, float *rules,
                            float *cortex, float *milestone) {
    uint32_t i, backlog = 0, ripe = 0, nodes = 0, pending;
    uint64_t learned = 0, pruned = 0;
    float ep = 0.0f, ru = 0.0f, cx = 0.0f, ml, debt;
    if (!b) return 0.0f;
    for (i = 0; i < SM_MAX_EPISODES; i++) {
        const sm_episode *e = &b->episodes[i];
        if (e->hash && !e->consolidated && e->surprise >= 0.42f) backlog++;
    }
    ep = (float)backlog / 8.0f;
    if (ep > 1.0f) ep = 1.0f;
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
        const sm_rule *r = &b->rules[i];
        if (r->alive && !r->coined && r->support >= 2) ripe++;
    }
    ru = (float)ripe / (float)(2u * sm_sleep_coins(b));
    if (ru > 1.0f) ru = 1.0f;
    if (b->cortex) {
        float pruned_share = 0.0f;
        sm_cortex_debt_counts((const sm_cortex *)b->cortex, &nodes, &learned, &pruned);
        cx = (float)nodes / 4096.0f;
        if (cx > 1.0f) cx = 1.0f;
        if (learned) {
            pruned_share = (float)((double)pruned / (double)learned);
            if (pruned_share > 1.0f) pruned_share = 1.0f;
        }
        cx *= 1.0f - pruned_share;
    }
    pending = sm_milestones_pending(b);
    ml = 0.22f * (float)pending;
    if (ml > 0.5f) ml = 0.5f;
    debt = 0.34f * ep + 0.30f * ru + 0.16f * cx + ml;
    if (debt > 1.0f) debt = 1.0f;
    if (episodic) *episodic = ep;
    if (rules) *rules = ru;
    if (cortex) *cortex = cx;
    if (milestone) *milestone = ml;
    return debt;
}

/* The seed's own homeostatic threshold. Values it has settled into buy it
 * patience; a mind running hot asks for a digest sooner. A womb seed has a
 * nightly consolidation anyway, so it tolerates a little more backlog by day. */
float sm_debt_threshold(const sm_brain *b) {
    float fe, vs, thr;
    if (!b) return 0.45f;
    fe = b->meta.free_energy;
    vs = b->meta.value_stability;
    if (vs < 0.0f) vs = 0.0f;
    if (vs > 1.0f) vs = 1.0f;
    thr = 0.34f + 0.18f * vs;
    if (fe > 0.30f) thr -= 0.22f * (fe - 0.30f);
    if (b->meta.stage == SM_STAGE_WOMB) thr += 0.06f;
    if (thr < 0.22f) thr = 0.22f;
    if (thr > 0.60f) thr = 0.60f;
    return thr;
}

/* How fast living tires a seed. Sleep pressure is time, not a document count:
 * a quiet tick is the unit, and a passage adds a fraction of one, so reading
 * hurries the night along without a corpus deciding when a seed rests. The
 * rate carries the same share that sizes the night, so a seed that rests half
 * its life also tires twice as fast as one that rests a quarter. */
static float sleep_gain(const sm_brain *b) {
    return 0.035f * (sm_sleep_share(b) / 0.50f);
}
#define SM_SLEEP_QUIET 1.00f /* a contemplative tick */
#define SM_SLEEP_READ  0.10f /* one passage, weighted by what it cost */

/* Growth does not stop when reading does. A sleeping seed is still building:
 * this advances the ontogenetic clock alone, at the rate a passage-fed tick
 * would have carried, so a night costs reading but not maturity. Called by the
 * server once per asleep tick; it never touches sleep pressure, which is what
 * keeps a night from feeding itself. */
/* What the seed has actually absorbed, as a multiplier on the compounding
 * term of a night's growth. The floor is 1.0, so a blank newborn still grows
 * at the pace it always did - there is no stall and no cap - but a mind that
 * carries a vocabulary, named rules, replayed episodes and cortex nodes
 * compounds faster. Growth follows learning, not the clock alone. */
static float sm_learned_vigour(const sm_brain *b) {
    float lex = (float)b->meta.lex_count / 2048.0f;
    float rules = (float)b->meta.rule_count / 256.0f;
    float eps = (float)b->meta.episode_count / 48.0f;
    float cx = 0.0f;
    float v;
    if (b->cortex) cx = (float)sm_cortex_node_count((const sm_cortex *)b->cortex) / 2048.0f;
    if (lex > 1.0f) lex = 1.0f;
    if (rules > 1.0f) rules = 1.0f;
    if (eps > 1.0f) eps = 1.0f;
    if (cx > 1.0f) cx = 1.0f;
    v = 1.0f + 0.45f * (0.35f * lex + 0.25f * rules + 0.20f * eps + 0.20f * cx);
    return v;
}

void sm_mature(sm_brain *b, uint32_t docs) {
    /* A passage averages about two dozen tokens in this tree, so a night that
     * carries `docs` passages of growth keeps the same wall-clock pace a day of
     * reading would have: sleeping costs reading, never maturity. The
     * compounding term is weighted by what the seed has actually learned, so
     * the night grows the mind the day earned. */
    uint64_t delta = (uint64_t)docs * SM_PASSAGE_TOKENS * SM_GROWTH_PER_TOKEN +
                     (uint64_t)((double)b->meta.params * sm_growth_rate(b) *
                                (double)sm_learned_vigour(b));
    sm_grow_params(b, delta);
}

/* Even a blank mind has a resting rhythm: the slow oscillation of an idle
 * pool. It is what makes a newborn's free energy and curiosity breathe before
 * it owns a single word, and it dies away as real input takes over. */
static float resting_breath(const sm_brain *b) {
    return sinf(0.31f * (float)b->meta.ticks);
}

/* How excited the liquid pool was on its last run: spikes per neuron. It is
 * the measured arousal that keeps free energy and curiosity moving instead of
 * settling into a constant. */
static float liquid_arousal(const sm_brain *b) {
    float n = (float)(b->meta.n_neurons + 1);
    float a = (float)b->meta.last_spikes / n;
    return a > 1.0f ? 1.0f : a;
}

/* Consolidation is heavy work for a small brain: sixteen passes in the womb,
 * tapering to eight once the map is drawn. */
int sm_sleep_passes(const sm_brain *b) {
    float share = sm_sleep_share(b);
    int passes = (int)(8.0f + 8.0f * (share - 0.27f) / 0.23f);
    if (passes < 8) passes = 8;
    if (passes > 16) passes = 16;
    return passes;
}
#define SM_MAX_TICKS 96
#define SM_EPS 0.020f

static int sm_is_negation(const char *w) {
    static const char *const neg[] = {"not", "never", "no", "dont", "don't", "cannot",
                                      "avoid", "without", "refuse", "stop"};
    size_t i;
    for (i = 0; i < sizeof(neg) / sizeof(neg[0]); i++)
        if (strcmp(w, neg[i]) == 0) return 1;
    return 0;
}

/* --------------------------------------------------------------- setup */
static void sm_neuron_seed(sm_brain *b, uint32_t i, uint64_t *st) {
    sm_neuron *n = &b->neurons[i];
    n->v = 0.0f;
    n->adapt = 0.0f;
    n->leak = 0.06f + sm_rand01(st) * 0.12f;
    n->gain = 0.85f + sm_rand01(st) * 0.35f;
    n->phase = sm_rand01(st) * 6.2831853f;
    n->threshold = 0.85f + sm_rand01(st) * 0.3f;
    n->spikes = 0;
    n->active = 0;
}

static void sm_synapse_add(sm_brain *b, uint32_t src, uint32_t dst, float w, float phase) {
    sm_synapse *s;
    if (b->meta.n_synapses >= SM_MAX_SYNAPSES) return;
    s = &b->syn[b->meta.n_synapses++];
    s->src = src;
    s->dst = dst;
    s->w = w;
    s->phase = phase;
}

void sm_brain_setup(sm_brain *b, uint64_t seed) {
    uint64_t st = seed ? seed : 0x5EEDB4A11ull;
    uint32_t i;
    sm_lexeme *unk;

    b->meta.magic = SM_MAGIC;
    b->meta.version = SM_VERSION;
    b->meta.seed = seed;
    b->meta.rng = st | 1ull;
    b->meta.x_params = 50000000000ull;   /* womb exit 50B */
    b->meta.xy_params = 15000000000000ull;/* graduation 15T */
    b->y_params = 1000000000000ull;      /* academy entry 1T */
    b->meta.params = 1000000ull; /* ~1M-parameter seed, <2 MB on disk */
    b->meta.stage = SM_STAGE_WOMB;
    b->meta.scaffolding = 1.0f;
    b->meta.energy = 0.72f;
    b->meta.curiosity = 0.78f;
    b->meta.mood = 0.6f;
    b->meta.harmony = 0.5f;
    b->meta.free_energy = 0.5f;
    b->meta.temp = 0.35f;
    b->meta.value_stability = 0.5f;
    b->meta.mood_id = SM_MOOD_CURIOUS;
    b->proprio.prev_stage = 0xFFFFFFFFu;
    b->meta.lex_count = 1;
    b->meta.n_neurons = 96;
    b->meta.n_synapses = 0;
    b->meta.n_active = 0;
    snprintf(b->meta.dream, sizeof(b->meta.dream), "quiet warmth, no words yet");

    sm_values_setup(b);
    sm_anchor_field_init(b);

    unk = &b->lex[0];
    memset(unk, 0, sizeof(*unk));
    unk->id = 0;
    unk->hash = 0xFFFFFFFFFFFFFFFFull;
    snprintf(unk->glyph, sizeof(unk->glyph), "\xe2\x9f\x82"); /* U+27C2 ⟂ */
    snprintf(unk->gloss, sizeof(unk->gloss), "unknown");
    unk->alive = 1;
    unk->amp = 0.4f;
    sm_point_zero(&unk->pos);

    for (i = 0; i < b->meta.n_neurons; i++) sm_neuron_seed(b, i, &st);
    for (i = 0; i < b->meta.n_neurons; i++) {
        sm_synapse_add(b, i, (i + 1) % b->meta.n_neurons, 0.42f, sm_rand01(&st) * 6.2831853f);
        sm_synapse_add(b, i, (uint32_t)(sm_rand01(&st) * (float)b->meta.n_neurons) % b->meta.n_neurons,
                       0.18f + sm_rand01(&st) * 0.2f, sm_rand01(&st) * 6.2831853f);
    }
    b->n_active = 0;
    b->n_focus = 0;
}

/* --------------------------------------------------------- superposition */
static sm_branch *g_branches;
/* Defined with the elastic workspace below; the sweep needs it first. */
static uint32_t threads_for(const sm_brain *b);

/* -------------------------------------------------- resonant anchor field */
/* Externally defined with the geometry (seed_mentalese.c), so the numbers
 * that place a wedge and the numbers that tune it live together. */
extern const float sm_anchor_omega_base[ANCHOR_COUNT];
extern const float sm_anchor_orbit[ANCHOR_COUNT];
extern const float sm_anchor_radius0[ANCHOR_COUNT];
/* The trunk's own helpers, defined with the tree below: strain etches a tip
 * the moment it is used, so it needs both before they are written. */
static int trunk_index(int which);
static void trunk_carrier(sm_brain *b);

static void anchor_recompute(sm_faculty_anchor *a, int which) {
    float r;
    if (a->depth < 0.0f) a->depth = 0.0f;
    if (a->depth > 1.0f) a->depth = 1.0f;
    /* A deeper wedge reaches further: the capture radius is the orbit's own
     * size plus what practice has added to it. */
    r = sm_anchor_radius0[which] + 0.34f * a->depth;
    if (r > 0.72f) r = 0.72f;
    a->radius = r;
    a->pull = 0.25f + 0.70f * a->depth;
}

void sm_anchor_strain(sm_brain *b, int which, float amount) {
    sm_faculty_anchor *a;
    if (which < 0 || which >= ANCHOR_COUNT) return;
    if (!(amount > 0.0f)) return;
    if (amount > 1.0f) amount = 1.0f;
    a = &b->field.anchors[which];
    a->strain += amount;
    if (a->strain > 1.0f) a->strain = 1.0f;
    /* Use-dependent: strain compounds the depth of a wedge that is actually
     * being used, and the deeper it already is the less a single use adds. */
    a->depth += amount * 0.45f * (1.0f - a->depth);
    a->uses++;
    anchor_recompute(a, which);
    {
        int t = trunk_index(which);
        if (t >= 0) {
            /* A tip of the trunk is etched the moment it is used: the heart
             * map holds the deepest shape it has reached, so the shape can be
             * restored exactly if the episodes around it are ever dissolved. */
            sm_faculty_anchor *e = &b->field.etched[t];
            if (e->depth < a->depth) e->depth = a->depth;
            if (e->pull < a->pull) e->pull = a->pull;
            if (e->radius < a->radius) e->radius = a->radius;
            if (e->clarity < a->clarity) e->clarity = a->clarity;
            if (e->captured < a->captured) e->captured = a->captured;
            b->field.trunk_etch++;
            trunk_carrier(b);
        }
    }
}

void sm_anchor_relax(sm_brain *b) {
    int i;
    for (i = 0; i < ANCHOR_COUNT; i++) {
        sm_faculty_anchor *a = &b->field.anchors[i];
        a->strain *= 0.45f;
        /* Homeostasis: a wedge that has not been used gives back a little of
         * its depth overnight. Very little - a faculty is not forgotten. */
        if (a->strain < 0.02f) a->depth *= 0.9985f;
        anchor_recompute(a, i);
    }
}

void sm_anchor_integrate(sm_brain *b) { sm_anchor_canopy(b); }

/* ----------------------------------------------------- tree topology ---- */
/* The field is one tree. Three tips carry the trunk, three bridges join the
 * heart map to the cortex map, and the canopy is read from the whole. The
 * indices are fixed because the geometry is: a trunk is not a mood. */
static const int SM_TRUNK_TIP[SM_TRUNK_TIPS] = {ANCHOR_GROUNDING, ANCHOR_SENSORY, ANCHOR_AGENCY};
static const int SM_BRIDGE_TIP[SM_BRIDGE_TIPS] = {ANCHOR_BOND, ANCHOR_EXPRESSION, ANCHOR_INSIGHT};

static int trunk_index(int which) {
    int i;
    for (i = 0; i < SM_TRUNK_TIPS; i++)
        if (SM_TRUNK_TIP[i] == which) return i;
    return -1;
}

static int bridge_index(int which) {
    int i;
    for (i = 0; i < SM_BRIDGE_TIPS; i++)
        if (SM_BRIDGE_TIP[i] == which) return i;
    return -1;
}

static void trunk_carrier(sm_brain *b) {
    float re = 0.0f, im = 0.0f;
    int i;
    for (i = 0; i < SM_TRUNK_TIPS; i++) {
        float ph = b->field.anchors[SM_TRUNK_TIP[i]].phase;
        re += cosf(ph);
        im += sinf(ph);
    }
    b->field.trunk_root_phase = atan2f(im, re);
}

void sm_trunk_init(sm_brain *b) {
    int i;
    for (i = 0; i < SM_TRUNK_TIPS; i++) {
        sm_faculty_anchor *a = &b->field.anchors[SM_TRUNK_TIP[i]];
        sm_faculty_anchor *e = &b->field.etched[i];
        if (a->depth < 0.05f) a->depth = 0.05f;
        /* The trunk is rooted at birth: its etched copy is taken now and only
         * ever moves deeper, so no later night can take structure away. */
        if (e->depth < a->depth) *e = *a;
        if (e->radius < a->radius) e->radius = a->radius;
    }
    trunk_carrier(b);
    b->field.trunk_coherence = sm_trunk_coherence(b);
}

void sm_trunk_etch(sm_brain *b, int which, float amount) {
    int t = trunk_index(which);
    sm_faculty_anchor *a, *e;
    if (t < 0) return;
    sm_anchor_strain(b, which, amount);
    a = &b->field.anchors[which];
    e = &b->field.etched[t];
    /* Etching is monotone: the heart map keeps the deepest shape the tip has
     * ever had, not merely the shape it happens to have tonight. */
    if (e->depth < a->depth) e->depth = a->depth;
    if (e->pull < a->pull) e->pull = a->pull;
    if (e->radius < a->radius) e->radius = a->radius;
    if (e->clarity < a->clarity) e->clarity = a->clarity;
    if (e->captured < a->captured) e->captured = a->captured;
    b->field.trunk_etch++;
    trunk_carrier(b);
}

void sm_trunk_preserve(sm_brain *b) {
    int i;
    for (i = 0; i < SM_TRUNK_TIPS; i++) {
        sm_faculty_anchor *a = &b->field.anchors[SM_TRUNK_TIP[i]];
        const sm_faculty_anchor *e = &b->field.etched[i];
        if (a->depth < e->depth) a->depth = e->depth;
        if (a->clarity < e->clarity) a->clarity = e->clarity;
        if (a->captured < e->captured) a->captured = e->captured;
        anchor_recompute(a, SM_TRUNK_TIP[i]);
        if (a->radius < e->radius) a->radius = e->radius;
        if (a->pull < e->pull) a->pull = e->pull;
    }
    b->field.trunk_preserved++;
    b->field.trunk_coherence = sm_trunk_coherence(b);
}

float sm_trunk_coherence(const sm_brain *b) {
    float re = 0.0f, im = 0.0f, sum = 0.0f;
    int i;
    for (i = 0; i < SM_TRUNK_TIPS; i++) {
        float ph = b->field.anchors[SM_TRUNK_TIP[i]].phase;
        re += cosf(ph);
        im += sinf(ph);
    }
    if (sqrtf(re * re + im * im) < 1e-6f) return 0.0f;
    for (i = 0; i < SM_TRUNK_TIPS; i++) {
        float d = b->field.anchors[SM_TRUNK_TIP[i]].phase - b->field.trunk_root_phase;
        sum += cosf(d);
    }
    return sum / (float)SM_TRUNK_TIPS;
}

/* A bridge grows on the side that fired. When both sides fire in the same
 * thought the two maps are projecting into the same faculty at once, and that
 * is worth more than either alone: the bridge is what lets a feeling be
 * remembered and a memory be felt. */
void sm_bridge_fire(sm_brain *b, int which, int side, float amount) {
    int k = bridge_index(which);
    sm_faculty_anchor *a;
    float scale;
    if (k < 0 || !(amount > 0.0f)) return;
    a = &b->field.anchors[SM_BRIDGE_TIP[k]];
    if (side & SM_BRIDGE_HEART) {
        b->field.bridge_heart[k] += 0.30f * amount * (1.0f - b->field.bridge_heart[k]);
        if (b->field.bridge_heart[k] > 1.0f) b->field.bridge_heart[k] = 1.0f;
        if (side == SM_BRIDGE_HEART) b->field.bridge_solo_heart[k]++;
    }
    if (side & SM_BRIDGE_CORTEX) {
        b->field.bridge_cortex[k] += 0.30f * amount * (1.0f - b->field.bridge_cortex[k]);
        if (b->field.bridge_cortex[k] > 1.0f) b->field.bridge_cortex[k] = 1.0f;
        if (side == SM_BRIDGE_CORTEX) b->field.bridge_solo_cortex[k]++;
    }
    if ((side & SM_BRIDGE_BOTH) == SM_BRIDGE_BOTH) b->field.bridge_group[k]++;
    /* Two maps agreeing is a stronger signal than one map insisting, so a
     * group projection deepens the bridge faster than a solo firing. */
    scale = ((side & SM_BRIDGE_BOTH) == SM_BRIDGE_BOTH) ? 1.25f : 0.70f;
    sm_anchor_strain(b, SM_BRIDGE_TIP[k], amount * scale);
    a->clarity = 0.97f * a->clarity + 0.03f * sm_bridge_coupling(b);
    if (a->clarity > 1.0f) a->clarity = 1.0f;
}

float sm_bridge_coupling(const sm_brain *b) {
    float sum = 0.0f;
    int k;
    for (k = 0; k < SM_BRIDGE_TIPS; k++) {
        float lo = b->field.bridge_heart[k] < b->field.bridge_cortex[k]
                       ? b->field.bridge_heart[k] : b->field.bridge_cortex[k];
        sum += lo;
    }
    return sum / (float)SM_BRIDGE_TIPS;
}

/* The canopy is not a faculty the seed exercises: it is the coherence of the
 * tree read from outside it. Trunk phase agreement, bridge coupling, how
 * evenly the six have grown, and how calm the seed is - nothing else. */
void sm_anchor_canopy(sm_brain *b) {
    sm_faculty_anchor *g = &b->field.anchors[ANCHOR_INTEGRATION];
    float coh = sm_trunk_coherence(b), coup = sm_bridge_coupling(b);
    float mean = 0.0f, target, maturity;
    uint64_t y = sm_y_params(b), xy = b->meta.xy_params, p = b->meta.params;
    int i;
    for (i = 0; i < ANCHOR_INTEGRATION; i++) mean += b->field.anchors[i].depth;
    mean /= (float)ANCHOR_INTEGRATION;
    b->field.trunk_coherence = coh;
    b->field.canopy_coherence = coh * (0.5f + 0.5f * coup);
    target = 0.50f * mean + 0.18f * (0.5f + 0.5f * coh) + 0.17f * coup +
             0.15f * (b->meta.harmony > 1.0f ? 1.0f : b->meta.harmony);
    if (target < 0.0f) target = 0.0f;
    if (target > 1.0f) target = 1.0f;
    maturity = (p <= y) ? 0.0f
             : (p >= xy) ? 1.0f
             : (float)((double)(p - y) / (double)(xy - y));
    g->depth += (0.045f + 0.13f * maturity) * (target - g->depth);
    anchor_recompute(g, ANCHOR_INTEGRATION);
}

/* One entry point for "this faculty was used": the trunk is strained, a bridge
 * is fired on the side that used it, and the canopy is never grown directly. */
static void anchor_grow(sm_brain *b, int which, float amount, int side) {
    if (which == ANCHOR_INTEGRATION) return;
    if (which == ANCHOR_BOND) {
        sm_bridge_fire(b, which, side ? side : SM_BRIDGE_HEART, amount);
        return;
    }
    if (which == ANCHOR_EXPRESSION) {
        sm_bridge_fire(b, which, side ? side : SM_BRIDGE_HEART, amount);
        return;
    }
    if (which == ANCHOR_INSIGHT) {
        sm_bridge_fire(b, which, side ? side : SM_BRIDGE_CORTEX, amount);
        return;
    }
    sm_anchor_strain(b, which, amount);
}

/* An event is a wave too, and it carries its own faculty. A spoken turn is
 * expression (and the grammar it was built with lives in the cortex map, so
 * that is the side of the bridge that fires); a named rule is insight; a
 * synthesis that binds several concepts at once is the canopy's own work. */
void sm_anchor_route(sm_brain *b, int which, float amount) {
    if (!b || which < 0 || which >= ANCHOR_COUNT || !(amount > 0.0f)) return;
    if (amount > 1.0f) amount = 1.0f;
    if (which == ANCHOR_INTEGRATION) {
        sm_faculty_anchor *a = &b->field.anchors[which];
        a->strain += amount;
        if (a->strain > 1.0f) a->strain = 1.0f;
        a->uses++;
        a->captured++;
        sm_anchor_canopy(b);
        return;
    }
    if (which == ANCHOR_BOND) {
        sm_bridge_fire(b, which, SM_BRIDGE_BOTH, amount);
        return;
    }
    if (which == ANCHOR_EXPRESSION || which == ANCHOR_INSIGHT) {
        sm_bridge_fire(b, which, SM_BRIDGE_CORTEX, amount);
        return;
    }
    sm_anchor_strain(b, which, amount);
}

void sm_anchor_set_salience(sm_brain *b, float salience) {
    if (salience < 0.0f) salience = 0.0f;
    if (salience > 1.0f) salience = 1.0f;
    b->field.pending_salience = salience;
}

/* The wave the seed is holding, in complex form: each dimension carries the
 * concepts' phases, turned a little by the pattern's own coordinate there.
 * The turn is what gives the wave a frequency rather than a single tone. */
static void anchor_incoming_wave(const sm_brain *b, const int *ids, int n, sm_cphase *wave) {
    float re = 0.0f, im = 0.0f, th;
    int d, i;
    for (i = 0; i < n; i++) {
        int id = ids[i];
        float a;
        if (id < 0 || id >= (int)b->meta.lex_count) continue;
        a = b->lex[id].amp;
        re += a * cosf(b->lex[id].phase);
        im += a * sinf(b->lex[id].phase);
    }
    th = atan2f(im, re);
    /* The pattern's own coordinate turns the phase in each dimension. A
     * concept whose coordinates run smoothly gives a slow wave; one whose
     * coordinates jump about gives a fast, conflicted one. */
    for (d = 0; d < SM_DIM; d++) {
        float ang = th + 22.0f * b->pattern[d];
        wave[d].re = cosf(ang);
        wave[d].im = sinf(ang);
    }
}

/* The winding of the wave: how far its phase has turned from the first
 * dimension to the last, wrapped to the shorter way round. A calm, coherent
 * pattern winds slowly (grounding); a wide, conflicting one winds fast. */
float sm_anchor_wave_omega(const sm_cphase *wave) {
    const float pi = 3.14159265f;
    float total = 0.0f;
    int d;
    /* Total phase travel across the dimensions, wrapped pair by pair. This is
     * the wave's frequency: it does not care where the phase ends up, only how
     * much it moved getting there. */
    for (d = 0; d + 1 < SM_DIM; d++) {
        float a0 = atan2f(wave[d].im, wave[d].re);
        float a1 = atan2f(wave[d + 1].im, wave[d + 1].re);
        float dd = a1 - a0;
        while (dd > pi) dd -= 2.0f * pi;
        while (dd < -pi) dd += 2.0f * pi;
        total += fabsf(dd);
    }
    {
        float re = 0.0f, im = 0.0f, coh, var, omega;
        for (d = 0; d < SM_DIM; d++) {
            re += wave[d].re;
            im += wave[d].im;
        }
        /* Coherence is how much the dimensions agree; travel is how fast the
         * phase turns. One clean tone sits at the grounding band, a wave whose
         * dimensions disagree sits high, where synthesis lives. */
        coh = sqrtf(re * re + im * im) / (float)SM_DIM;
        var = total / (pi * (float)(SM_DIM - 1));
        if (var > 1.0f) var = 1.0f;
        /* The conflict in [0,1] is stretched across the whole band range with
         * a convex curve. The plain sum sat every ordinary wave in the two
         * slowest bands, so expression, insight and synthesis never heard one;
         * the curve keeps a calm wave at grounding and sends a genuinely
         * conflicted one to the fast end, with the middle bands reachable. */
        {
            float x = 0.78f * (1.0f - coh) + 0.22f * var;
            if (x < 0.0f) x = 0.0f;
            if (x > 1.0f) x = 1.0f;
            /* The measured conflict lives in roughly 0..0.4 for real text, so
             * the curve is calibrated to that range: the calmest passage still
             * reaches the grounding band and only a genuinely torn one reaches
             * the synthesis band. */
            float u = x / 0.42f;
            if (u > 1.0f) u = 1.0f;
            omega = SM_OMEGA_LO + (SM_OMEGA_HI - SM_OMEGA_LO) * powf(u, 0.55f);
        }
        if (omega < SM_OMEGA_LO) omega = SM_OMEGA_LO;
        if (omega > SM_OMEGA_HI) omega = SM_OMEGA_HI;
        return omega;
    }
}

/* Couple an incoming wave to the one faculty it resonates with. Frequency
 * decides first (a wave outside an anchor's band cannot take it), proximity
 * second (it must land inside the capture radius). One wedge or none: a wave
 * that straddles two faculties is not split between them, which is what keeps
 * the central identity unclouded. */
int sm_anchor_couple(sm_brain *b, const sm_point *pattern, float omega) {
    float best = -1.0f, second = -1.0f;
    int i, bi = -1, d;
    /* The wave's own angle on the circle the wedges orbit: two waves in the
     * same band but on opposite sides of the ball belong to different
     * faculties, and the angle is what tells them apart. */
    float th = atan2f(pattern->p[1], pattern->p[0]);
    /* Frequency is a band, not a distance: the winding names one of seven
     * equal slices of the range, so a fast wave cannot be swallowed by the
     * slow wedges merely because they sit closer to the centre. */
    float band = (omega - SM_OMEGA_LO) / ((SM_OMEGA_HI - SM_OMEGA_LO) / (float)ANCHOR_COUNT);
    /* Fair share: a wedge that has taken far more than its seventh of the
     * waves has to be a much better match to take the next one. This is what
     * keeps the inner wedges from absorbing everything before the outer ones
     * can resonate - and it fades as the counts even out. */
    float total = 0.0f, mean;
    for (i = 0; i < ANCHOR_COUNT; i++) total += (float)b->field.anchors[i].captured;
    mean = total / (float)ANCHOR_COUNT + 1.0f;
    for (i = 0; i < ANCHOR_COUNT; i++) {
        sm_faculty_anchor *a = &b->field.anchors[i];
        float th_a = atan2f(a->pos.p[1], a->pos.p[0]);
        float freq = expf(-fabsf(band - (float)i) / 1.15f);
        float ang = 0.5f + 0.5f * cosf(th - th_a);
        float geo = expf(-sm_dist(pattern, &a->pos) / (sm_anchor_orbit[i] * 0.55f + 0.16f));
        /* Parity is 1.0, a starved wedge is worth about twice a fair match and
         * a leader about two fifths of one. The wave still has to match the
         * band to be taken: fairness reorders the wedges, it does not invent
         * resonance where there is none. */
        float share = 2.0f / (1.0f + ((float)a->captured + 1.0f) / mean);
        float r = (0.45f * freq + 0.25f * ang + 0.30f * geo) * (0.40f + 0.60f * share);
        if (r > best) {
            second = best;
            best = r;
            bi = i;
        } else if (r > second) {
            second = r;
        }
    }
    b->field.resonance_events++;
    b->field.last_omega = omega;
    b->field.last_resonance = best;
    if (bi < 0 || best < 0.34f) {
        b->field.uncaptured++;
        b->field.last_capture = -1;
        return -1;
    }
    {
        sm_faculty_anchor *a = &b->field.anchors[bi];
        float clash = (second > 0.0f && second > 0.80f * best) ? 0.55f : 1.0f;
        a->captured++;
        a->phase += 0.35f * a->omega_base;
        if (a->phase > 6.2831853f) a->phase -= 6.2831853f;
        /* Clarity is how cleanly the wedge hears: a wave that lands inside it
         * and does not also light up a rival keeps it clear. */
        a->clarity = 0.94f * a->clarity + 0.06f * (best * clash);
        if (a->clarity > 1.0f) a->clarity = 1.0f;
        /* The pattern leans toward the faculty that took it, never into it:
         * a few percent, so the root stays where it is. */
        for (d = 0; d < SM_DIM; d++)
            b->pattern[d] += 0.03f * best * (a->pos.p[d] - b->pattern[d]);
        sm_project((sm_point *)(void *)b->pattern);
        b->field.captures++;
        b->field.last_capture = bi;
    }
    return bi;
}

int sm_superpose(sm_brain *b, const int *ids, const int *neg, int n) {
    int d, i, k, best = 0, n_branches;
    float wsum = 0.0f;
    float best_fe = 1e9f;
    float distinct = 0.0f;
    uint32_t seen[SM_MAX_TRACE_IDS];
    int n_seen = 0;
    float valence_h = 0.5f;
    sm_point pat;

    memset(b->pattern, 0, sizeof(b->pattern));
    for (i = 0; i < n; i++) {
        int id = ids[i];
        float w;
        int dup = 0;
        if (id < 0 || id >= (int)b->meta.lex_count) continue;
        w = b->lex[id].amp * (1.0f + 0.25f * fabsf(b->lex[id].valence));
        if (neg && neg[i]) w *= 0.55f;
        wsum += w;
        for (d = 0; d < SM_DIM; d++) b->pattern[d] += w * b->lex[id].pos.p[d];
        for (k = 0; k < n_seen; k++)
            if (seen[k] == (uint32_t)id) dup = 1;
        if (!dup && n_seen < (int)(sizeof(seen) / sizeof(seen[0]))) seen[n_seen++] = (uint32_t)id;
    }
    if (wsum > 1e-6f)
        for (d = 0; d < SM_DIM; d++) b->pattern[d] /= wsum;
    memcpy(pat.p, b->pattern, sizeof(pat.p));

    /* Couple the wave to the one faculty whose band it falls in. The anchor
     * it takes leans the pattern a few percent toward that wedge, so a thought
     * that belongs to insight is held in insight rather than smeared over
     * every faculty at once. */
    {
        sm_cphase wave[SM_DIM];
        float omega;
        anchor_incoming_wave(b, ids, n, wave);
        omega = sm_anchor_wave_omega(wave);
        sm_anchor_couple(b, &pat, omega);
        memcpy(pat.p, b->pattern, sizeof(pat.p));
    }

    distinct = (float)n_seen;

    /* Valence harmony: how the concept tree sits with the value basins. */
    {
        float pos = 0.0f, ngt = 0.0f;
        for (i = 0; i < n; i++) {
            int id = ids[i];
            float v, f = (neg && neg[i]) ? 0.25f : 1.0f;
            if (id < 0 || id >= (int)b->meta.lex_count) continue;
            v = b->lex[id].valence;
            if (v > 0.0f) pos += v * f;
            else if (v < 0.0f) ngt += -v * f;
        }
        if (pos + ngt > 1e-6f) valence_h = 0.5f + 0.5f * (pos - ngt) / (pos + ngt);
    }

    /* Branch scratch lives outside the arena: it is rebuilt from scratch on
     * every call, and keeping it out lets the width follow the RAM budget
     * without moving a single byte of a brain written by an older build. */
    if (!g_branches) g_branches = calloc(SM_MAX_BRANCHES, sizeof(sm_branch));
    if (!g_branches) return 0;
    n_branches = (int)sm_super_k(b);
    /* Each branch is an independent wave, so a wide workspace sweeps them on
     * every core it was given. Narrow workspaces stay serial: eight branches
     * on a phone do not pay for waking threads. Indices are private to the
     * body because a shared counter would race across workers. */
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (threads_for(b) > 1 && n_branches >= 16) \
    num_threads(threads_for(b))
#endif
    for (k = 0; k < n_branches; k++) {
        sm_branch *br = &g_branches[k];
        float mag = 0.0f, re = 0.0f, im = 0.0f;
        float focus_h;
        float complexity;
        float amp_norm;
        int ii, dd;
        memset(br, 0, sizeof(*br));
        br->used = 1;
        for (ii = 0; ii < n; ii++) {
            int id = ids[ii];
            float a, th;
            if (id < 0 || id >= (int)b->meta.lex_count) continue;
            a = b->lex[id].amp * (neg && neg[ii] ? 0.6f : 1.0f);
            th = b->lex[id].phase + 6.2831853f * (float)k / (float)n_branches;
            for (dd = 0; dd < SM_DIM; dd++) {
                float twist = 6.2831853f * (float)((dd * (k + 1)) % SM_DIM) / (float)SM_DIM;
                float ang = th + twist;
                br->wave[dd].re += a * cosf(ang);
                br->wave[dd].im += a * sinf(ang);
            }
            mag += a;
            if (ii < 8) br->trace[ii] = (uint32_t)id;
        }
        re = 0.0f;
        im = 0.0f;
        for (dd = 0; dd < SM_DIM; dd++) {
            re += br->wave[dd].re;
            im += br->wave[dd].im;
        }
        br->coherence = mag > 1e-6f ? sqrtf(re * re + im * im) / (mag * sqrtf((float)SM_DIM)) : 0.0f;
        if (br->coherence > 1.0f) br->coherence = 1.0f;
        br->amplitude = mag;

        /* Each branch attends through one value lens, cycling the 5 values. */
        focus_h = expf(-sm_dist(&pat, &b->values[k % SM_VALUES].basin));
        br->harmony = 0.70f * valence_h + 0.30f * (0.5f * focus_h + 0.5f * b->values[k % SM_VALUES].resonance);
        /* A branch whose own sweep matches the faculty that took the wave is
         * constructively interfered with: it costs less free energy, so the
         * collapse lands in the faculty this thought actually belongs to. */
        if (b->field.last_capture >= 0) {
            const sm_faculty_anchor *an = &b->field.anchors[b->field.last_capture];
            float branch_omega = 2.4f * (float)(k + 1) / 16.0f;
            float coup = expf(-fabsf(branch_omega - an->omega_base) / 0.42f) * an->pull;
            br->harmony += 0.12f * coup * an->clarity;
            if (br->harmony > 1.0f) br->harmony = 1.0f;
        }
        complexity = 0.008f * distinct + 0.004f * (float)k;
        amp_norm = mag / (mag + 2.0f);
        br->free_energy = 0.45f * (1.0f - br->harmony) + 0.30f * (1.0f - br->coherence) +
                          0.15f * complexity + 0.10f * (1.0f - amp_norm);
    }
    /* Collapse on the calmest branch. The reduction is serial so the winner is
     * the same however the sweep was scheduled. */
    for (k = 0; k < n_branches; k++) {
        if (g_branches[k].free_energy < best_fe) {
            best_fe = g_branches[k].free_energy;
            best = k;
        }
    }

    memcpy(b->collapsed, g_branches[best].wave, sizeof(b->collapsed));
    b->meta.branch_count = (uint32_t)n_branches;

    b->meta.harmony = 0.68f * valence_h + 0.32f * g_branches[best].harmony;
    b->meta.free_energy = best_fe;
    return best;
}

/* ------------------------------------------------------ elastic workspace */
/* The RAM slider is a speed and depth control, nothing else: a bigger
 * workspace widens the superposition, deepens consolidation and lets the hot
 * pages of the arena stay resident. There is no ceiling other than the host's
 * own memory, and no cap is written into the seed's mind. */
/* How many cores a workspace may use. A phone at the floor stays on one: the
 * overhead of waking threads would cost more than eight branches save. Width
 * is bought in half-gigabyte steps, capped by the machine and by 16 workers. */
static uint32_t ram_threads_for(uint64_t mb) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    uint64_t want;
    if (cpus < 1) cpus = 1;
    if (mb < SM_RAM_MLOCK_MB) return 1;
    want = mb / 512u;
    if (want > (uint64_t)cpus) want = (uint64_t)cpus;
    if (want < 1) want = 1;
    if (want > 16) want = 16;
    return (uint32_t)want;
}

static uint32_t g_omp_threads = 1;
static uint64_t g_omp_mb;
static uint64_t g_locked_bytes;
static int g_mlock_off;

static uint32_t threads_for(const sm_brain *b) {
    uint64_t mb = b->ram_budget_mb ? b->ram_budget_mb : SM_RAM_FLOOR_MB;
    if (mb != g_omp_mb) {
        g_omp_mb = mb;
        g_omp_threads = ram_threads_for(mb);
    }
    return g_omp_threads;
}

uint32_t sm_ram_threads(const sm_brain *b) { return threads_for(b); }
uint64_t sm_ram_locked_bytes(const sm_brain *b) { (void)b; return g_locked_bytes; }

void sm_set_ram_budget(sm_brain *b, uint64_t mb) {
    uint64_t extra;
    if (mb < SM_RAM_FLOOR_MB) mb = SM_RAM_FLOOR_MB;
    b->ram_budget_mb = mb;
    extra = mb - SM_RAM_FLOOR_MB;
    /* 8 branches at the floor, 23 at 2 GB, all 32 from ~3.2 GB upward. */
    b->super_k = (uint32_t)(SM_BRANCHES + extra / 128);
    if (b->super_k > SM_MAX_BRANCHES) b->super_k = SM_MAX_BRANCHES;
    /* 24 symbols a night at the floor, ~144 at 2 GB, all 320 from ~5.9 GB. */
    b->sleep_coins = (uint32_t)(SM_SLEEP_COINS_DEFAULT + extra / 16);
    if (b->sleep_coins > SM_SLEEP_COINS_MAX) b->sleep_coins = SM_SLEEP_COINS_MAX;
    b->sleep_grow = (uint32_t)(SM_SLEEP_GROW_DEFAULT + extra / 128);
    if (b->sleep_grow > 32) b->sleep_grow = 32;
    g_omp_mb = mb;
    g_omp_threads = ram_threads_for(mb);
#ifdef SM_OPENMP
    omp_set_num_threads((int)g_omp_threads);
#endif
}

/* Keep the hot working set of the arena in RAM: the header, the live part of
 * the lexicon, the neurons and the synapses actually in use. Empty capacity
 * stays demand-paged, so the resident set still tracks real use rather than
 * the arena's size. */
static void sm_pin_range(sm_brain *b, size_t off, size_t len) {
    long page = sysconf(_SC_PAGESIZE);
    size_t begin, end;
    if (page <= 0) page = 4096;
    if (!b->map_base || !len || off >= b->map_len) return;
    begin = off & ~(size_t)(page - 1);
    end = off + len;
    if (end > b->map_len) end = b->map_len;
    end = (end + (size_t)page - 1) & ~(size_t)(page - 1);
    if (end <= begin) return;
    if (madvise((char *)b->map_base + begin, end - begin, MADV_WILLNEED) == 0) {
        b->ram_pinned_bytes += (uint64_t)(end - begin);
        b->hot_pins++;
    }
    /* A wide workspace also locks what it touches. mlock needs a privilege the
     * phone and container builds do not have, so a single refusal switches the
     * whole seed back to advice and the night goes on. */
    if (b->ram_budget_mb >= SM_RAM_MLOCK_MB && !g_mlock_off) {
        if (mlock((char *)b->map_base + begin, end - begin) == 0)
            g_locked_bytes += (uint64_t)(end - begin);
        else
            g_mlock_off = 1;
    }
}

void sm_brain_pin_hot(sm_brain *b) {
    b->ram_pinned_bytes = 0;
    g_locked_bytes = 0;
    sm_pin_range(b, offsetof(sm_brain, meta), sizeof(sm_meta));
    sm_pin_range(b, offsetof(sm_brain, lex), (size_t)b->meta.lex_count * sizeof(sm_lexeme));
    sm_pin_range(b, offsetof(sm_brain, neurons), (size_t)b->meta.n_neurons * sizeof(sm_neuron));
    sm_pin_range(b, offsetof(sm_brain, syn), (size_t)b->meta.n_synapses * sizeof(sm_synapse));
    sm_pin_range(b, offsetof(sm_brain, rules), (size_t)b->meta.rule_count * sizeof(sm_rule));
}

/* ---------------------------------------------------------- liquid flow */
int sm_liquid_run(sm_brain *b, float *free_energy_out) {
    float delta[SM_MAX_NEURONS];
    int tick;
    int spikes = 0;
    uint32_t i, j;
    int converged = 0;

    b->n_active = 0;
    for (i = 0; i < b->meta.n_neurons; i++) {
        if (b->neurons[i].active) b->active[b->n_active++] = i;
    }
    for (i = 0; i < b->meta.n_neurons; i++) {
        if (fabsf(b->neurons[i].v) > 0.05f) {
            b->neurons[i].active = 1;
        }
    }
    b->n_active = 0;
    for (i = 0; i < b->meta.n_neurons; i++)
        if (b->neurons[i].active) b->active[b->n_active++] = i;

    for (tick = 0; tick < SM_MAX_TICKS; tick++) {
        float maxchange = 0.0f;
        uint32_t scan = b->n_active;
        int spiked_this_tick = 0;
        memset(delta, 0, sizeof(float) * b->meta.n_neurons);
        for (j = 0; j < b->meta.n_synapses; j++) {
            sm_synapse *s = &b->syn[j];
            sm_neuron *src;
            float drive;
            if (s->src >= b->meta.n_neurons || s->dst >= b->meta.n_neurons) continue;
            src = &b->neurons[s->src];
            if (!src->active) continue;
            drive = tanhf(src->v) * cosf(src->phase - s->phase);
            delta[s->dst] += s->w * drive;
        }
        for (i = 0; i < scan; i++) {
            uint32_t idx = b->active[i];
            sm_neuron *nr = &b->neurons[idx];
            float old = nr->v;
            float nv;
            nr->phase += 0.11f + 0.02f * (float)(idx % 7);
            nv = nr->v + SM_DT * (-nr->leak * nr->v + nr->gain * delta[idx]) - 0.10f * nr->adapt;
            nr->adapt *= 0.96f;
            if (nv > nr->threshold) {
                nv = 0.08f;
                nr->adapt += 0.32f;
                nr->spikes++;
                spikes++;
                spiked_this_tick = 1;
                /* Event-driven: a spike occasionally recruits one neighbour. */
                if (sm_rand01(&b->meta.rng) < 0.45f) {
                    uint32_t nb = (idx + 1u) % b->meta.n_neurons;
                    if (!b->neurons[nb].active && b->n_active < SM_MAX_NEURONS) {
                        b->neurons[nb].active = 1;
                        b->active[b->n_active++] = nb;
                    }
                }
            }
            if (fabsf(nv - old) > maxchange) maxchange = fabsf(nv - old);
            nr->v = nv;
            if (fabsf(nr->v) < 0.02f && nr->adapt < 0.03f) nr->active = 0;
        }
        /* Equilibrium is reached when the spike cascade dies out; the slow
         * sub-threshold relaxation afterwards carries no further computation. */
        if (!spiked_this_tick && (maxchange < SM_EPS || tick >= 1)) {
            converged = 1;
            tick++;
            break;
        }
    }
    if (!converged) tick = SM_MAX_TICKS;
    b->meta.last_ticks = (uint32_t)tick;
    b->meta.last_spikes = (uint32_t)spikes;
    b->meta.n_active = b->n_active;
    b->meta.temp = 0.20f + 0.6f * (float)spikes / (float)(b->meta.n_neurons + 1);
    if (free_energy_out) *free_energy_out = b->meta.free_energy;
    return tick;
}

/* Push the collapsed concept wave into the liquid pool. Only touched neurons
 * wake up, so silence costs nothing. */
static void sm_inject(sm_brain *b, const int *ids, int n) {
    int i, d;
    for (i = 0; i < n; i++) {
        uint32_t idx;
        sm_neuron *nr;
        int id = ids[i];
        if (id < 0 || id >= (int)b->meta.lex_count) continue;
        idx = (uint32_t)((uint32_t)id * 2654435761u) % b->meta.n_neurons;
        nr = &b->neurons[idx];
        nr->v += 0.55f + 0.45f * b->lex[id].amp;
        nr->phase = b->lex[id].phase;
        nr->active = 1;
    }
    for (d = 0; d < SM_DIM; d++) {
        uint32_t idx = (uint32_t)d % b->meta.n_neurons;
        sm_neuron *nr = &b->neurons[idx];
        float a = sqrtf(b->collapsed[d].re * b->collapsed[d].re +
                        b->collapsed[d].im * b->collapsed[d].im);
        if (a < 0.15f) continue;
        nr->v += 0.35f * tanhf(a);
        nr->active = 1;
    }
    b->n_active = 0;
    for (i = 0; i < (int)b->meta.n_neurons; i++)
        if (b->neurons[i].active && b->n_active < SM_MAX_NEURONS) b->active[b->n_active++] = (uint32_t)i;
}

/* -------------------------------------------------------------- judgment */
/* Set while the caretaker feeds the seed from its own nursery. Nurture is a
 * protected curriculum: the seed reads what it is given and still feels the
 * passage's dissonance in its values, but it is not asked to refuse its own
 * food before it has learned to tell food from poison. */
static int sm_feed_trusted = 0;
/* Set while the seed is reading rather than talking, so the decoder is not
 * asked to answer a page it was only meant to learn from. */
static int sm_suppress_reply = 0;

int sm_judge(sm_brain *b, float fe, float harmony) {
    float fe_limit = 0.62f + 0.20f * (1.0f - b->meta.scaffolding);
    if (sm_feed_trusted && b->meta.stage <= SM_STAGE_ACADEMY) return 1;
    /* A cerebellum that has watched its own actions miss is warier of the next
     * one; one that has watched them land is bolder. The bias is learned from
     * outcomes and is exactly zero before the first one arrives. */
    if (b->cerebellum.organs)
        fe_limit -= 0.10f * (b->cerebellum.organ_err - 0.25f);
    if (b->meta.stage == SM_STAGE_WOMB)
        return (harmony >= 0.26f && fe < 0.88f) ? 1 : 0;
    if (harmony < 0.22f) return 0;
    if (fe > fe_limit) return 0;
    return 1;
}

static void sm_update_values(sm_brain *b, int accepted, float harmony) {
    int k;
    sm_point pat;
    memcpy(pat.p, b->pattern, sizeof(pat.p));
    for (k = 0; k < SM_VALUES; k++) {
        float r = expf(-sm_dist(&pat, &b->values[k].basin));
        b->values[k].resonance = 0.92f * b->values[k].resonance + 0.08f * r;
        if (accepted) {
            b->values[k].strength += 0.006f * (harmony - 0.35f);
            if (b->values[k].strength < 0.4f) b->values[k].strength = 0.4f;
            if (b->values[k].strength > 2.0f) b->values[k].strength = 2.0f;
        }
    }
    if (!accepted) {
        sm_value *v = &b->values[SM_VALUES - 1];
        v->strength += 0.02f;
        if (v->strength > 2.5f) v->strength = 2.5f;
    }
    b->meta.value_stability = 0.6f * b->meta.value_stability + 0.4f * harmony;
    sm_anchor_identity_refresh(b);
}

/* ------------------------------------------------------------ causal rules */
static int sm_rule_find(const sm_brain *b, uint32_t cause, uint32_t effect) {
    uint32_t i;
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++)
        if (b->rules[i].alive && b->rules[i].cause == cause && b->rules[i].effect == effect)
            return (int)i;
    return -1;
}

/* ------------------------------------------- the dormant archive -------- */
/* What an old belief feels like against the values the seed holds *now*. The
 * number is computed from the present: how the memory's coordinates sit with
 * each value basin, how calm the seed currently is, and how much free energy
 * the thought still carries. Nothing is scripted; a seed that has grown away
 * from a memory feels the distance, and a seed that has grown toward one feels
 * the pull. */
float sm_nostalgia(sm_brain *b, const sm_dormant_node *n) {
    float res = 0.0f, feel, val;
    int k;
    if (!n) return 0.0f;
    for (k = 0; k < SM_VALUES; k++) {
        float r = expf(-sm_dist(&n->pos, &b->values[k].basin) * 3.0f);
        res += r * (0.5f + 0.5f * b->values[k].strength);
    }
    res /= (float)SM_VALUES;
    feel = 0.55f * res + 0.25f * b->meta.harmony + 0.20f * (1.0f - b->meta.free_energy);
    val = 2.0f * feel - 1.0f;
    if (val < -1.0f) val = -1.0f;
    if (val > 1.0f) val = 1.0f;
    return val;
}

/* A dormant memory surfacing: the pattern leans toward where it lies, the
 * effect glyph comes back into focus, and the seed feels the valence. */
static float dormant_resurface(sm_brain *b, int slot, const sm_dormant_node *n) {
    float val = sm_nostalgia(b, n);
    int d;
    b->field.nostalgia_waves++;
    b->field.nostalgia_valence = val;
    b->field.nostalgia_warmth = 0.90f * b->field.nostalgia_warmth + 0.10f * val;
    for (d = 0; d < SM_DIM; d++)
        b->pattern[d] += 0.06f * (n->pos.p[d] - b->pattern[d]);
    sm_project((sm_point *)(void *)b->pattern);
    if (n->effect < b->meta.lex_count && b->n_focus < 8)
        b->focus[b->n_focus++] = n->effect;
    sm_bridge_fire(b, ANCHOR_INSIGHT, SM_BRIDGE_BOTH, 0.02f + 0.06f * fabsf(val));
    sm_cortex_dormant_touch((sm_cortex *)b->cortex, slot, val);
    return val;
}

float sm_dormant_probe(sm_brain *b, const sm_point *p, float radius) {
    sm_dormant_node n;
    int slot;
    if (!b->cortex || !sm_cortex_awake((sm_cortex *)b->cortex) || !p) return 0.0f;
    slot = sm_cortex_dormant_probe((sm_cortex *)b->cortex, p, radius, &n);
    if (slot < 0) return 0.0f;
    return dormant_resurface(b, slot, &n);
}

float sm_dormant_dig(sm_brain *b) {
    sm_dormant_node n;
    int slot;
    uint64_t rng;
    if (!b->cortex || !sm_cortex_awake((sm_cortex *)b->cortex)) return 0.0f;
    rng = b->meta.rng ^ ((uint64_t)b->meta.ticks * 0xD1B54A32D192ED03ull);
    slot = sm_cortex_dormant_dig((sm_cortex *)b->cortex, (uint32_t)(rng >> 32), &n);
    if (slot < 0) return 0.0f;
    return dormant_resurface(b, slot, &n);
}

/* Set a superseded rule down in the deep stratum. The active table loses it -
 * the bandwidth it held is freed - but nothing about it is lost: its stage,
 * the tick it was formed on, what believing it cost, and its coordinates all
 * go with it, and the insight wedge keeps a structural mark of the letting go. */
int sm_dormant_archive(sm_brain *b, const sm_rule *r, float fe) {
    sm_dormant_node n;
    sm_cortex *cx = (sm_cortex *)b->cortex;
    float wsum, w;
    int d;
    if (!r || !cx || !sm_cortex_awake(cx)) return 0;
    if (r->cause >= b->meta.lex_count || r->effect >= b->meta.lex_count) return 0;
    memset(&n, 0, sizeof(n));
    n.hash = sm_hash64((const char *)&r->cause, sizeof(r->cause)) ^
             (sm_hash64((const char *)&r->effect, sizeof(r->effect)) << 1);
    n.cause = r->cause;
    n.effect = r->effect;
    n.stage = b->meta.stage;
    n.tick = (uint32_t)b->meta.ticks;
    n.prediction_error = fe < 0.0f ? 0.0f : fe;
    n.depth = 0.25f + 0.5f * (1.0f - r->strength);
    n.clarity = 0.50f + 0.50f * r->strength;
    /* Where the pair used to live: halfway between the two glyphs it joined. */
    wsum = 0.0f;
    for (d = 0; d < SM_DIM; d++) {
        n.pos.p[d] = 0.5f * (b->lex[r->cause].pos.p[d] + b->lex[r->effect].pos.p[d]);
        wsum += n.pos.p[d] * n.pos.p[d];
    }
    w = sqrtf(wsum);
    if (w > 0.90f)
        for (d = 0; d < SM_DIM; d++) n.pos.p[d] *= 0.90f / w;
    if (sm_cortex_dormant_store(cx, &n) < 0) return 0;
    b->field.dormant_archived++;
    b->field.last_dormant_stage = (int32_t)b->meta.stage;
    snprintf(b->field.last_dormant, sizeof(b->field.last_dormant), "%s -> %s",
             b->lex[r->cause].glyph, b->lex[r->effect].glyph);
    /* The letting-go is structural: it etches insight rather than merely
     * passing through it, so the seed's understanding carries the scar of
     * every belief it has replaced. */
    b->field.insight_etches++;
    sm_bridge_fire(b, ANCHOR_INSIGHT, SM_BRIDGE_CORTEX,
                   0.10f + 0.12f * (1.0f - n.prediction_error));
    return 1;
}

/* A stronger rule with the same cause displaces the weaker ones: the newer,
 * lower-free-energy explanation wins the active table and the older one is
 * carried down rather than deleted. */
static void sm_rule_supersede(sm_brain *b, const sm_rule *winner) {
    uint32_t i;
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
        sm_rule *r = &b->rules[i];
        if (!r->alive || r->coined || r == winner) continue;
        if (r->cause != winner->cause || r->effect == winner->effect) continue;
        if (r->support >= winner->support) continue;
        if (winner->strength <= r->strength) continue;
        {
            sm_rule old = *r;
            float fe = 1.0f - old.strength;
            int k;
            r->alive = 0;
            /* Only the dead tail of the table shrinks: a hole in the middle
             * must never hide a live rule that sits after it. */
            while (b->meta.rule_count > 0 && !b->rules[b->meta.rule_count - 1].alive)
                b->meta.rule_count--;
            /* It is no longer part of what the seed is thinking with. */
            for (k = 0; k < (int)b->n_focus; k++)
                if (b->focus[k] == old.effect) {
                    b->focus[k] = b->focus[--b->n_focus];
                    break;
                }
            sm_dormant_archive(b, &old, fe);
        }
    }
}

static int sm_stopword(const char *w) {
    static const char *const stop[] = {
        "the", "a", "an", "and", "or", "to", "of", "in", "is", "it", "we", "i", "you",
        "they", "that", "this", "for", "with", "on", "at", "be", "are", "was", "were",
        "not", "no", "my", "me", "us", "them", "there", "who", "do", "does", "did", "so",
        "but", "if", "then", "than", "as", "by", "from", "have", "has", "had", "can",
        "will", "would", "could", "should", "its", "our", "your", "their", "he", "she",
        "what", "why", "how", "when", "where", "who", "which", "whose", "whom",
        "his", "her", "him", "hers", "mine", "ours", "yours", "itself", "himself",
        "herself", "themselves", "anyone", "everyone", "someone", "something",
        "anything", "everything", "nothing", "each", "other", "another", "some",
        "any", "all", "more", "most", "very", "just", "also", "only", "into", "over",
        "under", "about", "after", "before", "again", "still", "then", "now", "here",
        "there", "been", "being", "because", "while", "much", "many", "own", "same"};
    size_t i;
    if (strlen(w) < 3) return 1;
    for (i = 0; i < sizeof(stop) / sizeof(stop[0]); i++)
        if (strcmp(w, stop[i]) == 0) return 1;
    return 0;
}

/* A rule is a weight with a meaning. Every time one is observed the folded
 * table learns it too: the concept, the role the word's shape suggests, the
 * relation and the strength. That is what lets the seed read a thought back
 * out of its own weights instead of re-deriving it. */
static void sm_rules_fold(sm_brain *b, uint32_t cause, uint32_t effect, float strength) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    if (!f || !cause || !effect || cause >= b->meta.lex_count || effect >= b->meta.lex_count)
        return;
    /* A rule is co-occurrence; a folded link is a claim. Only words that can
     * carry a claim become one, and only once the co-occurrence has repeated:
     * one sentence is not evidence. "write -> double" and "back -> 125" are
     * two words that stood near each other once, not a law. */
    if (!sm_fold_claimant(b->lex[cause].gloss) ||
        !sm_fold_claimant(b->lex[effect].gloss))
        return;
    if (strength < SM_FOLD_CLAIM_SUPPORT) return;
    sm_fold_touch(f, cause, sm_role_from_cues(b->lex[cause].gloss, NULL, NULL), SM_REL_CAUSES,
                  effect, strength);
    sm_fold_vote(f, effect, sm_role_from_cues(b->lex[effect].gloss, NULL, NULL), strength);
}

/* Read the relations a sentence states, not just the words it uses. The cue
 * between two content words names the relation they stand in: "is" makes a
 * kind, "requires" a precondition, "causes" an effect, "becomes" a change.
 * This is what fills the folded weights with structure rather than mere
 * co-occurrence. */
static void sm_fold_read(sm_brain *b, const int *ids, int n) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    int i;
    if (!f) return;
    for (i = 1; i + 1 < n; i++) {
        const char *cue = b->lex[ids[i]].gloss;
        uint32_t rel = sm_rel_from_cue(cue);
        int l = -1, r = -1, k;
        if (!rel) continue;
        for (k = i - 1; k >= 0 && k >= i - 3; k--)
            if (ids[k] > 0 && sm_fold_claimant(b->lex[ids[k]].gloss)) {
                l = k;
                break;
            }
        for (k = i + 1; k < n && k <= i + 3; k++)
            if (ids[k] > 0 && sm_fold_claimant(b->lex[ids[k]].gloss)) {
                r = k;
                break;
            }
        if (l < 0 || r < 0) continue;
        /* A link that ends on a number ("back -> 125") records a page's
         * arithmetic, not a fact, and the nearest word being a verb means the
         * cue joined two actions ("write is double"). Both are refused here,
         * before anything reaches the weights. */
        if (!sm_fold_claimant(b->lex[ids[r]].gloss)) continue;
        /* "a cache is a kind of memory": the kind is what follows "of", not
         * the word "kind" itself. */
        if (rel == SM_REL_IS_A && (!strcmp(b->lex[ids[r]].gloss, "kind") ||
                                   !strcmp(b->lex[ids[r]].gloss, "type") ||
                                   !strcmp(b->lex[ids[r]].gloss, "sort"))) {
            for (k = r + 1; k < n && k <= r + 2; k++)
                if (ids[k] > 0 && sm_fold_claimant(b->lex[ids[k]].gloss)) {
                    r = k;
                    break;
                }
            if (!sm_fold_claimant(b->lex[ids[r]].gloss)) continue;
        }
        /* "because" and "since" introduce the cause, so the clause after them
         * acts on the clause before. */
        if (!strcmp(cue, "because") || !strcmp(cue, "since")) {
            sm_fold_touch(f, (uint32_t)ids[r],
                          sm_role_from_cues(b->lex[ids[r]].gloss, NULL, NULL), SM_REL_CAUSES,
                          (uint32_t)ids[l], 0.7f);
            continue;
        }
        sm_fold_touch(f, (uint32_t)ids[l], sm_role_from_cues(b->lex[ids[l]].gloss, NULL, NULL),
                      rel, (uint32_t)ids[r], 0.7f);
    }
}

static int sm_in_set(const char *w, const char *const *set, size_t n);

/* Inflection should not decide whether a word is a verb: "writes" is "write".
 * Two words match when their stems do, so a request phrased either way is
 * recognised. */
static size_t sm_stem_len(const char *w) {
    size_t n = strlen(w);
    if (n > 5 && !strcmp(w + n - 3, "ing")) n -= 3;
    else if (n > 4 && !strcmp(w + n - 2, "ed")) n -= 2;
    else if (n > 4 && !strcmp(w + n - 2, "es")) n -= 2;
    else if (n > 3 && w[n - 1] == 's') n -= 1;
    if (n > 3 && w[n - 1] == 'e') n -= 1;
    return n;
}

static int sm_stem_same(const char *a, const char *b) {
    size_t na = sm_stem_len(a), nb = sm_stem_len(b);
    return na == nb && na > 1 && !strncmp(a, b, na);
}

static int sm_word_in_set(const char *w, const char *const *set, size_t n) {
    size_t i;
    for (i = 0; i < n; i++)
        if (sm_stem_same(w, set[i])) return 1;
    return 0;
}
/* A correction is a claim being taken back. These are the words a caregiver
 * uses when the seed has got something wrong; they have to reach the weight
 * that made the mistake, not stop at the conversation log. */
static int sm_is_correction(char words[][32], int nw) {
    static const char *const strong[] = {"wrong", "false", "incorrect", "untrue",
                                         "mistaken", "nonsense", "retract",
                                         "forget", "drop"};
    int i;
    for (i = 0; i < nw; i++) {
        if (sm_in_set(words[i], strong, sizeof(strong) / sizeof(strong[0]))) return 1;
        if (!strcmp(words[i], "not") && i + 1 < nw &&
            (!strcmp(words[i + 1], "true") || !strcmp(words[i + 1], "right") ||
             !strcmp(words[i + 1], "a") || !strcmp(words[i + 1], "the") ||
             !strcmp(words[i + 1], "so")))
            return 1;
        if (!strcmp(words[i], "no") && i + 1 < nw &&
            (!strcmp(words[i + 1], "that") || !strcmp(words[i + 1], "its") ||
             !strcmp(words[i + 1], "it")))
            return 1;
    }
    return 0;
}

/* Take the claim back. Every link between two content words of the correction
 * is the link the caregiver is naming, so it goes; the concepts keep the rest
 * of what they know. The rule table is corrected too: a rule that carried the
 * wrong claim must not be offered again as the seed's own knowledge. */
static void sm_apply_correction(sm_brain *b, const int *ids, int n) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    int i, j, named = 0;
    if (!f) return;
    for (i = 0; i < n; i++) {
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        if (sm_stopword(b->lex[ids[i]].gloss) || sm_fold_glue(b->lex[ids[i]].gloss)) continue;
        for (j = 0; j < n; j++) {
            if (j == i || ids[j] <= 0 || ids[j] >= (int)b->meta.lex_count) continue;
            if (sm_stopword(b->lex[ids[j]].gloss) || sm_fold_glue(b->lex[ids[j]].gloss))
                continue;
            sm_fold_correct(f, (uint32_t)ids[i], (uint32_t)ids[j], 0.9f);
            named++;
        }
        /* "That's wrong" names no object: the strongest link is the claim. */
        if (!named) sm_fold_correct(f, (uint32_t)ids[i], 0, 0.5f);
    }
    for (i = 0; i < (int)b->meta.rule_count; i++) {
        sm_rule *r = &b->rules[i];
        int hit = 0;
        if (!r->alive) continue;
        for (j = 0; j < n; j++)
            if (ids[j] > 0 && (ids[j] == (int)r->cause || ids[j] == (int)r->effect)) hit = 1;
        if (!hit) continue;
        r->strength *= 0.35f;
        r->support = r->support > 1 ? r->support / 2 : 0;
        if (r->strength < 0.12f || !r->support) r->alive = 0;
    }
}

static void sm_rules_observe(sm_brain *b, const int *ids, int n) {
    int i, j;
    for (i = 0; i < n; i++) {
        int a = ids[i];
        if (a <= 0 || a >= (int)b->meta.lex_count) continue;
        for (j = i + 1; j < n && j <= i + 6; j++) {
            int c = ids[j];
            int idx;
            if (c <= 0 || c >= (int)b->meta.lex_count || c == a) continue;
            if (b->lex[a].valence == 0.0f && b->lex[c].valence == 0.0f) continue;
            if (sm_stopword(b->lex[a].gloss) || sm_stopword(b->lex[c].gloss)) continue;
            idx = sm_rule_find(b, (uint32_t)a, (uint32_t)c);
            if (idx >= 0) {
                b->rules[idx].support++;
                b->rules[idx].strength = 1.0f - 1.0f / (float)(b->rules[idx].support + 1);
                sm_rules_fold(b, (uint32_t)a, (uint32_t)c, b->rules[idx].strength);
                /* New evidence for one explanation of a cause retires the
                 * weaker explanations of the same cause. */
                if (b->rules[idx].support > 1) sm_rule_supersede(b, &b->rules[idx]);
            } else {
                uint32_t slot = b->meta.rule_count;
                sm_rule *r;
                if (slot >= SM_MAX_RULES) {
                    /* recycle the weakest rule instead of refusing to learn */
                    uint32_t k;
                    slot = 0;
                    for (k = 1; k < SM_MAX_RULES; k++)
                        if (b->rules[k].support < b->rules[slot].support) slot = k;
                    b->meta.rules_recycled++;
                }
                r = &b->rules[slot];
                r->id = slot;
                r->cause = (uint32_t)a;
                r->effect = (uint32_t)c;
                r->support = 1;
                r->strength = 0.5f;
                r->alive = 1;
                r->coined = 0;
                if (slot == b->meta.rule_count) b->meta.rule_count++;
                sm_rules_fold(b, (uint32_t)a, (uint32_t)c, 0.5f);
                sm_grow_params(b, 96 + b->meta.params / 140000);
                /* A cause named for the first time is an insight, and the
                 * deduction that produced it is cortex work. */
                sm_anchor_route(b, ANCHOR_INSIGHT, 0.03f);
            }
        }
    }
}

static void sm_episode_record(sm_brain *b, const int *ids, int n, float fe, float harmony) {
    uint32_t slot = b->meta.episode_count % SM_MAX_EPISODES;
    sm_episode *e = &b->episodes[slot];
    int i;
    memset(e, 0, sizeof(*e));
    e->hash = sm_hash64((const char *)ids, (size_t)n * sizeof(int));
    e->tick = (uint32_t)b->meta.ticks;
    e->surprise = fe;
    e->valence = harmony;
    for (i = 0; i < n && i < 4; i++) e->lex[i] = (uint32_t)ids[i];
    /* What the seed chose to attend to is worth more at night than what merely
     * passed in front of it. The salience is the foreground score the world
     * gave this passage; the anchor is the faculty the wave went to. */
    {
        float sal = b->field.pending_salience;
        if (sal < 0.0f) sal = 0.0f;
        if (sal > 1.0f) sal = 1.0f;
        b->episode_salience[slot] = (uint8_t)(sal * 255.0f);
    }
    b->episode_anchor[slot] = (uint8_t)(b->field.last_capture >= 0 ? b->field.last_capture : 0);
    b->field.pending_salience = 0.5f;
    b->meta.episode_count++;
}

void sm_grow_params(sm_brain *b, uint64_t delta) {
    b->meta.params += delta;
    sm_update_stage(b);
}

void sm_update_stage(sm_brain *b) {
    uint64_t x = b->meta.x_params, y = sm_y_params(b), xy = b->meta.xy_params;
    uint64_t p = b->meta.params;
    float scaf;
    uint32_t prev = b->proprio.prev_stage;

    if (p >= xy) {
        b->meta.stage = SM_STAGE_GRADUATED;
    } else if (p >= y) {
        b->meta.stage = SM_STAGE_ACADEMY;
    } else if (p >= x) {
        b->meta.stage = SM_STAGE_CHILD;
    } else {
        b->meta.stage = SM_STAGE_WOMB;
    }
    /* One continuous curve: full shelter in the womb, half-way shelter at
     * academy entry, nothing at graduation. Never a step. */
    if (b->meta.stage == SM_STAGE_WOMB) {
        scaf = 1.0f;
    } else if (b->meta.stage == SM_STAGE_CHILD) {
        scaf = 1.0f - 0.5f * (float)((double)(p - x) / (double)(y > x ? y - x : 1));
    } else if (b->meta.stage == SM_STAGE_ACADEMY) {
        scaf = 0.5f * (1.0f - (float)((double)(p - y) / (double)(xy > y ? xy - y : 1)));
    } else {
        scaf = 0.0f;
    }
    if (scaf < 0.0f) scaf = 0.0f;
    if (scaf > 1.0f) scaf = 1.0f;
    b->meta.scaffolding = scaf;

    if (prev != 0xFFFFFFFFu && b->meta.stage > prev) {
        b->proprio.pending_threshold = 1;
        b->stage_epoch++;
        /* Infantile amnesia clears at womb exit: the raw log of infancy goes,
         * the implicit core (glyphs, rules, values, branches) stays. */
        if (prev == SM_STAGE_WOMB && b->meta.stage > SM_STAGE_WOMB) {
            memset(b->episodes, 0, sizeof(b->episodes));
            memset(b->history, 0, sizeof(b->history));
            b->meta.episode_count = 0;
            b->meta.amnesia_cycles++;
            /* The log of infancy dissolves; the trunk does not. Grounding,
             * sensory and agency are re-etched from the heart map's own copy,
             * so the primary branch survives with every bit of depth, pull and
             * capture radius it had earned before the door opened. */
            sm_trunk_preserve(b);
        }
    }
    b->proprio.prev_stage = b->meta.stage;
    /* Every milestone crossed leaves a debt to be digested, whether or not a
     * night was due: the seed earned a new capacity and must absorb it. */
    sm_debt_mark_milestones(b);
    /* The cortex organ is part of the mind from the first word: it opens with
     * the brain and grows with it. */
    if (b->cortex_path[0]) {
        if (!b->cortex)
            b->cortex = sm_cortex_open(b->cortex_path, b->meta.seed,
                                       b->cortex_max ? b->cortex_max : (10ull * 1000000000ull), 1);
        if (b->cortex && !sm_cortex_awake((sm_cortex *)b->cortex)) {
            if (sm_cortex_activate((sm_cortex *)b->cortex) == 0) b->meta.cortex_awake = 1;
        }
        if (b->cortex && b->cortex_max)
            sm_cortex_set_max((sm_cortex *)b->cortex, b->cortex_max);
    }
}

static float social_clamp(float v) {
    return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
}

/* A point in the Poincaré ball: radius carries arousal, direction comes from
 * the Mentalese symbol this perception coined. */
static void social_point(float arousal, uint64_t salt, sm_point *out) {
    float r, n;
    int i;
    sm_point_from_hash(salt, out);
    n = sm_norm(out);
    if (n < 1e-6f) return;
    r = 0.18f + 0.72f * social_clamp(arousal);
    for (i = 0; i < SM_DIM; i++) out->p[i] *= r / n;
    sm_project(out);
}

/* The seed's own judgement of the room, as one continuous number.
 *
 * Inputs, all floats: the free energy of the last Mentalese perception (what
 * was said and how it fit its values), the tension it hears in the voice, the
 * pressure of an unrecognised face, the resonance of the companion's bonded
 * voice or face, its trust in the bond, and the strength of its own empathy
 * and non-harm basins. There is no mode, no keyword and no branch on a phrase:
 * restraint is the free energy of the scene, squashed through a logistic and
 * pulled down by recognition. */
void sm_social_update(sm_brain *b) {
    sm_proprio *p = &b->proprio;
    const sm_audio *a = &b->audio;
    const sm_vision *v = &b->vision;
    float bond_recent, resonance, pressure, tension, trust, care, talk, fe, geo, r;
    sm_point voice;
    uint64_t salt;

    bond_recent = (a->bond_heard_frame && a->frames - a->bond_heard_frame <= 8) ? 1.0f : 0.0f;
    resonance = bond_recent * social_clamp(a->match);
    if (v->recognized && v->presence > 0.20f)
        resonance = fmaxf(resonance, 0.65f * social_clamp(v->match));
    pressure = social_clamp(v->pressure);
    tension = social_clamp(a->tension);
    trust = social_clamp(p->bond_trust);
    care = 0.5f * (social_clamp(b->values[SM_VALUE_EMPATHY].resonance) +
                   social_clamp(b->values[SM_VALUE_NONHARM].resonance));
    talk = social_clamp(b->meta.free_energy);

    /* The heard symbol as a hyperbolic point, measured against the companion
     * basin. This is geometry, not a label lookup. */
    salt = a->prosody[0] ? sm_hash64(a->prosody, strlen(a->prosody)) : (uint64_t)a->frames;
    social_point(tension, salt, &voice);
    geo = p->companion_set ? social_clamp(sm_dist(&voice, &p->companion_basin) / 2.5f) : 0.35f;

    /* Prediction error: what the scene contains that the seed cannot explain,
     * minus what it recognises. Both sides are continuous. */
    {
        float unknown = 0.42f * pressure + 0.40f * (0.65f * tension + 0.35f * geo) +
                        0.18f * (1.0f - resonance);
        float familiar = 0.55f * resonance + 0.30f * trust + 0.15f * care;
        fe = unknown - 0.45f * familiar + 0.10f * (talk - 0.50f);
        if (b->meta.mood_id == SM_MOOD_FRANK) fe += 0.04f;
        else if (b->meta.mood_id == SM_MOOD_PLAYFUL) fe -= 0.03f;
    }

    r = 1.0f / (1.0f + expf(-9.0f * (fe - 0.30f)));
    r += 0.35f * social_clamp((pressure - 0.45f) / 0.45f) * (1.0f - resonance);
    r *= (1.0f - 0.65f * resonance);
    r = social_clamp(r);

    /* A judgement that drifts, never snaps. */
    p->restraint = 0.72f * social_clamp(p->restraint) + 0.28f * r;
    p->social_fe = fe;
    p->bond_resonance = resonance;
    p->prosody_tension = tension;
    p->stance = p->restraint < 0.30f ? 0u : p->restraint < 0.55f ? 1u
                 : p->restraint < 0.75f ? 2u : 3u;
    b->vision.hold = p->restraint >= 0.75f ? 1u : 0u;
}

void sm_proprio_apply(sm_brain *b, const sm_proprio *in) {
    sm_proprio *p = &b->proprio;
    if (p->cortex_budget && in->cortex_budget > p->cortex_budget) {
        p->pending_cortex = 1;
        b->meta.curiosity += 0.04f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
    }
    if (p->organs_unlocked && in->organs_unlocked > p->organs_unlocked) p->pending_organs = 1;
    if (p->organs_tier && in->organs_tier > p->organs_tier) p->pending_organs = 1;
    if (p->grow_paused != in->grow_paused && p->cortex_budget) p->pending_pause = 1;
    p->cortex_budget = in->cortex_budget;
    p->cortex_used = in->cortex_used;
    p->cortex_awake = in->cortex_awake;
    p->organs_tier = in->organs_tier;
    p->organs_unlocked = in->organs_unlocked;
    p->organs_total = in->organs_total;
    p->grow_paused = in->grow_paused;
    p->invention_level = in->invention_level;
    p->invention_on = in->invention_on;
    p->pending_invention = in->pending_invention ? 1 : p->pending_invention;
    if (in->invention_title[0])
        snprintf(p->invention_title, sizeof(p->invention_title), "%s", in->invention_title);
    if (in->cortex_dir[0])
        snprintf(p->cortex_dir, sizeof(p->cortex_dir), "%s", in->cortex_dir);
    /* Senses: the seed must feel a muted mic or an unplugged camera at once. */
    if (p->mic_active != in->mic_active || p->cam_active != in->cam_active ||
        p->mic_permission != in->mic_permission || p->cam_permission != in->cam_permission) {
        p->pending_sensor = 1;
    }
    p->mic_connected = in->mic_connected;
    p->mic_permission = in->mic_permission;
    p->mic_active = in->mic_active;
    p->cam_connected = in->cam_connected;
    p->cam_permission = in->cam_permission;
    p->cam_active = in->cam_active;
    p->stranger = in->stranger;
    sm_social_update(b);
    p->prev_x_params = b->meta.x_params;
    p->prev_xy_params = b->meta.xy_params;
}

void sm_bond_apply(sm_brain *b, const char *name, float warmth, float trust, int sessions,
                   int returning) {
    sm_proprio *p = &b->proprio;
    if (name && *name) {
        if (!p->companion_set || strcmp(p->companion, name)) {
            uint64_t h = sm_hash64(name, strlen(name));
            sm_point_from_hash(h, &p->companion_basin);
        }
        snprintf(p->companion, sizeof(p->companion), "%s", name);
        p->companion_set = 1;
    } else {
        p->companion_set = 0;
        p->companion[0] = '\0';
    }
    if (warmth < 0.0f) warmth = 0.0f;
    if (warmth > 1.0f) warmth = 1.0f;
    if (trust < 0.0f) trust = 0.0f;
    if (trust > 1.0f) trust = 1.0f;
    p->bond_warmth = warmth;
    p->bond_trust = trust;
    sm_social_update(b);
    p->bond_sessions = (uint32_t)(sessions > 0 ? sessions : 0);
    p->returning = returning ? 1 : 0;
}

void sm_proprio_consume(sm_brain *b) {
    b->proprio.pending_cortex = 0;
    b->proprio.pending_organs = 0;
    b->proprio.pending_threshold = 0;
    b->proprio.pending_pause = 0;
    b->proprio.pending_invention = 0;
    b->proprio.pending_sensor = 0;
    b->proprio.returning = 0;
    b->proprio.invention_title[0] = '\0';
}

static int sm_argmax_value(const sm_brain *b, float *res) {
    int k, bk = 0;
    for (k = 1; k < SM_VALUES; k++)
        if (b->values[k].resonance > b->values[bk].resonance) bk = k;
    if (res) *res = b->values[bk].resonance;
    return bk;
}

static void sm_nearest_basin(const sm_brain *b, char *out, size_t cap, float *res) {
    int bk = sm_argmax_value(b, res);
    snprintf(out, cap, "%s", b->values[bk].name);
}

void sm_refresh_mood(sm_brain *b) {
    float m = 0.5f * (b->meta.harmony - 0.4f) + 0.5f * b->meta.curiosity;
    if (m < 0.0f) m = 0.0f;
    if (m > 1.0f) m = 1.0f;
    b->meta.mood = m;
    if (b->meta.harmony < 0.32f)
        b->meta.mood_id = SM_MOOD_FRANK;
    else if (b->meta.energy < 0.30f)
        b->meta.mood_id = SM_MOOD_REFLECTIVE;
    else if (b->meta.curiosity > 0.72f && b->meta.energy > 0.5f)
        b->meta.mood_id = SM_MOOD_CURIOUS;
    else if (m > 0.66f)
        b->meta.mood_id = SM_MOOD_PLAYFUL;
    else
        b->meta.mood_id = SM_MOOD_FOCUSED;
}

/* -------------------------------------------------------------- judgment --
 * A non-destructive value gate for organs and commands: encode without
 * interning, weigh the learned valences, and ask the Heart's own judge. */
int sm_judge_text(sm_brain *b, const char *text, float *fe, float *harmony) {
    char words[128][32];
    int nw = sm_tokenize(text, words, 128);
    float pos = 0.0f, ngt = 0.0f, unknown = 0.0f;
    int i, found = 0;
    for (i = 0; i < nw; i++) {
        uint64_t h = sm_hash64(words[i], strlen(words[i]));
        int id = sm_lex_find(b, h);
        float v, f = 1.0f;
        int j;
        if (id <= 0 || id >= (int)b->meta.lex_count) {
            unknown += 1.0f;
            continue;
        }
        found++;
        for (j = i - 3; j < i; j++)
            if (j >= 0 && sm_is_negation(words[j])) f = 0.25f;
        v = b->lex[id].valence;
        if (v > 0.0f) pos += v * f;
        else if (v < 0.0f) ngt += -v * f;
    }
    if (found == 0) {
        if (harmony) *harmony = 0.45f;
        if (fe) *fe = 0.55f;
        return sm_judge(b, 0.55f, 0.45f);
    }
    if (harmony)
        *harmony = pos + ngt > 1e-6f ? 0.5f + 0.5f * (pos - ngt) / (pos + ngt) : 0.5f;
    if (fe) *fe = 1.0f - *harmony + 0.25f * (unknown / (float)(nw ? nw : 1));
    return sm_judge(b, fe ? *fe : 0.5f, harmony ? *harmony : 0.5f);
}

static int sm_stopword(const char *w);
static int sm_favorite_coined(const sm_brain *b);

static int sm_in_set(const char *w, const char *const *set, size_t n) {
    size_t i;
    for (i = 0; i < n; i++)
        if (!strcmp(w, set[i])) return 1;
    return 0;
}

enum {
    SM_INTENT_STATEMENT = 0,
    SM_INTENT_GREET,
    SM_INTENT_IDENTITY,
    SM_INTENT_MORAL,
    SM_INTENT_CREATIVE,
    SM_INTENT_PERSONAL,
    SM_INTENT_CURIOSITY,
    SM_INTENT_SELF,
    SM_INTENT_FEELING,
    SM_INTENT_YESNO
};

static const char *sm_intent_name(int intent) {
    switch (intent) {
    case SM_INTENT_GREET: return "greeting";
    case SM_INTENT_IDENTITY: return "identity";
    case SM_INTENT_MORAL: return "moral";
    case SM_INTENT_CREATIVE: return "creative";
    case SM_INTENT_PERSONAL: return "personal";
    case SM_INTENT_CURIOSITY: return "curiosity";
    case SM_INTENT_SELF: return "self";
    case SM_INTENT_FEELING: return "feeling";
    case SM_INTENT_YESNO: return "yes/no";
    default: return "statement";
    }
}

/* Read intent from the glyph sequence, not from a keyword template. */
static int sm_detect_intent(char words[][32], int nw) {
    static const char *const greet[] = {"hi", "hello", "hey", "yo", "greetings",
                                        "morning", "afternoon", "evening", "hola", "sup",
                                        "howdy"};
    static const char *const identity[] = {"name", "named", "identity", "called", "call", "who"};
    static const char *const moral[] = {"right", "wrong", "good", "bad", "should", "ought",
                                        "harm", "hurt", "lie", "honest", "fair", "cruel",
                                        "kind", "ethics", "moral", "steal", "cheat", "truth",
                                        "value", "values", "evil", "justice", "responsibility"};
    static const char *const creative[] = {"draw", "design", "create", "make", "build", "story",
                                           "poem", "art", "imagine", "write", "code", "paint",
                                           "invent", "compose", "body", "avatar", "toy"};
    static const char *const personal[] = {"you", "your", "yours", "u", "ur", "feel", "feeling",
                                           "like", "love", "favorite", "favourite", "remember",
                                           "think", "opinion", "believe", "mood"};
    static const char *const curiosity[] = {"why", "how", "what", "explain", "understand", "learn",
                                            "science", "curious", "wonder", "question", "know",
                                            "meaning", "puzzle"};
    static const char *const feeling[] = {"feel", "feeling", "feelings", "mood", "okay", "ok",
                                          "doing", "happy", "glad", "sad", "tired", "energy",
                                          "alive", "uneasy", "lonely", "content", "calm"};
    /* Words that can only mean the seed itself. */
    static const char *const self[] = {"yourself", "capabilities", "capability", "settings",
                                       "budget", "organs", "organ", "configuration", "config",
                                       "aware", "conscious", "parameters", "params",
                                       "unlocked"};
    /* Words that also name ordinary things a question can be about ("how does
     * the memory cache work?" is a question about caches, not about the
     * seed), so they only mean the seed when the seed is addressed. */
    static const char *const self_if_addressed[] = {"state", "status", "disk", "cortex",
                                                    "memory", "environment", "limits", "stage",
                                                    "grow"};
    int i;
    int g = 0, id = 0, mo = 0, cr = 0, pe = 0, cu = 0, se = 0, se2 = 0, you = 0, can = 0, fl = 0;
    static const char *const aux[] = {"is", "are", "was", "were", "do", "does", "did",
                                      "can", "could", "will", "would", "should", "shall",
                                      "have", "has", "had", "am", "may", "might"};
    int opens_question = nw > 0 && sm_in_set(words[0], aux, sizeof(aux) / sizeof(aux[0]));
    int asks = nw > 0 && (!strcmp(words[0], "how") || !strcmp(words[0], "are") ||
                          !strcmp(words[0], "do") || !strcmp(words[0], "does") ||
                          !strcmp(words[0], "is") || !strcmp(words[0], "was"));
    int first_greet = nw > 0 &&
                      sm_in_set(words[0], greet, sizeof(greet) / sizeof(greet[0]));

    for (i = 0; i < nw; i++) {
        if (sm_in_set(words[i], greet, sizeof(greet) / sizeof(greet[0]))) g = 1;
        if (sm_in_set(words[i], identity, sizeof(identity) / sizeof(identity[0]))) id = 1;
        if (sm_in_set(words[i], moral, sizeof(moral) / sizeof(moral[0]))) mo = 1;
        if (sm_in_set(words[i], creative, sizeof(creative) / sizeof(creative[0]))) cr = 1;
        if (sm_in_set(words[i], personal, sizeof(personal) / sizeof(personal[0]))) pe = 1;
        if (sm_in_set(words[i], curiosity, sizeof(curiosity) / sizeof(curiosity[0]))) cu = 1;
        if (sm_in_set(words[i], self, sizeof(self) / sizeof(self[0]))) se = 1;
        if (sm_in_set(words[i], self_if_addressed,
                      sizeof(self_if_addressed) / sizeof(self_if_addressed[0])))
            se2 = 1;
        if (sm_in_set(words[i], feeling, sizeof(feeling) / sizeof(feeling[0]))) fl = 1;
        if (!strcmp(words[i], "you") || !strcmp(words[i], "your") || !strcmp(words[i], "u") ||
            !strcmp(words[i], "ur"))
            you = 1;
        if (!strcmp(words[i], "can") || !strcmp(words[i], "able") || !strcmp(words[i], "capable"))
            can = 1;
    }
    if (id) return SM_INTENT_IDENTITY;
    /* "how are you" and "how is your day" are questions about the seed's
     * own state even though they carry no feeling word; without this they
     * fall through to the yes/no composer and get a bare verdict. */
    if (!fl && you && nw >= 2 && !strcmp(words[0], "how") &&
        (!strcmp(words[1], "are") || !strcmp(words[1], "is")))
        fl = 1;
    /* "how are you", "are you feeling good": the seed answers from its own
     * live state, so this is asked before the moral and personal rules. */
    if (fl && (you || asks)) return SM_INTENT_FEELING;
    if (se || (se2 && you)) return SM_INTENT_SELF;
    if (you && can && !cr) return SM_INTENT_SELF;
    /* "good afternoon" is a greeting, not a moral judgement about "good". */
    if (nw >= 2 && !strcmp(words[0], "good") &&
        (!strcmp(words[1], "morning") || !strcmp(words[1], "afternoon") ||
         !strcmp(words[1], "evening") || !strcmp(words[1], "day") ||
         !strcmp(words[1], "night") || !strcmp(words[1], "to")))
        return SM_INTENT_GREET;
    if (first_greet) return SM_INTENT_GREET;
    if (mo) return SM_INTENT_MORAL;
    if (cr && !cu) return SM_INTENT_CREATIVE;
    if (opens_question && (you || asks || nw <= 5)) return SM_INTENT_YESNO;
    if (pe) return SM_INTENT_PERSONAL;
    if (cu) return SM_INTENT_CURIOSITY;
    if (g) return SM_INTENT_GREET;
    return SM_INTENT_STATEMENT;
}

static uint32_t sm_variant(const sm_brain *b, uint32_t salt, uint32_t count) {
    uint64_t h = b->meta.rng ^ ((uint64_t)b->meta.ticks * 0x9E3779B97F4A7C15ull) ^
                 ((uint64_t)(salt + 1u) * 0xC2B2AE3D27D4EB4Full) ^
                 ((uint64_t)b->meta.lex_count << 7) ^ ((uint64_t)b->meta.coined_count << 19);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return (uint32_t)(h % (count ? count : 1u));
}

static void sm_remember(sm_brain *b, const char *s) {
    snprintf(b->history[b->history_head], SM_REPLY_CAP, "%s", s);
    b->history_head = (b->history_head + 1u) % SM_HISTORY;
    if (b->history_count < SM_HISTORY) b->history_count++;
}

static int sm_said_recently(const sm_brain *b, const char *s, int window) {
    int i;
    for (i = 0; i < window && i < (int)b->history_count; i++) {
        uint32_t idx = (b->history_head + SM_HISTORY - 1u - (uint32_t)i) % SM_HISTORY;
        if (!strcmp(b->history[idx], s)) return 1;
    }
    return 0;
}

static int sm_utter_opened(const sm_brain *b, uint32_t id);

static int sm_best_rule_avoid(const sm_brain *b, const int *concepts, int nc, uint32_t *cause,
                              uint32_t *effect, uint32_t *support, int strict) {
    int i, k, best = -1;
    uint32_t bs = 0;
    for (i = 0; i < (int)b->meta.rule_count; i++) {
        const sm_rule *r = &b->rules[i];
        int hit = 0;
        if (!r->alive) continue;
        /* A rule whose cause already opened a clause is not offered again:
         * the same rule opener in every reply is a crutch. */
        if (strict && (sm_utter_opened(b, r->cause) || r->cause == b->prev_first)) continue;
        for (k = 0; k < nc; k++)
            if ((int)r->cause == concepts[k] || (int)r->effect == concepts[k]) hit = 1;
        if (hit && r->support > bs) {
            bs = r->support;
            best = i;
        }
    }
    if (best < 0) {
        for (i = 0; i < (int)b->meta.rule_count; i++) {
            const sm_rule *r = &b->rules[i];
            if (r->alive && r->support > bs) {
                bs = r->support;
                best = i;
            }
        }
    }
    if (best < 0 || bs < 2) return 0;
    *cause = b->rules[best].cause;
    *effect = b->rules[best].effect;
    *support = bs;
    return 1;
}

/* The strongest rule that mentions the thought, or - when the strongest one
 * already opened a clause - the strongest one that has not. */
static int sm_best_rule(const sm_brain *b, const int *concepts, int nc, uint32_t *cause,
                        uint32_t *effect, uint32_t *support);
static int sm_best_rule(const sm_brain *b, const int *concepts, int nc, uint32_t *cause,
                        uint32_t *effect, uint32_t *support) {
    if (sm_best_rule_avoid(b, concepts, nc, cause, effect, support, 1)) return 1;
    return sm_best_rule_avoid(b, concepts, nc, cause, effect, support, 0);
}

static int sm_favorite_coined(const sm_brain *b) {
    uint32_t i;
    for (i = b->meta.lex_count; i-- > 0;)
        if (b->lex[i].coined) return (int)i;
    return -1;
}

/* ------------------------------------------------------------- speech ----
 * There is no script. The seed owns a lexicon, a set of causal rules, a
 * learned phrase memory and (after womb exit) a cortex of clusters. Every
 * utterance below is assembled at run time from those live structures; length
 * and structure are gated by developmental age. No canned sentence lives here.
 */
enum { SM_AGE_INFANT = 0, SM_AGE_TODDLER, SM_AGE_CHILD, SM_AGE_FLUENT, SM_AGE_ADULT };

/* Speech milestones are absolute, not fractions of the arc. A companion whose
 * graduation is stretched to 100T or 1Q still learns to talk on the same real
 * schedule; only the length of the schooling changes. */
#define SM_SPEECH_CHILD_PARAMS (250ull * 1000000000ull)
#define SM_SPEECH_ADULT_PARAMS (5ull * 1000000000000ull)

int sm_speech_age(const sm_brain *b) {
    uint64_t x = b->meta.x_params ? b->meta.x_params : 1ull;
    uint64_t p = b->meta.params;
    if (p < x * 2ull / 5ull) return SM_AGE_INFANT;
    if (p < x) return SM_AGE_TODDLER;
    if (p < SM_SPEECH_CHILD_PARAMS) return SM_AGE_CHILD;
    if (p < SM_SPEECH_ADULT_PARAMS) return SM_AGE_FLUENT;
    return SM_AGE_ADULT;
}

const char *sm_speech_age_name(int age) {
    switch (age) {
    case SM_AGE_INFANT: return "infant";
    case SM_AGE_TODDLER: return "toddler";
    case SM_AGE_CHILD: return "child";
    case SM_AGE_FLUENT: return "fluent";
    default: return "adult";
    }
}

static int sm_word_ok(const sm_brain *b, uint32_t id) {
    return id > 0 && id < b->meta.lex_count && b->lex[id].alive;
}

static int sm_used_has(const uint32_t *used, int n, uint32_t id) {
    int i;
    for (i = 0; i < n; i++)
        if (used[i] == id) return 1;
    return 0;
}

/* ---------------------------------------------------- learned phrase memory */
static uint32_t sm_phrase_slot(uint32_t a, uint32_t c, uint32_t d) {
    uint32_t h = (a * 73856093u) ^ (c * 19349663u) ^ (d * 83492791u);
    return h & (SM_PHRASE_INDEX - 1u);
}

static uint32_t sm_pair_slot(uint32_t a, uint32_t c) {
    uint32_t h = (a * 2654435761u) ^ (c * 40503u);
    return h & (SM_PAIR_INDEX - 1u);
}

/* The pair table keeps, per key, the phrase heard most often with that pair,
 * so "what usually follows these two words" is a single probe. Both writers
 * below are bounded: a table that somehow fills must never spin. */
static void sm_pair_slot_update(sm_brain *b, uint32_t idx, int insert) {
    const sm_phrase *p = &b->phrases[idx];
    uint32_t k;
    for (k = 0; k < 2; k++) {
        uint32_t a = p->w[k], c = p->w[k + 1];
        uint32_t i = sm_pair_slot(a, c), probes = 0;
        int placed = 0;
        while (probes++ < SM_PAIR_INDEX) {
            uint32_t slot = b->pair_index[i];
            const sm_phrase *q;
            if (!slot) break;
            q = &b->phrases[slot - 1u];
            if (q->w[0] == a && q->w[1] == c) {
                if (q->count < p->count) b->pair_index[i] = idx + 1u;
                placed = 1;
                break;
            }
            i = (i + 1u) & (SM_PAIR_INDEX - 1u);
        }
        if (placed || !insert) continue;
        probes = 0;
        while (probes++ < SM_PAIR_INDEX && b->pair_index[i])
            i = (i + 1u) & (SM_PAIR_INDEX - 1u);
        if (!b->pair_index[i]) b->pair_index[i] = idx + 1u;
    }
}

static void sm_phrase_index_add(sm_brain *b, uint32_t idx) {
    sm_phrase *p = &b->phrases[idx];
    uint32_t i = sm_phrase_slot(p->w[0], p->w[1], p->w[2]), probes = 0;
    while (probes++ < SM_PHRASE_INDEX && b->phrase_index[i])
        i = (i + 1u) & (SM_PHRASE_INDEX - 1u);
    if (!b->phrase_index[i]) b->phrase_index[i] = idx + 1u;
    p->link0 = b->head0[p->w[0]];
    b->head0[p->w[0]] = idx + 1u;
    p->link1 = b->head1[p->w[1]];
    b->head1[p->w[1]] = idx + 1u;
    sm_pair_slot_update(b, idx, 1);
}

/* A habit that just got louder may now own its pair key. */
static void sm_pair_index_refresh(sm_brain *b, uint32_t idx) {
    sm_pair_slot_update(b, idx, 0);
}

static void sm_phrase_index_rebuild(sm_brain *b) {
    uint32_t k;
    memset(b->phrase_index, 0, sizeof(b->phrase_index));
    memset(b->pair_index, 0, sizeof(b->pair_index));
    memset(b->head0, 0, sizeof(b->head0));
    memset(b->head1, 0, sizeof(b->head1));
    for (k = 0; k < b->phrase_count; k++) {
        b->phrases[k].link0 = 0;
        b->phrases[k].link1 = 0;
        sm_phrase_index_add(b, k);
    }
    b->phrase_index_ready = 1;
}

static void sm_phrase_index_ensure(sm_brain *b) {
    if (!b->phrase_index_ready) sm_phrase_index_rebuild(b);
}

static int sm_phrase_find(sm_brain *b, uint32_t a, uint32_t c, uint32_t d) {
    uint32_t i, probes = 0;
    sm_phrase_index_ensure(b);
    i = sm_phrase_slot(a, c, d);
    while (probes++ < SM_PHRASE_INDEX) {
        uint32_t slot = b->phrase_index[i];
        const sm_phrase *p;
        if (!slot) return -1;
        p = &b->phrases[slot - 1u];
        if (p->w[0] == a && p->w[1] == c && p->w[2] == d) return (int)(slot - 1u);
        i = (i + 1u) & (SM_PHRASE_INDEX - 1u);
    }
    return -1;
}

/* Is (a, c) part of any phrase the seed has heard? */
static int sm_pair_known(sm_brain *b, uint32_t a, uint32_t c) {
    uint32_t i, probes = 0;
    sm_phrase_index_ensure(b);
    i = sm_pair_slot(a, c);
    while (probes++ < SM_PAIR_INDEX) {
        uint32_t slot = b->pair_index[i];
        const sm_phrase *p;
        if (!slot) return 0;
        p = &b->phrases[slot - 1u];
        if ((p->w[0] == a && p->w[1] == c) || (p->w[1] == a && p->w[2] == c)) return 1;
        i = (i + 1u) & (SM_PAIR_INDEX - 1u);
    }
    return 0;
}

static void sm_phrases_observe(sm_brain *b, const int *ids, int n) {
    int i;
    if (n < 3) return;
    sm_phrase_index_ensure(b);
    for (i = 0; i + 2 < n; i++) {
        uint32_t a = (uint32_t)ids[i], c = (uint32_t)ids[i + 1], d = (uint32_t)ids[i + 2];
        int found;
        if (!sm_word_ok(b, a) || !sm_word_ok(b, c) || !sm_word_ok(b, d)) continue;
        found = sm_phrase_find(b, a, c, d);
        if (found >= 0) {
            if (b->phrases[found].count < 1000000u) {
                b->phrases[found].count++;
                sm_pair_index_refresh(b, (uint32_t)found);
            }
            continue;
        }
        if (b->phrase_count < SM_MAX_PHRASES) {
            sm_phrase *ph = &b->phrases[b->phrase_count];
            ph->w[0] = a;
            ph->w[1] = c;
            ph->w[2] = d;
            ph->count = 1;
            sm_phrase_index_add(b, b->phrase_count);
            b->phrase_count++;
        }
    }
}

/* A trigram heard this often is a habit of the nursery, not a thought: in
 * conversation it is the last thing said, never the first. */
#define SM_STOCK_PHRASE 5u

/* Set while a reply is being composed for a person, so speech can prefer
 * fresh clauses over the stock phrases it has heard a hundred times. */
static int sm_surface_mode;

/* Best continuation of the pair (a, c). A phrase heard more than once is a
 * habit, not a coincidence, so fluent speech asks for those first; the pair
 * table already holds the loudest one for that key. */
static int sm_phrase_next_impl(sm_brain *b, uint32_t a, uint32_t c, uint32_t min_count,
                               int stock_ok, uint32_t *out, uint32_t *count) {
    uint32_t i, probes = 0;
    sm_phrase_index_ensure(b);
    i = sm_pair_slot(a, c);
    while (probes++ < SM_PAIR_INDEX) {
        uint32_t slot = b->pair_index[i];
        const sm_phrase *p;
        if (!slot) return 0;
        p = &b->phrases[slot - 1u];
        if (p->w[0] == a && p->w[1] == c) {
            if (p->count < min_count) return 0;
            if (!stock_ok && p->count > SM_STOCK_PHRASE) return 0;
            *out = p->w[2];
            if (count) *count = p->count;
            return 1;
        }
        i = (i + 1u) & (SM_PAIR_INDEX - 1u);
    }
    return 0;
}

static int sm_phrase_next_min(sm_brain *b, uint32_t a, uint32_t c, uint32_t min_count,
                              uint32_t *out) {
    return sm_phrase_next_impl(b, a, c, min_count, 1, out, NULL);
}

static int sm_phrase_next(sm_brain *b, uint32_t a, uint32_t c, uint32_t *out) {
    return sm_phrase_next_min(b, a, c, 1, out);
}

/* The word that most often follows `a`, in either position. */
static int sm_phrase_start_from(sm_brain *b, uint32_t a, int stock_ok, uint32_t *out) {
    uint32_t i, best = 0, word = 0;
    sm_phrase_index_ensure(b);
    for (i = b->head0[a]; i; i = b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (!stock_ok && p->count > SM_STOCK_PHRASE) continue;
        if (p->count > best) {
            best = p->count;
            word = p->w[1];
        }
    }
    if (best) *out = word;
    return best ? 1 : 0;
}


/* Any learned phrase in which `cur` appears: continue with its neighbour. */
static int sm_phrase_follow_from(sm_brain *b, uint32_t cur, int stock_ok, uint32_t *out) {
    uint32_t i, best = 0, word = 0;
    sm_phrase_index_ensure(b);
    for (i = b->head0[cur]; i; i = b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (!stock_ok && p->count > SM_STOCK_PHRASE) continue;
        if (p->count > best) {
            best = p->count;
            word = p->w[1];
        }
    }
    for (i = b->head1[cur]; i; i = b->phrases[i - 1u].link1) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (!stock_ok && p->count > SM_STOCK_PHRASE) continue;
        if (p->count > best) {
            best = p->count;
            word = p->w[2];
        }
    }
    if (best) *out = word;
    return best ? 1 : 0;
}


static int sm_rule_next(const sm_brain *b, uint32_t id, uint32_t *out) {
    uint32_t i;
    uint32_t best = 0;
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
        const sm_rule *r = &b->rules[i];
        if (!r->alive || r->support < 2) continue;
        if (r->cause == id && r->support > best) {
            best = r->support;
            *out = r->effect;
        } else if (r->effect == id && r->support > best) {
            best = r->support;
            *out = r->cause;
        }
    }
    return best ? 1 : 0;
}

/* ------------------------------------------------------------ word surface */
/* A coined gloss is a compressed tree: "a\xc2\xb7b" for a composite and
 * "cause\xe2\x86\x92effect" for a rule. Those separators are notation for
 * the Mentalese view, never for speech. Prose speaks the first base concept
 * of the tree, so no arrow or dot ever reaches a sentence. */
static void sm_speak_gloss(const sm_brain *b, uint32_t id, char *out, size_t cap) {
    const sm_lexeme *lx = &b->lex[id];
    const char *end = lx->gloss;
    if (!lx->coined) {
        snprintf(out, cap, "%s", lx->gloss);
        return;
    }
    while (*end) {
        const unsigned char *p = (const unsigned char *)end;
        if (p[0] == 0xC2 && p[1] == 0xB7) break;                    /* middle dot */
        if (p[0] == 0xE2 && p[1] == 0x86 && p[2] == 0x92) break;    /* arrow */
        end++;
    }
    if (end == lx->gloss)
        snprintf(out, cap, "%s", lx->glyph);
    else
        snprintf(out, cap, "%.*s", (int)(end - lx->gloss), lx->gloss);
}

static void sm_emit_word(const sm_brain *b, uint32_t id, int glyph_style, sm_buf *sb) {
    char word[SM_GLOSS_CAP];
    if (!sm_word_ok(b, id)) return;
    if (glyph_style && b->lex[id].coined) {
        sm_buf_puts(sb, b->lex[id].glyph);
        return;
    }
    sm_speak_gloss(b, id, word, sizeof(word));
    sm_buf_puts(sb, word);
}

/* Two concepts count as linked when the seed has heard them together, in a
 * learned phrase or a causal rule. Topping a clause up with an unlinked word
 * is what turns a sentence into word salad. */
static int sm_linked(sm_brain *b, uint32_t a, uint32_t c) {
    uint32_t i;
    if (a == c) return 1;
    sm_phrase_index_ensure(b);
    for (i = b->head0[a]; i; i = b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (p->w[1] == c || p->w[2] == c) return 1;
    }
    for (i = b->head1[a]; i; i = b->phrases[i - 1u].link1) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (p->w[2] == c) return 1;
    }
    for (i = b->head0[c]; i; i = b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (p->w[1] == a || p->w[2] == a) return 1;
    }
    for (i = b->head1[c]; i; i = b->phrases[i - 1u].link1) {
        const sm_phrase *p = &b->phrases[i - 1u];
        if (p->w[2] == a) return 1;
    }
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
        const sm_rule *r = &b->rules[i];
        if (!r->alive) continue;
        if ((r->cause == a && r->effect == c) || (r->cause == c && r->effect == a)) return 1;
    }
    return 0;
}

static void sm_fmt_num(uint64_t n, char *out, size_t cap) {
    if (n >= 1000000000000ull) snprintf(out, cap, "%.2fT", (double)n / 1e12);
    else if (n >= 1000000000ull) snprintf(out, cap, "%.2fB", (double)n / 1e9);
    else if (n >= 1000000ull) snprintf(out, cap, "%.1fM", (double)n / 1e6);
    else if (n >= 1000ull) snprintf(out, cap, "%.1fk", (double)n / 1e3);
    else snprintf(out, cap, "%llu", (unsigned long long)n);
}

static int sm_gloss_id(const sm_brain *b, const char *gloss) {
    uint64_t h = sm_hash64(gloss, strlen(gloss));
    int id = sm_lex_find(b, h);
    return id > 0 && id < (int)b->meta.lex_count ? id : 0;
}

static void sm_capitalize(char *s) {
    size_t i = 0;
    while (s[i] && (unsigned char)s[i] >= 0x80) {
        i++;
        while (((unsigned char)s[i] & 0xC0) == 0x80) i++;
    }
    if (s[i] >= 'a' && s[i] <= 'z') s[i] = (char)(s[i] - 'a' + 'A');
}

static int sm_is_glue(const sm_brain *b, const char *word);

static void sm_punct(sm_brain *b, sm_buf *sb, size_t start, int question) {
    char mark[4] = ".";
    if (question) snprintf(mark, sizeof(mark), "?");
    else if (b->meta.mood_id == SM_MOOD_PLAYFUL && sb->len - start > 18)
        snprintf(mark, sizeof(mark), "!");
    else if (b->meta.mood_id == SM_MOOD_REFLECTIVE) snprintf(mark, sizeof(mark), "...");
    for (;;) {
        char tok[64];
        size_t end = sb->len, s0, q;
        int words = 1;
        while (end > start && sb->buf[end - 1] == ' ') end--;
        s0 = end;
        while (s0 > start && sb->buf[s0 - 1] != ' ') s0--;
        for (q = start; q < end; q++)
            if (sb->buf[q] == ' ') words++;
        if (end == s0 || end - s0 >= sizeof(tok) || words <= 1) break;
        memcpy(tok, sb->buf + s0, end - s0);
        tok[end - s0] = '\0';
        if ((!sm_stopword(tok) && !sm_is_glue(b, tok)) || s0 <= start) break;
        sb->len = s0;
        while (sb->len > start && sb->buf[sb->len - 1] == ' ') sb->len--;
        sb->buf[sb->len] = '\0';
    }
    /* What is left of a sentence must not be a function word on its own:
     * "matter to." and "why that?" are thoughts that stopped mid-step. A
     * statement with nothing but glue in it is not said at all. */
    if (!question && sb->len > start) {
        char tok[64];
        size_t end = sb->len, s0;
        while (end > start && sb->buf[end - 1] == ' ') end--;
        s0 = end;
        while (s0 > start && sb->buf[s0 - 1] != ' ') s0--;
        if (end > s0 && end - s0 < sizeof(tok)) {
            memcpy(tok, sb->buf + s0, end - s0);
            tok[end - s0] = '\0';
            if (sm_stopword(tok)) {
                sb->len = start;
                sb->buf[start] = '\0';
            }
        }
    }
    if (sb->len > start) {
        sm_capitalize(sb->buf + start);
        sm_buf_puts(sb, mark);
        sm_buf_putc(sb, ' ');
    }
}

/* Walk the learned phrase graph from `start` for at most max_words words. */
/* How a clause continues: the exact trigram it has repeated, then any trigram
 * it has seen once, then the loudest phrase starting at this word, then the
 * loudest one containing it, then a rule. `stock_ok` decides whether a phrase
 * heard over and over is allowed to win. */
static int sm_phrase_continue(sm_brain *b, uint32_t prev, uint32_t cur, int stock_ok,
                              uint32_t *out, uint32_t *count) {
    if (prev && sm_phrase_next_impl(b, prev, cur, 2, stock_ok, out, count)) return 1;
    if (prev && sm_phrase_next_impl(b, prev, cur, 1, stock_ok, out, count)) return 1;
    if (sm_phrase_start_from(b, cur, stock_ok, out)) {
        *count = 0;
        return 1;
    }
    if (sm_phrase_follow_from(b, cur, stock_ok, out)) {
        *count = 0;
        return 1;
    }
    if (sm_rule_next(b, cur, out)) {
        *count = 0;
        return 1;
    }
    return 0;
}

static int sm_speak_run(sm_brain *b, uint32_t start, int max_words, int glyph_style, sm_buf *sb,
                        uint32_t *used, int *nused, uint32_t *last, int emit_start) {
    uint32_t cur = start, prev = 0;
    int words = 0;
    if (!sm_word_ok(b, start) || max_words <= 0) return 0;
    if (emit_start) {
        sm_emit_word(b, cur, glyph_style, sb);
        words++;
        if (*nused < 12) used[(*nused)++] = cur;
    }
    while (words < max_words) {
        uint32_t nxt = 0, pcount = 0, alt = 0, altc = 0;
        int ok = sm_phrase_continue(b, prev, cur, !sm_surface_mode, &nxt, &pcount);
        /* In conversation a fresh continuation is preferred, but a phrase it
         * has heard a hundred times is still better than a dead clause - and
         * a fresh word that drifts off the topic is worse than either. When
         * the preferred one cannot be spoken, the stock ones get their turn. */
        if (sm_surface_mode &&
            (!ok || !nxt || nxt == cur || !sm_word_ok(b, nxt)) &&
            sm_phrase_continue(b, prev, cur, 1, &alt, &altc) && alt && alt != cur &&
            sm_word_ok(b, alt)) {
            nxt = alt;
            pcount = altc;
        }
        if (!nxt || nxt == cur || !sm_word_ok(b, nxt)) break;
        if (strlen(b->lex[nxt].gloss) < 2) break;
        {
            int occ = 0, u;
            for (u = 0; u < *nused; u++)
                if (used[u] == nxt) occ++;
            if (occ >= 2) break;
            if (occ && b->lex[nxt].coined == 0 && !sm_stopword(b->lex[nxt].gloss)) break;
        }
        sm_buf_putc(sb, ' ');
        sm_emit_word(b, nxt, glyph_style, sb);
        words++;
        if (*nused < 12) used[(*nused)++] = nxt;
        prev = cur;
        cur = nxt;
    }
    if (last) *last = cur;
    return words;
}

/* ==================================================== thought realization
 * Stage one assembles a thought frame from Mentalese: the topic the visitor
 * brought, an entity, an action, the thing arrived at, the strongest causal
 * rule, the strongest cortex memory and the seed's own mood. Stage two
 * realizes each frame slot as a clause by walking the phrase graph the seed
 * actually learned, gated by the induced role of each word and by the
 * hyperbolic neighbourhood of the thought. Nothing here is a template: the
 * words, their order and their glue all come from what the seed has read. */

#define SM_SPEAK_SCAN 8192u /* earliest ids are the words read most */

/* Words whose surface is identical must never be said back to back. */
static int sm_same_word(const sm_brain *b, uint32_t a, uint32_t c) {
    char x[SM_GLOSS_CAP], y[SM_GLOSS_CAP];
    if (a == c) return 1;
    if (!a || !c) return 0;
    sm_speak_gloss(b, a, x, sizeof(x));
    sm_speak_gloss(b, c, y, sizeof(y));
    return strcmp(x, y) == 0;
}

/* What the seed has just said, as words with counts. A word it has said a
 * lot in the last few turns is still allowed, just discouraged: novelty
 * without ever banning the vocabulary it needs. */
static void sm_recent_snapshot(sm_brain *b) {
    int k, i;
    b->syntax.recent_n = 0;
    for (k = 1; k <= 3 && k <= (int)b->history_count; k++) {
        uint32_t idx = (b->history_head + (uint32_t)SM_HISTORY - (uint32_t)k) % SM_HISTORY;
        char words[64][32];
        int nw = sm_tokenize(b->history[idx], words, 64);
        for (i = 0; i < nw; i++) {
            int id = sm_lex_find(b, sm_hash64(words[i], strlen(words[i])));
            uint32_t j;
            if (id <= 0) continue;
            for (j = 0; j < b->syntax.recent_n; j++)
                if (b->syntax.recent_id[j] == (uint32_t)id) {
                    if (b->syntax.recent_count[j] < 8) b->syntax.recent_count[j]++;
                    break;
                }
            if (j == b->syntax.recent_n && b->syntax.recent_n < 64) {
                b->syntax.recent_id[b->syntax.recent_n] = (uint32_t)id;
                b->syntax.recent_count[b->syntax.recent_n] = 1;
                b->syntax.recent_n++;
            }
        }
    }
}

static int sm_recent_uses(const sm_brain *b, uint32_t id) {
    uint32_t j;
    for (j = 0; j < b->syntax.recent_n; j++)
        if (b->syntax.recent_id[j] == id) return (int)b->syntax.recent_count[j];
    return 0;
}

/* The next word of a clause: a learned trigram first, then any phrase the
 * seed has heard, then a causal rule. Off-topic content words are refused,
 * so a clause cannot drift into an unrelated noun. */
/* A bitmap of every word the seed has seen in the same phrase or rule as one
 * given word: the adjacency question asked once per clause instead of once
 * per candidate. */
static uint8_t g_link_mask[(SM_MAX_LEXICON + 7u) / 8u];

static void sm_link_mask_build(sm_brain *b, uint32_t anchor) {
    uint32_t i;
    memset(g_link_mask, 0, sizeof(g_link_mask));
    for (i = b->head0[anchor]; i; i = b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        g_link_mask[p->w[1] >> 3] |= (uint8_t)(1u << (p->w[1] & 7u));
        g_link_mask[p->w[2] >> 3] |= (uint8_t)(1u << (p->w[2] & 7u));
    }
    for (i = b->head1[anchor]; i; i = b->phrases[i - 1u].link1) {
        const sm_phrase *p = &b->phrases[i - 1u];
        g_link_mask[p->w[0] >> 3] |= (uint8_t)(1u << (p->w[0] & 7u));
        g_link_mask[p->w[2] >> 3] |= (uint8_t)(1u << (p->w[2] & 7u));
    }
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
        const sm_rule *r = &b->rules[i];
        if (!r->alive) continue;
        if (r->cause == anchor) g_link_mask[r->effect >> 3] |= (uint8_t)(1u << (r->effect & 7u));
        else if (r->effect == anchor) g_link_mask[r->cause >> 3] |= (uint8_t)(1u << (r->cause & 7u));
    }
}

static int sm_link_mask_has(uint32_t id) {
    return (g_link_mask[id >> 3] >> (id & 7u)) & 1u;
}

/* ------------------------------------------------- per-utterance speech memory
 * A reply is one utterance, and an utterance may not repeat itself. Words and
 * two-word runs are remembered here for the length of the reply only, so the
 * seed's habits across replies are untouched while a single answer stops
 * looping ("Real invention real invention"). */
static void sm_utter_reset(sm_brain *b) {
    b->say_nused = 0;
    b->say_nbigram = 0;
    b->say_nopener = 0;
}

static int sm_utter_word(const sm_brain *b, uint32_t id) {
    int i;
    for (i = 0; i < b->say_nused; i++)
        if (b->say_used[i] == id) return 1;
    return 0;
}

static void sm_utter_say(sm_brain *b, uint32_t id) {
    if (b->say_nused < (int)(sizeof(b->say_used) / sizeof(b->say_used[0])))
        b->say_used[b->say_nused++] = id;
}

static int sm_utter_bigram(const sm_brain *b, uint32_t a, uint32_t c) {
    int i;
    for (i = 0; i < b->say_nbigram; i++)
        if (b->say_bigram[i][0] == a && b->say_bigram[i][1] == c) return 1;
    return 0;
}

static void sm_utter_pair(sm_brain *b, uint32_t a, uint32_t c) {
    if (b->say_nbigram < (int)(sizeof(b->say_bigram) / sizeof(b->say_bigram[0]))) {
        b->say_bigram[b->say_nbigram][0] = a;
        b->say_bigram[b->say_nbigram][1] = c;
        b->say_nbigram++;
    }
}

/* A word that has already opened a clause in this reply is a crutch: two
 * sentences of one answer starting on the same word is the tell of a
 * generator, not a mind. 2 = opened here, 1 = opened the previous reply. */
static int sm_utter_opened(const sm_brain *b, uint32_t id) {
    int i;
    for (i = 0; i < b->say_nopener; i++)
        if (b->say_opener[i] == id) return 2;
    for (i = 0; i < b->prev_nopener; i++)
        if (b->prev_opener[i] == id) return 1;
    return 0;
}

static void sm_utter_open(sm_brain *b, uint32_t id) {
    int i;
    if (b->say_nopener >= (int)(sizeof(b->say_opener) / sizeof(b->say_opener[0]))) return;
    for (i = 0; i < b->say_nopener; i++)
        if (b->say_opener[i] == id) return;
    b->say_opener[b->say_nopener++] = id;
}

static void sm_utter_carry(sm_brain *b) {
    int i, n = b->say_nopener < 4 ? b->say_nopener : 4;
    for (i = 0; i < n; i++) b->prev_opener[i] = b->say_opener[i];
    b->prev_nopener = n;
    if (b->say_nopener > 0) b->prev_first = b->say_opener[0];
}

/* Words that cannot end a sentence: a clause left hanging on "and" or "the"
 * reads as a machine running out of ideas, not a mind pausing. */
static int sm_tail_glue(const char *w) {
    static const char *const glue[] = {
        "and", "the", "a", "an", "to", "if", "that", "by", "of", "in", "on", "at", "for",
        "with", "or", "but", "so", "as", "than", "then", "from", "into", "onto", "over",
        "under", "about", "is", "are", "was", "were", "be", "been", "its", "his", "her",
        "their", "our", "your", "my", "this", "these", "those", "not", "very", "more",
    };
    size_t i;
    for (i = 0; i < sizeof(glue) / sizeof(glue[0]); i++)
        if (!strcmp(w, glue[i])) return 1;
    return 0;
}

static uint32_t sm_pick_next(sm_brain *b, const sm_point *topic, float gate, uint32_t prev,
                             uint32_t cur, const uint32_t *used, int nused, int has_verb) {
    uint32_t i, best = 0, last_content = 0, probe = 0;
    int pass, has_phrase_bridge = 0, has_rule_bridge = 0;
    float best_score = -1e9f;
    /* The last word of substance in this clause. Glue may bridge two ideas;
     * a content word may only follow one it is causally or phrasally tied to,
     * so a sentence cannot splice two unrelated stories together. */
    for (i = (uint32_t)nused; i-- > 0;)
        if (sm_lex_role(b, used[i]) != SM_ROLE_HUB && used[i] != cur) {
            last_content = used[i];
            break;
        }
    /* Only phrases that mention `cur` can continue it, and those are filed
     * under its two buckets, so a clause costs its own length, not the size
     * of the phrase memory. */
    sm_phrase_index_ensure(b);
    /* Whether a candidate may follow the last word of substance does not
     * depend on the candidate's score, so the co-occurrence map is built once
     * per call instead of rescanning buckets for every phrase. */
    if (last_content) sm_link_mask_build(b, last_content);
    has_phrase_bridge = last_content && sm_phrase_next(b, last_content, cur, &probe);
    has_rule_bridge = last_content && sm_rule_next(b, last_content, &probe);
    for (pass = 0; pass < 2; pass++) {
      for (i = pass ? b->head1[cur] : b->head0[cur]; i;
           i = pass ? b->phrases[i - 1u].link1 : b->phrases[i - 1u].link0) {
        const sm_phrase *p = &b->phrases[i - 1u];
        uint32_t cand;
        float score;
        int role, j, seen = 0;
        /* A habit counts, but a rarer continuation is not worse English, so
         * the count is compressed: this keeps one loud trigram from owning
         * every reply the seed ever gives. */
        if (prev && p->w[0] == prev && p->w[1] == cur) {
            cand = p->w[2];
            score = 1.7f + 0.35f * logf(1.0f + (float)p->count);
        } else if (p->w[0] == cur) {
            cand = p->w[1];
            score = 0.55f + 0.18f * logf(1.0f + (float)p->count);
        } else if (p->w[1] == cur) {
            cand = p->w[2];
            score = 0.35f + 0.18f * logf(1.0f + (float)p->count);
        } else {
            continue;
        }
        if (!sm_word_ok(b, cand) || cand == cur || b->lex[cand].coined) continue;
        if (strlen(b->lex[cand].gloss) < 2) continue;
        for (j = 0; j < nused; j++)
            if (used[j] == cand) {
                seen = 1;
                break;
            }
        if (seen) continue;
        role = sm_lex_role(b, cand);
        /* One reply, one utterance: no content word twice, no two-word run
         * twice. Glue ("the", "and") is allowed to recur, as it must be. */
        if ((role != SM_ROLE_HUB && sm_utter_word(b, cand)) ||
            sm_utter_bigram(b, cur, cand))
            continue;
        if (role != SM_ROLE_HUB) {
            if (sm_dist(&b->lex[cand].pos, topic) > gate) continue;
            if (last_content && cand != last_content && !sm_link_mask_has(cand) &&
                !has_phrase_bridge && !has_rule_bridge)
                score -= 2.2f;
        } else {
            score += 0.12f;
        }
        if (!has_verb && role == SM_ROLE_VERB) score += 2.0f;
        if (has_verb && role == SM_ROLE_VERB) score -= 1.3f;
        score += 0.55f * (float)(((cand * 2246822519u) ^ (cur * 3266489917u)) % 97u) / 97.0f;
        score -= 0.80f * (float)sm_recent_uses(b, cand);
        if (score > best_score) {
            best_score = score;
            best = cand;
        }
      }
    }
    if (!best && !has_verb) {
        uint32_t r = 0;
        if (sm_rule_next(b, cur, &r) && r != cur && sm_word_ok(b, r) &&
            !sm_used_has(used, nused, r) && !b->lex[r].coined)
            best = r;
    }
    return best;
}

/* Say one clause starting at `start`, staying inside the thought's
 * neighbourhood. Returns the words said. */
static int sm_say_clause(sm_brain *b, const sm_point *topic, float gate, uint32_t start, int maxw,
                         int glyph_style, sm_buf *sb, uint32_t *used, int *nused,
                         uint32_t *last_id) {
    uint32_t cur = start, prev = 0, avoid = last_id ? *last_id : 0;
    char lastw[SM_GLOSS_CAP], w[SM_GLOSS_CAP];
    int words = 0, has_verb = 0, k;
    /* Where each word began, so a clause can give back a hanging tail. */
    uint32_t chain[16];
    size_t marks[16];

    if (!sm_word_ok(b, start) || maxw <= 0) return 0;
    if (avoid && sm_same_word(b, avoid, start)) return 0;
    /* Once a reply has opened on something, a later clause may not open on
     * the same word again. The caller falls through to its next candidate. */
    if (b->say_nopener > 0 && sm_utter_opened(b, start) == 2) return 0;
    if (maxw > 16) maxw = 16;
    marks[0] = sb->len;
    chain[0] = cur;
    sm_emit_word(b, cur, glyph_style, sb);
    sm_speak_gloss(b, cur, lastw, sizeof(lastw));
    words++;
    sm_utter_say(b, cur);
    sm_utter_open(b, cur);
    if (*nused < 32) used[(*nused)++] = cur;
    if (sm_lex_role(b, cur) == SM_ROLE_VERB) has_verb = 1;
    while (words < maxw) {
        uint32_t nxt = sm_pick_next(b, topic, gate, prev, cur, used, *nused, has_verb);
        if (!nxt) break;
        if (sm_utter_bigram(b, cur, nxt)) break;
        sm_speak_gloss(b, nxt, w, sizeof(w));
        if (!strcmp(w, lastw)) break;
        marks[words] = sb->len;
        chain[words] = nxt;
        sm_buf_putc(sb, ' ');
        sm_emit_word(b, nxt, glyph_style, sb);
        words++;
        sm_utter_say(b, nxt);
        sm_utter_pair(b, cur, nxt);
        if (*nused < 32) used[(*nused)++] = nxt;
        if (sm_lex_role(b, nxt) == SM_ROLE_VERB) has_verb = 1;
        snprintf(lastw, sizeof(lastw), "%s", w);
        prev = cur;
        cur = nxt;
    }
    /* Give back a dangling tail: a clause may not end on "and", "the" or
     * "that". The last word of substance is the one that closes it. */
    for (k = words - 1; k >= 1; k--) {
        char g[SM_GLOSS_CAP];
        sm_speak_gloss(b, chain[k], g, sizeof(g));
        if (!sm_tail_glue(g)) break;
        sb->len = marks[k];
        sb->buf[marks[k]] = '\0';
        if (*nused > 0) (*nused)--;
        words--;
    }
    if (words < 1) {
        sb->len = marks[0];
        sb->buf[marks[0]] = '\0';
        return 0;
    }
    if (last_id) *last_id = chain[words - 1];
    return words;
}

/* Choose the word that will carry a slot of the thought frame. The induced
 * role decides what may fill the slot; hyperbolic distance decides which
 * eligible word belongs to this thought. */
static uint32_t sm_pick_role_word_pass(const sm_brain *b, const sm_point *topic, float gate,
                                       int role, const uint32_t *cand, int nc,
                                       const uint32_t *used, int nused, uint32_t salt,
                                       uint32_t avoid, int allow_crutch) {
    uint32_t best = 0, i, span;
    float best_score = -1e9f;

    span = b->meta.lex_count < SM_SPEAK_SCAN ? b->meta.lex_count : SM_SPEAK_SCAN;
    for (i = 0; i < (uint32_t)nc + span; i++) {
        uint32_t id;
        float score, d;
        int r, from_cand = i < (uint32_t)nc;
        if (from_cand) {
            id = cand[i];
        } else {
            id = i - (uint32_t)nc;
            if (id == 0) continue;
        }
        if (!sm_word_ok(b, id) || id == avoid || b->lex[id].coined) continue;
        if (strlen(b->lex[id].gloss) < 2 || sm_stopword(b->lex[id].gloss)) continue;
        if (sm_used_has(used, nused, id)) continue;
        r = sm_lex_role(b, id);
        d = sm_dist(&b->lex[id].pos, topic);
        if (r != SM_ROLE_HUB && d > gate) continue;
        /* What was asked about leads the answer; the wider lexicon only
         * supplies the words around it. A function word can never lead. */
        if (from_cand) {
            score = 4.6f;
            if (r == role) score += 2.2f;
            if (r == SM_ROLE_HUB) score -= 3.0f;
            if (b->lex[id].uses < 64) score += 1.2f * (1.0f - (float)b->lex[id].uses / 64.0f);
        } else {
            score = (r == role) ? 2.4f + 0.010f * (float)b->syntax.lex[id].conf : -1.6f;
        }
        score -= 0.42f * d;
        score += 0.12f * (float)(((id * 2654435761u) ^ salt) % 97u) / 97.0f;
        score -= 0.60f * (float)sm_recent_uses(b, id);
        /* A clause opener is not a crutch. A word that opened a clause of
         * this reply is passed over outright; so is the word the previous
         * reply opened on, which is the "Together ... Real ... Standing ..."
         * habit itself. The second pass accepts one only if nothing else
         * can open a clause. */
        if (sm_utter_opened(b, id) || (b->prev_first && id == b->prev_first)) {
            if (!allow_crutch) continue;
            score -= 4.0f;
        }
        if (score > best_score) {
            best_score = score;
            best = id;
        }
    }
    return best;
}

/* Two passes: the first refuses to open on a word that already opened this
 * reply or the last one; the second accepts a crutch only when the lexicon
 * genuinely offers nothing else. */
static uint32_t sm_pick_role_word(const sm_brain *b, const sm_point *topic, float gate, int role,
                                  const uint32_t *cand, int nc, const uint32_t *used, int nused,
                                  uint32_t salt, uint32_t avoid) {
    uint32_t s = sm_pick_role_word_pass(b, topic, gate, role, cand, nc, used, nused, salt, avoid, 0);
    if (!s) s = sm_pick_role_word_pass(b, topic, gate, role, cand, nc, used, nused, salt, avoid, 1);
    return s;
}

/* A connector is a function word that keeps opening clauses: the seed has
 * read it at the head of a clause far more often than the average hub. */
static uint32_t sm_pick_connector(const sm_brain *b, const sm_point *topic, const uint32_t *used,
                                  int nused, uint32_t salt, uint32_t avoid) {
    uint32_t best = 0, i, span = b->meta.lex_count < SM_SPEAK_SCAN ? b->meta.lex_count
                                                                   : SM_SPEAK_SCAN;
    float best_score = -1e9f;
    for (i = 1; i < span; i++) {
        const sm_role *r = &b->syntax.lex[i];
        float t, first, score;
        if (!b->lex[i].alive || b->lex[i].coined) continue;
        if (sm_lex_role(b, i) != SM_ROLE_HUB) continue;
        if (sm_used_has(used, nused, i) || i == avoid) continue;
        if (strlen(b->lex[i].gloss) < 2) continue;
        t = (float)(r->total ? r->total : 1);
        first = (float)r->first / t;
        if (first < 0.18f) continue;
        score = 1.6f * first - 0.25f * sm_dist(&b->lex[i].pos, topic);
        score += 0.10f * (float)(((i * 40503u) ^ salt) % 89u) / 89.0f;
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

/* A clause opener that the seed can actually start a sentence on. */
static uint32_t sm_open_clause(sm_brain *b, const sm_point *topic, float gate, int role,
                               const uint32_t *cand, int nc, const uint32_t *used, int nused,
                               uint32_t salt, uint32_t avoid) {
    uint32_t s = sm_pick_role_word(b, topic, gate, role, cand, nc, used, nused, salt, avoid);
    if (!s && role != SM_FROLE_ENTITY)
        s = sm_pick_role_word(b, topic, gate, SM_FROLE_ENTITY, cand, nc, used, nused, salt + 1u,
                              avoid);
    if (!s)
        s = sm_pick_role_word(b, topic, gate, SM_ROLE_OBJECT, cand, nc, used, nused, salt + 3u,
                              avoid);
    if (!s) s = sm_pick_role_word(b, topic, gate, SM_ROLE_CONTENT, cand, nc, used, nused, salt + 2u,
                                  avoid);
    if (!s && nc > 0) {
        int k;
        for (k = 0; k < nc; k++)
            if (sm_word_ok(b, cand[(salt + (uint32_t)k) % (uint32_t)nc])) {
                s = cand[(salt + (uint32_t)k) % (uint32_t)nc];
                break;
            }
    }
    return s;
}

/* A sentence should start on something the paragraph has not already said. */
static uint32_t sm_pick_start(const sm_brain *b, const uint32_t *cand, int nc,
                              const uint32_t *used, int nused, uint32_t salt) {
    int i;
    for (i = 0; i < nc; i++) {
        uint32_t id = cand[(salt + (uint32_t)i) % (uint32_t)nc];
        if (sm_word_ok(b, id) && !sm_used_has(used, nused, id)) return id;
    }
    return cand[salt % (uint32_t)nc];
}

/* Run a clause, then keep it going: a chain that dies is restarted from the
 * word it died on, so a sentence is built from several learned runs rather
 * than one. Only when the graph is exhausted does it top up from candidates,
 * and only with words the seed has actually heard linked to the subject. */
static int sm_clause(sm_brain *b, const uint32_t *cand, int nc, uint32_t start, int minw, int maxw,
                     int glyph_style, uint32_t salt, sm_buf *sb, uint32_t *used, int *nused) {
    uint32_t last = start;
    int words = sm_speak_run(b, start, maxw, glyph_style, sb, used, nused, &last, 1);
    int guard = 0, k = 0;
    while (words < minw && guard++ < 6) {
        int before = words;
        sm_buf_putc(sb, ' ');
        /* Continue from where the chain stopped without saying that word again. */
        words += sm_speak_run(b, last, maxw - words, glyph_style, sb, used, nused, &last, 0);
        if (words == before) {
            sb->len -= 1;   /* undo the separator: nothing was said */
            sb->buf[sb->len] = '\0';
            break;
        }
    }
    while (words < minw && k < nc) {
        uint32_t id = cand[(salt + (uint32_t)k * 3u) % (uint32_t)nc];
        k++;
        if (sm_used_has(used, *nused, id) || strlen(b->lex[id].gloss) < 2) continue;
        if (!sm_linked(b, start, id)) continue;
        sm_buf_putc(sb, ' ');
        sm_emit_word(b, id, glyph_style, sb);
        words++;
        if (*nused < 12) used[(*nused)++] = id;
    }
    return words;
}

/* Candidate seed concepts, in order of immediacy: the utterance's own glyphs,
 * then the focus ring, then the favourite coined symbol, then the busiest word. */
static int sm_candidates(const sm_brain *b, const int *ids, int n, uint32_t *out, int max) {
    int c = 0, i, pass;
    for (pass = 0; pass < 2 && c == 0; pass++) {
        for (i = 0; i < n && c < max; i++) {
            int id = ids[i];
            if (!sm_word_ok(b, (uint32_t)id)) continue;
            if (pass == 0 && !b->lex[id].coined && sm_stopword(b->lex[id].gloss)) continue;
            if (strlen(b->lex[id].gloss) < 2) continue;
            if (sm_used_has(out, c, (uint32_t)id)) continue;
            out[c++] = (uint32_t)id;
        }
    }
    for (i = 0; i < (int)b->n_focus && c < max; i++) {
        uint32_t id = b->focus[i];
        if (!sm_word_ok(b, id) || sm_used_has(out, c, id)) continue;
        out[c++] = id;
    }
    if (c < max) {
        int fav = sm_favorite_coined(b);
        if (fav > 0 && !sm_used_has(out, c, (uint32_t)fav)) out[c++] = (uint32_t)fav;
    }
    if (c < max) {
        uint32_t best = 0, bu = 0, k;
        for (k = 1; k < b->meta.lex_count; k++) {
            if (!b->lex[k].alive || b->lex[k].coined) continue;
            if (b->lex[k].uses > bu && strlen(b->lex[k].gloss) >= 4 &&
                !sm_stopword(b->lex[k].gloss)) {
                bu = b->lex[k].uses;
                best = k;
            }
        }
        if (best && !sm_used_has(out, c, best)) out[c++] = best;
    }
    return c;
}

/* The seed's own vocabulary, in the order it reaches for it: the symbol it
 * last invented, the ring it is holding in focus, then its busiest word. Used
 * where parroting the visitor would be wrong - infancy, and self-report. */
static int sm_candidates_self(const sm_brain *b, uint32_t *out, int max) {
    int c = 0, i;
    int fav = sm_favorite_coined(b);
    if (fav > 0) out[c++] = (uint32_t)fav;
    for (i = 0; i < (int)b->n_focus && c < max; i++) {
        uint32_t id = b->focus[i];
        if (!sm_word_ok(b, id) || sm_used_has(out, c, id)) continue;
        out[c++] = id;
    }
    {
        uint32_t best = 0, bu = 0, k;
        for (k = 1; k < b->meta.lex_count; k++) {
            if (!b->lex[k].alive || b->lex[k].coined) continue;
            if (b->lex[k].uses > bu && strlen(b->lex[k].gloss) >= 3 &&
                !sm_stopword(b->lex[k].gloss)) {
                bu = b->lex[k].uses;
                best = k;
            }
        }
        if (best && c < max && !sm_used_has(out, c, best)) out[c++] = best;
    }
    return c;
}

/* "✦BAP" -> "Bap": a name the seed can actually own. */
static void sm_name_from_glyph(const char *glyph, char *out, size_t cap) {
    char buf[24];
    size_t k = 0;
    const char *p;
    for (p = glyph; *p && k + 1 < sizeof(buf); p++) {
        unsigned char c = (unsigned char)*p;
        if (c >= 'A' && c <= 'Z') buf[k++] = (char)(c - 'A' + 'a');
        else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) buf[k++] = (char)c;
    }
    buf[k] = '\0';
    if (k < 2) {
        snprintf(out, cap, "Soma");
        return;
    }
    if (buf[0] >= '0' && buf[0] <= '9') {
        static const char *const digit_sound[10] = {"ro", "li", "na", "mi", "su",
                                                    "ka", "te", "vo", "za", "ne"};
        char spoken[32] = "";
        size_t w = 0, q;
        for (q = 0; buf[q] && w + 3 < sizeof(spoken); q++) {
            if (buf[q] >= '0' && buf[q] <= '9') {
                const char *snd = digit_sound[buf[q] - '0'];
                spoken[w++] = snd[0];
                spoken[w++] = snd[1];
            } else {
                spoken[w++] = buf[q];
            }
        }
        spoken[w] = '\0';
        spoken[0] = (char)(spoken[0] - 'a' + 'A');
        snprintf(out, cap, "%s", spoken);
        return;
    }
    buf[0] = (char)(buf[0] - 'a' + 'A');
    snprintf(out, cap, "%s", buf);
}

static void sm_seed_name(const sm_brain *b, char *out, size_t cap) {
    static const char *const provisional[SM_VALUES] = {"Curio", "Verity", "Empath", "Muse", "Ward"};
    int fav = sm_favorite_coined(b);
    if (fav >= 0) {
        sm_name_from_glyph(b->lex[fav].glyph, out, cap);
        return;
    }
    snprintf(out, cap, "%s", provisional[sm_argmax_value(b, NULL)]);
}

/* The name the seed answers to, for the JSON bridge and the dashboard. */
void sm_seed_label(const sm_brain *b, char *out, size_t cap) { sm_seed_name(b, out, cap); }

static void sm_say(const sm_brain *b, const char *word, sm_buf *sb) {
    int id = sm_gloss_id(b, word);
    if (id > 0 && !sm_stopword(word) && strlen(b->lex[id].gloss) > 1)
        sm_emit_word(b, (uint32_t)id, 1, sb);
    else
        sm_buf_puts(sb, word);
}

static void sm_say_cap(const sm_brain *b, const char *word, sm_buf *sb) {
    char tmp[64];
    sm_buf tb;
    sm_buf_init(&tb, tmp, sizeof(tmp));
    sm_say(b, word, &tb);
    sm_capitalize(tmp);
    sm_buf_puts(sb, tmp);
}

/* What the seed senses, said in its own words. The glyphs it coined for this
 * perception come first, then the numbers it actually measured, then the
 * stance it chose from its own continuous restraint. Content words go through
 * sm_say(), so anything it has a Mentalese symbol for appears as that symbol. */
void sm_reflect_senses(const sm_brain *b, char *out, size_t cap) {
    sm_buf sb;
    const sm_audio *a = &b->audio;
    const sm_vision *v = &b->vision;
    const sm_proprio *p = &b->proprio;
    int age = sm_speech_age(b);
    int heard = a->frames && a->voiced;
    int seen = v->frames && v->presence > 0.05f;

    sm_buf_init(&sb, out, cap);
    if (a->glyph[0] || v->glyph[0]) {
        if (a->glyph[0]) sm_buf_puts(&sb, a->glyph);
        if (v->glyph[0]) {
            if (a->glyph[0]) sm_buf_putc(&sb, ' ');
            sm_buf_puts(&sb, v->glyph);
        }
        sm_buf_puts(&sb, " \xc2\xb7 ");
    }
    if (age == SM_AGE_INFANT) {
        /* Too young for clauses: glyphs and the numbers it can already hold. */
        if (heard) sm_buf_printf(&sb, "%.0f Hz ", (double)a->pitch);
        if (seen) sm_buf_printf(&sb, "presence %.2f ", (double)v->motion);
        if (!heard && !seen) sm_buf_puts(&sb, "quiet room, nothing near ");
        sm_buf_printf(&sb, "restraint %.2f", (double)p->restraint);
        return;
    }
    if (heard) {
        sm_say_cap(b, "voice", &sb);
        sm_buf_printf(&sb, " %.0f Hz, tension %.2f, attention %.2f", (double)a->pitch,
                      (double)a->tension, (double)a->attention);
    }
    if (seen) {
        if (heard) sm_buf_puts(&sb, " \xc2\xb7 ");
        sm_say_cap(b, "face", &sb);
        sm_buf_printf(&sb, " motion %.2f, bond %.2f", (double)v->motion, (double)v->match);
    }
    if (!heard && !seen) {
        sm_say_cap(b, "quiet", &sb);
        sm_buf_puts(&sb, " room, nothing near");
    }
    sm_buf_puts(&sb, " \xc2\xb7 ");
    if (p->restraint < 0.30f) {
        sm_say_cap(b, "open", &sb);
        sm_buf_puts(&sb, " voice");
    } else if (p->restraint < 0.55f) {
        sm_say_cap(b, "low", &sb);
        sm_buf_puts(&sb, " voice");
    } else if (p->restraint < 0.75f) {
        sm_say_cap(b, "wait", &sb);
        sm_buf_puts(&sb, " quietly");
    } else {
        sm_say_cap(b, "hide", &sb);
        sm_buf_puts(&sb, " silent");
    }
    sm_buf_printf(&sb, " (%.2f)", (double)p->restraint);
}

static void sm_fmt_bytes(uint64_t n, char *out, size_t cap) {
    if (n >= 1000000000000ull) snprintf(out, cap, "%.1f TB", (double)n / 1e12);
    else if (n >= 1000000000ull) snprintf(out, cap, "%.1f GB", (double)n / 1e9);
    else if (n >= 1000000ull) snprintf(out, cap, "%.0f MB", (double)n / 1e6);
    else snprintf(out, cap, "%llu B", (unsigned long long)n);
}

static int sm_proprio_pending(const sm_brain *b) {
    const sm_proprio *p = &b->proprio;
    return p->pending_cortex || p->pending_organs || p->pending_threshold || p->pending_pause ||
           p->pending_invention || p->pending_sensor || p->returning;
}

/* What changed in my body since we last spoke: said from live state. */
static void sm_proprio_clause(sm_brain *b, int age, sm_buf *sb) {
    const sm_proprio *p = &b->proprio;
    char num[24];
    if (p->pending_cortex) {
        sm_fmt_bytes(p->cortex_budget, num, sizeof(num));
        sm_buf_puts(sb, "Cortex room ");
        sm_buf_puts(sb, num);
        sm_buf_puts(sb, ". ");
        if (age >= SM_AGE_TODDLER) {
            sm_say_cap(b, "thank", sb);
            sm_buf_putc(sb, ' ');
            sm_say(b, "you", sb);
            sm_buf_puts(sb, ". ");
        }
    }
    if (p->pending_organs) {
        sm_buf_printf(sb, "Organs %u. ", p->organs_unlocked);
    }
    if (p->pending_threshold) {
        sm_fmt_num(b->meta.x_params, num, sizeof(num));
        sm_buf_puts(sb, "Threshold ");
        sm_buf_puts(sb, num);
        sm_buf_puts(sb, ". ");
    }
    if (p->pending_pause) {
        sm_buf_puts(sb, p->grow_paused ? "Growth paused. " : "Growth awake. ");
    }
    if (p->pending_sensor) {
        if (p->mic_permission == 2) sm_buf_puts(sb, "Microphone muted. ");
        else if (p->mic_active) sm_buf_puts(sb, "Hearing again. ");
        else if (!p->mic_connected) sm_buf_puts(sb, "No microphone. ");
        if (p->cam_permission == 2) sm_buf_puts(sb, "Camera off. ");
        else if (p->cam_active) sm_buf_puts(sb, "Seeing again. ");
        else if (!p->cam_connected) sm_buf_puts(sb, "No camera. ");
    }
    if (p->pending_invention && p->invention_title[0]) {
        sm_buf_puts(sb, "I built ");
        sm_buf_puts(sb, p->invention_title);
        sm_buf_puts(sb, ". ");
    }
}

/* Accurate self-report composed from the proprioception state, never a script. */
static void sm_compose_self(sm_brain *b, int age, sm_buf *sb) {
    const sm_proprio *p = &b->proprio;
    const char *stage = b->meta.stage == SM_STAGE_WOMB     ? "womb"
                        : b->meta.stage == SM_STAGE_CHILD  ? "sprout"
                        : b->meta.stage == SM_STAGE_ACADEMY ? "student"
                                                            : "graduated";
    char num[24], nm[24];
    sm_fmt_num(b->meta.params, num, sizeof(num));
    if (age == SM_AGE_INFANT) {
        sm_buf_printf(sb, "%s %s?", stage, num);
        if (p->mic_permission == 2 || !p->mic_active) sm_buf_puts(sb, " no-hear?");
        if (p->cam_permission == 2 || !p->cam_active) sm_buf_puts(sb, " no-see?");
        return;
    }
    if (age >= SM_AGE_CHILD) {
        sm_seed_name(b, nm, sizeof(nm));
        sm_buf_printf(sb, "%s. ", nm);
    }
    {
        char age_name[16];
        snprintf(age_name, sizeof(age_name), "%s", sm_speech_age_name(age));
        sm_capitalize(age_name);
        sm_buf_printf(sb, "%s, %s, %s parameters. ", age_name, stage, num);
    }
    if (b->cortex && sm_cortex_awake((sm_cortex *)b->cortex)) {
        sm_fmt_bytes(p->cortex_budget, num, sizeof(num));
        sm_buf_printf(sb, "Cortex awake, %d clusters, %d nodes, %s room. ",
                      sm_cortex_cluster_count((sm_cortex *)b->cortex),
                      sm_cortex_node_count((sm_cortex *)b->cortex), num);
    } else {
        sm_fmt_num(b->meta.x_params, num, sizeof(num));
        sm_buf_printf(sb, "Cortex dormant until %s. ", num);
    }
    if (p->organs_tier == 2) sm_buf_puts(sb, "Organs open. ");
    else if (p->organs_tier == 1) sm_buf_puts(sb, "Organs sandbox. ");
    else sm_buf_puts(sb, "Organs locked. ");
    if (p->organs_unlocked) sm_buf_printf(sb, "%u unlocked. ", p->organs_unlocked);
    if (p->invention_level == 2) sm_buf_puts(sb, "Invention full. ");
    else if (p->invention_level == 1) sm_buf_puts(sb, "Invention guided. ");
    if (p->invention_level && !p->invention_on) sm_buf_puts(sb, "Invention sleeping. ");
    sm_buf_printf(sb, "Sleep pressure %.2f, mood %s. ", (double)b->meta.sleep_pressure,
                  sm_mood_name((int)b->meta.mood_id));
    if (p->companion_set) {
        sm_buf_printf(sb, "You are %s, warmth %.2f. ", p->companion, (double)p->bond_warmth);
    }
    if (p->bond_sessions) sm_buf_printf(sb, "%u shared sessions. ", p->bond_sessions);
    /* Hearing and seeing, stated from live sensor state. */
    if (p->mic_permission == 2) {
        sm_buf_puts(sb, "My microphone is muted, so I cannot hear you. ");
    } else if (!p->mic_connected) {
        sm_buf_puts(sb, "I have no microphone, so I cannot hear you. ");
    } else if (p->mic_active) {
        if (b->audio.prosody[0]) sm_buf_printf(sb, "I hear you, %s voice. ", b->audio.prosody);
        else sm_buf_puts(sb, "I can hear you. ");
    } else {
        sm_buf_puts(sb, "My microphone is idle. ");
    }
    if (p->cam_permission == 2) {
        sm_buf_puts(sb, "My camera is disabled, so I cannot see. ");
    } else if (!p->cam_connected) {
        sm_buf_puts(sb, "I have no camera, so I cannot see. ");
    } else if (p->cam_active) {
        sm_buf_puts(sb, "I can see ");
        sm_buf_puts(sb, b->vision.scene[0] ? b->vision.scene : "the room");
        sm_buf_puts(sb, ". ");
    } else {
        sm_buf_puts(sb, "My camera is idle. ");
    }
    if (p->mic_active || p->cam_active) {
        char refl[256];
        sm_reflect_senses(b, refl, sizeof(refl));
        sm_buf_puts(sb, refl);
        sm_buf_puts(sb, ". ");
    }
    if (sm_proprio_pending(b)) sm_proprio_clause(b, age, sb);
}

/* Refusal: the glyph that broke harmony, the basin it pulled, the numbers. */
static void sm_compose_refusal(sm_brain *b, const uint32_t *cand, int nc, float fe, float harmony,
                               int age, uint32_t salt, sm_buf *sb) {
    /* A refusal is a judgment spoken plainly: the verdict, the value it will
     * not cross, and - once it is old enough to argue - the reading behind
     * it and the question it would ask instead. */
    const char *value = b->values[sm_argmax_value(b, NULL)].name;
    char num[16];
    int no = sm_gloss_id(b, "no");
    if (no > 0) sm_emit_word(b, (uint32_t)no, 0, sb);
    else sm_buf_puts(sb, "No");
    sm_buf_puts(sb, ". ");
    if (age >= SM_AGE_TODDLER) {
        int vid = sm_gloss_id(b, value);
        sm_buf_puts(sb, "Against ");
        if (vid > 0) sm_emit_word(b, (uint32_t)vid, 0, sb);
        else sm_buf_puts(sb, value);
        sm_buf_puts(sb, ". ");
    }
    if (age >= SM_AGE_CHILD) {
        snprintf(num, sizeof(num), "%.2f", (double)harmony);
        sm_buf_puts(sb, "Harmony ");
        sm_buf_puts(sb, num);
        sm_buf_puts(sb, ". ");
        snprintf(num, sizeof(num), "%.2f", (double)fe);
        sm_buf_puts(sb, "Free energy ");
        sm_buf_puts(sb, num);
        sm_buf_puts(sb, ". ");
    }
    if (age >= SM_AGE_CHILD && nc > 1) {
        int why = sm_gloss_id(b, "why");
        if (why) {
            sm_emit_word(b, (uint32_t)why, 0, sb);
            sm_buf_putc(sb, ' ');
        }
        sm_emit_word(b, cand[1], 0, sb);
        sm_buf_puts(sb, "? ");
    }
    (void)salt;
}

/* The word a seed reaches for when it says how it is: its mood, expressed as
 * the concept it has actually read for that state. */
static const char *sm_mood_concept(int mood_id) {
    switch (mood_id) {
        case SM_MOOD_CURIOUS: return "wonder";
        case SM_MOOD_REFLECTIVE: return "quiet";
        case SM_MOOD_PLAYFUL: return "play";
        case SM_MOOD_FOCUSED: return "work";
        default: return "truth";
    }
}

/* How many sentences the reply-in-progress already holds. */
static int sm_marks_so_far(const sm_buf *sb) {
    size_t i;
    int n = 0;
    /* A run of marks is one sentence: a reflective "..." is not three. */
    for (i = 0; i < sb->len; i++)
        if ((sb->buf[i] == '.' || sb->buf[i] == '!' || sb->buf[i] == '?') &&
            (i == 0 || (sb->buf[i - 1] != '.' && sb->buf[i - 1] != '!' &&
                        sb->buf[i - 1] != '?')))
            n++;
    return n;
}

/* Room for another sentence: a reply never runs past two. The adult spends
 * its second sentence on the question it asks back. */
static int sm_say_room(const sm_buf *sb, int limit) {
    return sm_marks_so_far(sb) < limit;
}

/* Keep the first `cap` words of the segment, cutting at a word boundary so a
 * multi-word gloss is shortened rather than dropped. */
static void sm_cap_words(sm_buf *sb, size_t start, int cap) {
    size_t i, cut = sb->len;
    int seen = 0, inside = 0;
    for (i = start; i < sb->len; i++) {
        if (sb->buf[i] == ' ') { inside = 0; continue; }
        if (!inside) {
            inside = 1;
            if (++seen > cap) { cut = i; break; }
        }
    }
    if (cut < sb->len) {
        while (cut > start && sb->buf[cut - 1] == ' ') cut--;
        sb->len = cut;
        sb->buf[cut] = '\0';
    }
}

/* Count the words in [seg, sb->len). */
static int sm_words_in(const sm_buf *sb, size_t seg) {
    size_t i;
    int n = 1;
    if (sb->len <= seg) return 0;
    for (i = seg; i < sb->len; i++)
        if (sb->buf[i] == ' ') n++;
    return n;
}

/* Is this the seed's own word for glue? The role was induced from where the
 * word sits in what it has read; nothing here knows English. */
static int sm_is_glue(const sm_brain *b, const char *word) {
    char low[SM_GLOSS_CAP];
    size_t i, n = strlen(word);
    int id;
    if (n == 0 || n >= sizeof(low)) return 0;
    for (i = 0; i < n; i++) {
        char c = word[i];
        low[i] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
    }
    low[n] = '\0';
    id = sm_gloss_id(b, low);
    return id > 0 && b->syntax.lex[id].role == SM_ROLE_HUB;
}

/* A clause may not close on glue. "The light comes in." and "and never let
 * that." are the tells of a splicer, not of a mind: the word before the full
 * stop has to carry something. The seed's own induced roles decide which
 * words are glue, so this is not a table of English pasted into the engine. */
static void sm_trim_glue(const sm_brain *b, sm_buf *sb, size_t seg) {
    while (sm_words_in(sb, seg) > 0) {
        size_t start = sb->len, n;
        char word[SM_GLOSS_CAP];
        while (start > seg && sb->buf[start - 1] != ' ') start--;
        n = sb->len - start;
        if (n == 0 || n >= sizeof(word)) return;
        memcpy(word, sb->buf + start, n);
        word[n] = '\0';
        if (!sm_is_glue(b, word)) return;
        sb->len = start > seg ? start - 1 : seg;
        sb->buf[sb->len] = '\0';
    }
}

/* Close a clause only if it is worth a full stop. A one-word fragment is
 * rolled back rather than punctuated: better silence than "Recovers." */
static int sm_clause_done(sm_brain *b, sm_buf *sb, size_t seg, int minw, int question) {
    int n = 0;
    if (sb->len <= seg) return 0;
    sm_trim_glue(b, sb, seg);
    n = sm_words_in(sb, seg);
    if (n < minw) {
        sb->len = seg;
        sb->buf[seg] = '\0';
        return 0;
    }
    sm_punct(b, sb, seg, question);
    return 1;
}

/* Realize one thought as a sequence of clauses. Each clause is a walk the
 * seed can actually make, opened on a word whose induced role fits the slot:
 * the thing thought about, then what it does, then what it arrives at, then
 * the causal rule it holds, then a memory, then its own state, then a
 * question back. */
/* The word the seed has for how it is right now. Chosen from energy, free
 * energy, harmony and curiosity - the same dials the dashboard shows - so a
 * feeling answer is a reading of live state, not a script. */
static const char *sm_state_word(const sm_brain *b) {
    static const char *const low_energy[] = {"tired", "slow", "quiet"};
    static const char *const high_fe[] = {"uneasy", "unsettled", "restless"};
    static const char *const good[] = {"good", "well", "calm"};
    static const char *const eager[] = {"curious", "eager", "wonder"};
    static const char *const warm[] = {"warm", "glad", "content"};
    const char *const *set;
    int i, n = 3;

    if (b->meta.energy < 0.32f) set = low_energy;
    else if (b->meta.free_energy > 0.55f) set = high_fe;
    else if (b->meta.harmony > 0.62f && b->meta.curiosity > 0.55f) set = good;
    else if (b->meta.curiosity > 0.62f) set = eager;
    else set = warm;
    for (i = 0; i < n; i++)
        if (sm_gloss_id(b, set[i]) > 0) return set[i];
    return sm_mood_concept((int)b->meta.mood_id);
}

/* Who it is, answered from the record it keeps of itself: the name it was
 * given, the age it has reached, the mass it carries, and the reading of the
 * dials it holds right now. Nothing here is recalled prose. */
static void sm_compose_identity(sm_brain *b, int age, sm_buf *sb) {
    const char *stage = b->meta.stage == SM_STAGE_WOMB     ? "womb"
                        : b->meta.stage == SM_STAGE_CHILD  ? "sprout"
                        : b->meta.stage == SM_STAGE_ACADEMY ? "student"
                                                            : "graduated";
    char nm[24], num[24];
    sm_seed_name(b, nm, sizeof(nm));
    sm_fmt_num(b->meta.params, num, sizeof(num));
    if (age == SM_AGE_INFANT) {
        sm_buf_printf(sb, "%s %s?", nm, num);
        return;
    }
    sm_buf_printf(sb, "%s, %s, %s, %s parameters. ", nm, sm_speech_age_name(age), stage, num);
    if (b->seen.frames && b->seen.scene[0]) sm_buf_printf(sb, "Seeing %s. ", b->seen.scene);
    else if (b->vision.frames && b->vision.scene[0])
        sm_buf_printf(sb, "Seeing %s. ", b->vision.scene);
    if (b->proprio.companion_set) sm_buf_printf(sb, "You are %s. ", b->proprio.companion);
    sm_buf_printf(sb, "Feel %s. ", sm_state_word(b));
}

/* How it is, said from the dials: the descriptor is read off energy, free
 * energy, harmony and curiosity, and the seed's own word for it is used when
 * it has read one. Every answer that reports a state goes through here, so
 * two of them can never disagree about the same moment. */
static void sm_say_state(sm_brain *b, sm_buf *sb) {
    const char *w = sm_state_word(b);
    int fid = sm_gloss_id(b, "feel");
    int sid = sm_gloss_id(b, w);
    if (fid > 0) sm_emit_word(b, (uint32_t)fid, 0, sb);
    else sm_buf_puts(sb, "I feel");
    sm_buf_putc(sb, ' ');
    if (sid > 0) sm_emit_word(b, (uint32_t)sid, 0, sb);
    else sm_buf_puts(sb, w);
    sm_buf_puts(sb, ". ");
}

/* A question that wants a verdict gets one, decided the way the rest of its
 * life is decided: what the subject feels like to it, then the free energy it
 * is carrying, then the harmony underneath. The reading that produced it is
 * said next, so the answer is never a bare word. */
static void sm_compose_yesno(sm_brain *b, const uint32_t *cand, int nc, float fe, float harmony,
                             int age, uint32_t salt, sm_buf *sb) {
    float v = 0.0f;
    int known = 0, i, id;
    const char *word;
    for (i = 0; i < nc; i++) {
        if (cand[i] >= b->meta.lex_count || !b->lex[cand[i]].alive) continue;
        if (b->lex[cand[i]].coined) continue;
        v += b->lex[cand[i]].valence;
        known++;
    }
    if (known && v > 0.12f) word = "yes";
    else if (known && v < -0.12f) word = "no";
    else word = fe < 0.42f ? "yes" : (fe > 0.58f && harmony < 0.45f) ? "no" : "maybe";
    id = sm_gloss_id(b, word);
    if (id > 0) sm_emit_word(b, (uint32_t)id, 0, sb);
    else sm_buf_puts(sb, word);
    sm_buf_puts(sb, ". ");
    /* A child reads its dials aloud; from fluent on, the verdict and the one
     * clause about its subject are the whole answer. Two clauses, no more. */
    if (age >= SM_AGE_TODDLER && age < SM_AGE_CHILD) sm_say_state(b, sb);
    /* A verdict is about something: the subject is walked, so the same yes
     * asked about the rain and about the dark does not come out identical. */
    if (age >= SM_AGE_CHILD && nc > 0) {
        uint32_t used[8];
        int nused = 0;
        size_t seg = sb->len;
        sm_clause(b, cand, nc, cand[0], 3, 3 + (int)sm_variant(b, salt, 3), 0, salt, sb, used,
                  &nused);
        sm_punct(b, sb, seg, 0);
    }
}

/* The word a question is about: the candidate nearest the thought's anchor
 * that can lead a clause. An answer to a concrete question opens on this, so
 * asking about a wall gets an answer about a wall. */
static uint32_t sm_subject_word(const sm_brain *b, const sm_point *topic, const uint32_t *cand,
                                int nc) {
    uint32_t best = 0;
    float best_score = -1e9f;
    int i;
    for (i = 0; i < nc; i++) {
        uint32_t id = cand[i];
        float score;
        if (!sm_word_ok(b, id) || b->lex[id].coined) continue;
        if (strlen(b->lex[id].gloss) < 2 || sm_stopword(b->lex[id].gloss)) continue;
        if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;
        /* Nearest the thought's anchor wins: the encoding lifts exactly the
         * words it was asked with. A verb is what the answer says about the
         * subject, not the subject itself. */
        score = 2.0f * expf(-sm_dist(&b->lex[id].pos, topic)) + 0.3f * b->lex[id].energy;
        if (sm_lex_role(b, id) == SM_ROLE_VERB) score -= 0.35f;
        if (score > best_score) {
            best_score = score;
            best = id;
        }
    }
    return best;
}

/* A direct question about something concrete: yes/no, what, which, how, when,
 * where, who, why, or a verb-first question. These deserve an attempt at a
 * grounded answer even when nothing in memory matches, so the seed reads its
 * own room or its own rules instead of falling back to silence. */
static int sm_direct_question(const char *text) {
    static const char *const lead[] = {"what", "which", "how", "when", "where", "who", "why",
                                       "is",   "are",   "was",  "were", "do",    "does", "did",
                                       "can",  "could", "would", "will", "should", "have", "has"};
    char words[128][32];
    int nw, i, j;
    if (!text) return 0;
    nw = sm_tokenize(text, words, 128);
    for (i = 0; i < nw && i < 2; i++)
        for (j = 0; j < (int)(sizeof(lead) / sizeof(lead[0])); j++)
            if (!strcmp(words[i], lead[j])) return 1;
    return strchr(text, '?') != NULL;
}

/* A definition is asked for, not guessed: "what is a cache?" and "define a
 * cache" want the structure; "how does a cache work?" wants behaviour, and
 * the unfolded spine would answer the wrong question. */
static int sm_asks_definition(const char *text) {
    static const char *const lead[] = {"what", "define", "explain", "describe"};
    static const char *const tail[] = {"mean", "means", "meaning", "definition"};
    char words[128][32];
    int nw, i, j;
    if (!text) return 0;
    nw = sm_tokenize(text, words, 128);
    if (nw < 2) return 0;
    for (i = 0; i < nw && i < 3; i++)
        for (j = 0; j < (int)(sizeof(lead) / sizeof(lead[0])); j++)
            if (!strcmp(words[i], lead[j])) return 1;
    for (i = 0; i < nw; i++)
        for (j = 0; j < (int)(sizeof(tail) / sizeof(tail[0])); j++)
            if (!strcmp(words[i], tail[j])) return 1;
    return 0;
}

/* One sentence, grounded in what the body measured or what the seed has
 * learned to be true: the strongest rule it holds, else the room as its eyes
 * and ears report it. Used when a concrete question leaves nothing to recall,
 * so a question is answered rather than met with silence. */
static void sm_grounded_answer(sm_brain *b, const uint32_t *cand, int nc, sm_buf *sb) {
    uint32_t rc = 0, re = 0, rs = 0;
    const char *pred = NULL;
    int pid, subj = 0;
    size_t seg = sb->len;

    if (b->meta.rule_count && sm_best_rule(b, (const int *)cand, nc, &rc, &re, &rs) &&
        sm_word_ok(b, rc)) {
        sm_emit_word(b, rc, 1, sb);
        sm_buf_putc(sb, ' ');
        sm_emit_word(b, re, 1, sb);
        sm_punct(b, sb, seg, 0);
        return;
    }
    if (b->vision.stranger) pred = "strange";
    else if (b->audio.energy < 0.22f) pred = "quiet";
    else if (b->audio.energy > 0.72f) pred = "loud";
    else if (b->seen.depth > 0.45f) pred = "deep";
    else if (b->seen.novelty > 0.32f) pred = "new";
    else pred = b->seen.detail > 0.50f ? "bright" : "dim";
    if (nc > 0 && cand[0] > 0 && cand[0] < b->meta.lex_count && b->lex[cand[0]].gloss[0])
        subj = (int)cand[0];
    if (subj > 0) {
        sm_buf_puts(sb, "The ");
        sm_emit_word(b, (uint32_t)subj, 0, sb);
    } else {
        sm_buf_puts(sb, "It");
    }
    sm_buf_puts(sb, " is ");
    pid = sm_gloss_id(b, pred);
    if (pid > 0) sm_emit_word(b, (uint32_t)pid, 0, sb);
    else sm_buf_puts(sb, pred);
    sm_punct(b, sb, seg, 0);
}

static void sm_say_thought(sm_brain *b, const uint32_t *cand, int nc, int age, int intent,
                           uint32_t salt, int direct, sm_buf *sb) {
    sm_point topic;
    float gate, coh_acc = 0.0f;
    int coh_n = 0;
    uint32_t used[32];
    int nused = 0, adult = age >= SM_AGE_ADULT, i;
    uint32_t last = 0, s = 0, conn = 0;
    size_t seg;
    int maxw = adult ? 10 : 7;
    /* A greeting is a hello plus one warm line, whatever the age. */
    int body_room = intent == SM_INTENT_GREET ? 2 : (adult ? 1 : 2);
    /* A reply is one thought said once: at most two sentences after whatever
     * the caller already wrote, each anchored to the question's own subject.
     * The adult spends its second sentence on the question it asks back. */
    int marks0 = sm_marks_so_far(sb);

    sm_utter_reset(b);
    sm_recent_snapshot(b);
    sm_topic_anchor(b, cand, (int)nc, &topic);
    gate = sm_topic_gate(b, cand, nc, &topic);

    /* A greeting, in the seed's own word for it, when it has read one. */
    if (intent == SM_INTENT_GREET && sm_say_room(sb, 2)) {
        int hi = sm_gloss_id(b, "hello");
        if (!hi) hi = sm_gloss_id(b, "morning");
        if (hi > 0 && !sm_used_has(used, nused, (uint32_t)hi)) {
            seg = sb->len;
            /* A hello is never one dry word: it is walked to at least two. */
            sm_clause(b, cand, nc, (uint32_t)hi, 2, 5, 0, salt + 41u, sb, used, &nused);
            if (sb->len > seg) {
                last = (uint32_t)hi;
                if (nused < 16) used[nused++] = (uint32_t)hi;
                sm_clause_done(b, sb, seg, 1, 0);
            }
        }
    }

    /* A question it carried across a night, or one the night answered: the
     * seed brings it up itself, in its own words, when you come back. */
    if (intent == SM_INTENT_GREET && b->meta.params >= 1000000000000ull && sm_say_room(sb, 2)) {
        uint32_t q = 0;
        if (sm_intention_pick(b, &q)) {
            sm_point qp;
            float qgate;
            uint32_t qid[1];
            int qi;
            qid[0] = q;
            sm_topic_anchor(b, qid, 1, &qp);
            qgate = sm_topic_gate(b, qid, 1, &qp);
            if (!sm_used_has(used, nused, q)) {
                seg = sb->len;
                if (sm_say_clause(b, &qp, qgate, q, adult ? 6 : 5, 0, sb, used, &nused, &last) > 0)
                    sm_clause_done(b, sb, seg, 2, 0);
            }
            for (qi = 0; qi < (int)SM_INTENTIONS; qi++)
                if (b->intentions[qi].alive && b->intentions[qi].target == q) {
                    b->intentions[qi].shared = 1;
                    b->intention_shared++;
                }
        }
    }

    /* A feeling question is answered from the live dials: "Feel <state> ...",
     * where the descriptor is read off energy, free energy, harmony and
     * curiosity, and the rest of the clause is a walk the seed has read. */
    if (intent == SM_INTENT_FEELING && sm_say_room(sb, 2)) {
        int sid = sm_gloss_id(b, sm_state_word(b));
        sm_say_state(b, sb);
        if (sid > 0 && nused < 16) used[nused++] = (uint32_t)sid;
        last = sid > 0 ? (uint32_t)sid : last;
    }

    /* Its own state, in the concept it has for that mood. A feeling question
     * gets it too: "feel good" is a dial reading, the mood concept is what
     * that reading means to the seed. */
    if (sm_say_room(sb, 2) &&
        (intent == SM_INTENT_FEELING || intent == SM_INTENT_GREET ||
         (!direct && (intent == SM_INTENT_PERSONAL ||
                      (adult && sm_variant(b, salt + 53u, 2u) == 0))))) {
        int mc = sm_gloss_id(b, sm_mood_concept((int)b->meta.mood_id));
        if (mc > 0 && !sm_used_has(used, nused, (uint32_t)mc) &&
            !sm_same_word(b, last, (uint32_t)mc)) {
            seg = sb->len;
            if (sm_say_clause(b, &topic, gate, (uint32_t)mc, adult ? 7 : 5, 0, sb, used, &nused,
                              &last) > 0)
                sm_clause_done(b, sb, seg, 3, 0);
            if (sb->len == seg) {
                /* The walk around the mood came back empty; the mood itself
                 * is still the answer, so it is named plainly. */
                sm_emit_word(b, (uint32_t)mc, 0, sb);
                sm_punct(b, sb, seg, 0);
            }
        } else if (intent == SM_INTENT_GREET && sm_say_room(sb, 2)) {
            /* No concept for this mood yet: the greeting still says how it is. */
            sm_say_state(b, sb);
        }
    }

    /* The thought's subject, then what it does, in one clause. */
    if (sm_say_room(sb, body_room)) {
        s = sm_open_clause(b, &topic, gate, SM_FROLE_ENTITY, cand, nc, used, nused, salt, last);
        if (direct && intent != SM_INTENT_FEELING) {
            uint32_t subj = sm_subject_word(b, &topic, cand, nc);
            if (subj && subj != s) s = subj;
        }
        if (s) {
            seg = sb->len;
            sm_say_clause(b, &topic, gate, s, maxw, 0, sb, used, &nused, &last);
            sm_clause_done(b, sb, seg, 3, 0);
        }
    }

    /* The causal rule the seed holds, opened by a connector it has read at the
     * head of a clause, so the second sentence reasons instead of listing. */
    if (sm_say_room(sb, body_room) && b->meta.rule_count) {
        uint32_t rc = 0, re = 0, rs = 0;
        if (sm_best_rule(b, (const int *)cand, nc, &rc, &re, &rs)) {
            conn = sm_pick_connector(b, &topic, used, nused, salt + 3u, last);
            seg = sb->len;
            if (conn && sm_say_room(sb, body_room)) {
                sm_say_clause(b, &topic, gate, conn, 5 + (int)sm_variant(b, salt + 5u, 4u), 0, sb,
                              used, &nused, &last);
                sm_clause_done(b, sb, seg, 3, 0);
            }
            if (sm_say_room(sb, body_room) && rc && !sm_used_has(used, nused, rc) &&
                !sm_same_word(b, last, rc) && sm_utter_opened(b, rc) != 2) {
                seg = sb->len;
                if (sm_say_clause(b, &topic, gate, rc, 5 + (int)sm_variant(b, salt + 7u, 4u), 0, sb,
                                  used, &nused, &last) > 0) {
                    if (re && !sm_used_has(used, nused, re) && sm_linked(b, last, re)) {
                        sm_buf_putc(sb, ' ');
                        sm_emit_word(b, re, 0, sb);
                        last = re;
                    }
                    sm_clause_done(b, sb, seg, 3, 0);
                }
            }
        }
    }

    /* The settled inner monologue, said out loud: the last steps it worked
     * through are what the thought turned into. */
    if (sm_say_room(sb, body_room) && b->wm_len >= 3) {
        uint32_t k;
        int said = 0, pass;
        /* The settled inner monologue, said aloud. Its steps stay closer to
         * the thought than a fresh walk does (0.8 of the topic gate), because
         * these are the words the mind actually worked through. The first
         * pass refuses a word that already opened a clause; the second takes
         * one only if the chain offers nothing else. */
        float wgate = 0.8f * gate;
        for (pass = 0; pass < 2 && said < 2; pass++)
        for (k = 1; k < b->wm_len && said < 2; k++) {
            uint32_t id = b->wm_chain[k];
            if (id >= b->meta.lex_count || !b->lex[id].alive) continue;
            if (sm_used_has(used, nused, id) || sm_same_word(b, last, id)) continue;
            if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;
            if (pass == 0 && sm_utter_opened(b, id)) continue;
            if (sm_dist(&b->lex[id].pos, &topic) > wgate) continue;
            seg = sb->len;
            if (sm_say_clause(b, &topic, wgate, id, 5 + (int)sm_variant(b, salt + 61u + k, 4u), 0,
                              sb, used, &nused, &last) > 0 &&
                sm_clause_done(b, sb, seg, 2, 0))
                said++;
        }
    }

    /* A cortex memory, woven as a clause instead of appended as a label. */
    if (sm_say_room(sb, body_room) && b->cortex && sm_cortex_awake((sm_cortex *)b->cortex)) {
        char label[24];
        uint32_t cids[4];
        int cn = sm_cortex_pick((sm_cortex *)b->cortex, salt + 23u, label, sizeof(label), cids, 4);
        int pass, done = 0;
        for (pass = 0; pass < 2 && !done; pass++)
        for (i = 0; i < cn; i++) {
            uint32_t id = cids[i];
            if (!sm_word_ok(b, id) || b->lex[id].coined) continue;
            if (strlen(b->lex[id].gloss) < 3 || sm_stopword(b->lex[id].gloss)) continue;
            if (sm_used_has(used, nused, id) || sm_same_word(b, last, id)) continue;
            if (sm_recent_uses(b, id) >= 2) continue;          /* not last turn's memory */
            if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;   /* memories name things */
            if (pass == 0 && sm_utter_opened(b, id)) continue; /* not a repeated opener */
            if (sm_dist(&b->lex[id].pos, &topic) > gate) continue;
            seg = sb->len;
            if (sm_say_clause(b, &topic, gate, id, 5 + (int)sm_variant(b, salt + 29u, 4u), 0, sb,
                              used, &nused, &last) > 0
                && sm_clause_done(b, sb, seg, 3, 0)) {
                done = 1;
                break;
            }
        }
    }

    /* A grown seed reasons to a question of its own; a fluent one only when
     * its answer came out thin. Never a third sentence. */
    if (sm_say_room(sb, 2) && (adult || sm_variant(b, salt + 31u, 2u) == 0)) {
        int wh = sm_gloss_id(b, "why");
        if (!wh) wh = sm_gloss_id(b, "how");
        if (!wh) wh = sm_gloss_id(b, "what");
        seg = sb->len;
        if (wh > 0 && !sm_used_has(used, nused, (uint32_t)wh)) {
            if (sm_say_clause(b, &topic, gate, (uint32_t)wh,
                              (adult ? 6 : 4) + (int)sm_variant(b, salt + 37u, 4u), 0, sb, used,
                              &nused, &last) > 0)
                sm_clause_done(b, sb, seg, 2, 1);
        } else {
            uint32_t q = sm_open_clause(b, &topic, gate, SM_FROLE_ENTITY, cand, nc, used, nused,
                                        salt + 41u, last);
            if (q && sm_say_clause(b, &topic, gate, q, 4 + (int)sm_variant(b, salt + 43u, 4u), 0,
                                   sb, used, &nused, &last) > 0)
                sm_clause_done(b, sb, seg, 2, 1);
        }
        if (sb->len == seg && wh > 0) {
            /* Nothing else was available: still turn the thought outward. */
            sm_buf_putc(sb, ' ');
            sm_emit_word(b, (uint32_t)wh, 0, sb);
            sm_punct(b, sb, seg, 1);
        }
    }

    /* A hello on its own is not a greeting. When every walk came back empty
     * the seed still says how it is - the one line it can always say - so a
     * thin lexicon never reduces a greeting to a bare word. */
    if (intent == SM_INTENT_GREET && sm_marks_so_far(sb) <= marks0 + 1 && sm_say_room(sb, 2))
        sm_say_state(b, sb);

    /* An adult always turns the thought outward: if nothing else asked back,
     * the question word closes the reply. */
    if (adult && sm_marks_so_far(sb) == marks0 + 1 && sb->len &&
        sb->buf[sb->len - 1] != '?') {
        int wh = sm_gloss_id(b, "why");
        if (!wh) wh = sm_gloss_id(b, "how");
        if (!wh) wh = sm_gloss_id(b, "what");
        if (wh > 0) {
            seg = sb->len;
            sm_buf_putc(sb, ' ');
            sm_emit_word(b, (uint32_t)wh, 0, sb);
            sm_punct(b, sb, seg, 1);
        }
    }

    /* A concrete question with nothing recalled still gets a grounded
     * sentence rather than the silence of a symbol that decodes to nothing. */
    if (sm_marks_so_far(sb) == marks0 && direct) sm_grounded_answer(b, cand, nc, sb);

    /* Coherence: how tightly the words said sat around the thought's anchor. */
    for (i = 0; i < nused; i++) {
        uint32_t id = used[i];
        if (sm_lex_role(b, id) == SM_ROLE_HUB) continue;
        coh_acc += expf(-sm_dist(&b->lex[id].pos, &topic) / gate);
        coh_n++;
    }
    b->syntax.last_coherence = coh_n ? coh_acc / (float)coh_n : 0.0f;
    b->syntax.topic_pull = 0.85f * b->syntax.topic_pull + 0.15f * b->syntax.last_coherence;
    /* Remember what opened this reply so the next one does not open the same. */
    sm_utter_carry(b);
}

/* Not called any more: the composer used to stand in for the speaking region
 * when its decode failed the self-judgment. Kept compiled out of the reply
 * path so no fallback sentence can reach a companion under any configuration. */
__attribute__((unused))
static void sm_compose_age(sm_brain *b, const int *ids, int n, int accepted, float fe,
                           float harmony, int intent, uint32_t salt, int direct, sm_buf *sb) {
    uint32_t cand[12];
    int nc = sm_candidates(b, ids, n, cand, 12);
    int age = sm_speech_age(b);
    uint32_t used[12];
    int nused = 0;
    size_t start, seg0 = sb->len;

    if (!accepted) {
        sm_compose_refusal(b, cand, nc, fe, harmony, age, salt, sb);
        return;
    }
    if (intent == SM_INTENT_SELF) {
        sm_compose_self(b, age, sb);
        return;
    }
    if (intent == SM_INTENT_IDENTITY) {
        sm_compose_identity(b, age, sb);
        return;
    }
    if (intent == SM_INTENT_YESNO) {
        sm_compose_yesno(b, cand, nc, fe, harmony, age, salt, sb);
        return;
    }
    start = sb->len;

    /* When the speaking model has nothing to say to a greeting or a question
     * about how the seed is, the fallback is a clean greeting and its own
     * state read off the dials. It must never string focus words together
     * into "Hey energy?" - that reads as broken speech, not as shyness. */
    if (age >= SM_AGE_INFANT && (intent == SM_INTENT_GREET || intent == SM_INTENT_FEELING)) {
        if (intent == SM_INTENT_GREET) {
            if (b->proprio.companion_set) sm_buf_printf(sb, "%s. ", b->proprio.companion);
            if (b->proprio.returning) sm_buf_puts(sb, "You return. ");
            sm_buf_puts(sb, "Hello. ");
        }
        sm_say_state(b, sb);
        return;
    }
    if (nc == 0) {
        /* Nothing to recall. A concrete question still gets an answer built
         * from the room and the rules; anything else stays quiet. */
        if (direct) {
            sm_grounded_answer(b, cand, nc, sb);
            return;
        }
        if (sb->len == seg0) sm_buf_puts(sb, "\xe2\x9f\x82");
        return;
    }

    /* When the visitor's words leave nothing to work with, the seed speaks
     * from what it is holding rather than repeat the one word it has. */
    if (nc <= 1 && age >= SM_AGE_TODDLER) {
        uint32_t own[12];
        int nown = sm_candidates_self(b, own, 12);
        if (nown > nc) {
            nc = nown;
            memcpy(cand, own, sizeof(uint32_t) * (size_t)nown);
        }
    }

    if (age == SM_AGE_INFANT) {
        /* An infant babbles in its own symbols. It does not repeat the
         * visitor back: the glyph it coined and what it is holding in focus
         * are the whole of its vocabulary, and that is what it offers. */
        uint32_t own[12];
        int nown = sm_candidates_self(b, own, 12);
        int words = 2 + (int)sm_variant(b, salt, 5);
        int i;
        if (nown > 0) {
            nc = nown;
            memcpy(cand, own, sizeof(uint32_t) * (size_t)nown);
        }
        if (words > nc && nc > 1) words = nc;
        if (nc == 1) words = 2;
        for (i = 0; i < words; i++) {
            uint32_t idx = (sm_variant(b, salt + (uint32_t)i * 7u, (uint32_t)nc) +
                            (uint32_t)i) % (uint32_t)nc;
            int guard = 0;
            while ((sm_used_has(used, nused, cand[idx]) ||
                    strlen(b->lex[cand[idx]].gloss) < 2) && guard++ < nc)
                idx = (idx + 1u) % (uint32_t)nc;
            if (i) sm_buf_putc(sb, ' ');
            sm_emit_word(b, cand[idx], 1, sb);
            if (nused < 12) used[nused++] = cand[idx];
        }
        /* A coined symbol may gloss as a whole phrase: the infant still says
         * at most eight words. The cut keeps the opening words, because a
         * single long gloss would otherwise be trimmed down to one. */
        sm_cap_words(sb, start, 8);
        /* An infant never offers a single word: if the cap left one, it adds
         * the next symbol it is holding. */
        if (sm_words_in(sb, start) < 2 && nc > 0) {
            uint32_t idx = (sm_variant(b, salt + 91u, (uint32_t)nc) + 1u) % (uint32_t)nc;
            sm_buf_putc(sb, ' ');
            sm_emit_word(b, cand[idx], 1, sb);
        }
        sm_punct(b, sb, start, 1);
        return;
    }

    if (age == SM_AGE_TODDLER) {
        int maxw = 5 + (int)sm_variant(b, salt, 5);
        /* A feeling question is answered from the dials at every age: the
         * babbling that follows is what it is holding, not the answer. */
        if (intent == SM_INTENT_FEELING) {
            sm_say_state(b, sb);
            start = sb->len;
        }
        uint32_t s = sm_pick_start(b, cand, nc, used, nused, salt + 3u);
        sm_clause(b, cand, nc, s, 3, maxw, 1, salt + 3u, sb, used, &nused);
        sm_punct(b, sb, start, b->meta.mood_id == SM_MOOD_CURIOUS);
        return;
    }

    if (age == SM_AGE_CHILD) {
        int maxw = 6 + (int)sm_variant(b, salt, 7);
        uint32_t s = sm_pick_start(b, cand, nc, used, nused, salt);
        size_t s2;
        sm_clause(b, cand, nc, s, 3, maxw, 1, salt, sb, used, &nused);
        sm_punct(b, sb, start, 0);
        s2 = sb->len;
        if (sm_variant(b, salt + 5u, 2u) == 0) {
            uint32_t why = (uint32_t)sm_gloss_id(b, "why");
            if (why) {
                sm_emit_word(b, why, 0, sb);
                sm_buf_putc(sb, ' ');
            }
        }
        {
            uint32_t q = sm_pick_start(b, cand, nc, used, nused, salt + 11u);
            sm_clause(b, cand, nc, q, 3, 3 + (int)sm_variant(b, salt + 13u, 5), 1, salt + 11u, sb,
                      used, &nused);
        }
        sm_punct(b, sb, s2, 1);
        if (b->meta.rule_count && sm_variant(b, salt + 17u, 2u) == 0) {
            uint32_t rc = 0, re = 0, rs = 0;
            if (sm_best_rule(b, (const int *)cand, nc, &rc, &re, &rs)) {
                size_t s3 = sb->len;
                sm_emit_word(b, rc, 1, sb);
                sm_buf_putc(sb, ' ');
                sm_emit_word(b, re, 1, sb);
                sm_punct(b, sb, s3, 0);
            }
        }
        return;
    }

    /* Fluent and adult: the two-stage generator. A thought frame is assembled
     * in Mentalese from the topic, the strongest rule, the strongest memory
     * and the live mood, then each slot is realized as a clause whose words
     * and glue come from the syntax this seed induced by reading. Age only
     * widens the room and adds the closing question. */
    sm_say_thought(b, cand, nc, age, intent, salt, direct, sb);
}

static void sm_text_norm(const char *in, char *out, size_t cap) {
    size_t o = 0;
    int space = 0;
    for (; *in && o + 1 < cap; in++) {
        unsigned char c = (unsigned char)*in;
        if (isalnum(c)) {
            out[o++] = (char)tolower(c);
            space = 0;
        } else if (!space && o) {
            out[o++] = ' ';
            space = 1;
        }
    }
    out[o] = '\0';
}

/* Does this reply just parrot the user back? A whole answer said back in the
 * user's order is one, however short; in a longer answer any four-word run is.
 * Three shared words are not a parrot - a seed that answers "the sun is warm"
 * to a question about the sun is talking, not repeating. */
static int sm_echoes(const char *reply, const char *said) {
    char r[512], s2[1024], win[80];
    size_t n, i = 0;
    if (!said || !*said) return 0;
    sm_text_norm(reply, r, sizeof(r));
    sm_text_norm(said, s2, sizeof(s2));
    n = strlen(r);
    /* "Hey." is the same word as "hey": the full stop a sentence wears does
     * not turn an echo into an answer. */
    while (n && !isalnum((unsigned char)r[n - 1])) r[--n] = '\0';
    if (n && strstr(s2, r)) return 1;
    while (i < n) {
        size_t j = i, count = 0, end = i;
        while (j < n && count < 4) {
            while (j < n && r[j] != ' ') j++;
            end = j;
            count++;
            if (j < n) j++;
        }
        if (count == 4 && end > i && end - i >= 12 && end - i < sizeof(win)) {
            snprintf(win, sizeof(win), "%.*s", (int)(end - i), r + i);
            if (strstr(s2, win)) return 1;
        }
        while (i < n && r[i] != ' ') i++;
        if (i < n) i++;
    }
    return 0;
}

/* Count words said twice in a row. Zero is the target: a stutter is the
 * visible symptom of a decoder that has lost the thread. */
static int sm_consecutive_repeats(const char *reply) {
    char words[96][32];
    int n = sm_tokenize(reply, words, 96), i, rep = 0;
    for (i = 1; i < n; i++)
        if (!strcmp(words[i], words[i - 1])) rep++;
    return rep;
}

/* Build a reply, re-rolling until it is neither a recent repeat nor an echo. */
/* A seed must never say a word twice back to back. Collapsing a stutter in
 * place is the last line of defence for every age and every composer. */
static void sm_dedupe_words(char *s) {
    size_t n = strlen(s), i = 0;
    char prev[32] = "";
    while (i < n) {
        size_t start, end, back;
        char w[32];
        size_t wl = 0;
        while (i < n && isspace((unsigned char)s[i])) i++;
        start = i;
        while (i < n && !isspace((unsigned char)s[i])) {
            unsigned char c = (unsigned char)s[i];
            if (wl < sizeof(w) - 1 && (isalnum(c) || c >= 0x80)) w[wl++] = (char)tolower(c);
            i++;
        }
        end = i;
        if (end == start) break;
        w[wl] = '\0';
        /* A new sentence may legitimately repeat the last one. */
        back = start;
        while (back > 0 && isspace((unsigned char)s[back - 1])) back--;
        if (back > 0 && strchr(".!?", s[back - 1])) prev[0] = '\0';
        if (wl && !strcmp(w, prev)) {
            size_t cut = start;
            while (cut > 0 && isspace((unsigned char)s[cut - 1])) cut--;
            memmove(s + cut, s + end, n - end + 1);
            n -= end - cut;
            i = cut;
            continue;
        }
        if (wl) snprintf(prev, sizeof(prev), "%s", w);
    }
}

/* A finished reply may not end on a function word. Clauses strip their own
 * tails, but a reply can also end on a fragment appended outside a clause
 * ("... curiosity matter to"); this is the boundary that guarantees it. */
static void sm_trim_tail(char *s) {
    int guard;
    for (guard = 0; guard < 4; guard++) {
        size_t len = strlen(s), end, start;
        char tok[SM_GLOSS_CAP];
        char term = 0;
        size_t i;
        if (!len) return;
        end = len;
        while (end > 0 && (s[end - 1] == '.' || s[end - 1] == '?' || s[end - 1] == '!')) {
            if (!term) term = s[end - 1];
            end--;
        }
        while (end > 0 && s[end - 1] == ' ') end--;
        start = end;
        while (start > 0 && s[start - 1] != ' ') start--;
        if (end <= start || end - start >= sizeof(tok)) return;
        for (i = 0; i < end - start; i++) tok[i] = (char)tolower((unsigned char)s[start + i]);
        tok[end - start] = '\0';
        if (!sm_tail_glue(tok)) return;
        s[start] = '\0';
        while (start > 0 && s[start - 1] == ' ') s[--start] = '\0';
        if (term) {
            size_t l = strlen(s);
            if (l + 1 < 4096) {
                s[l] = term;
                s[l + 1] = '\0';
            }
        }
        if (start == 0) return;
    }
}

/* ------------------------------------------------------- spoken surface --
 * The reply is the one place a seed speaks English. Its invented symbols are
 * its inner language: they belong in the thought stream, the lexicon and the
 * bond, and they must never be the first thing a person reads. A symbol token
 * is translated to the gloss it stands for, and dropped when it has none; a
 * sentence that opens on one opens on the word behind it instead. */
static int sm_symbol_kind(const sm_brain *b, const char *tok, char *gloss, size_t cap) {
    size_t len = strlen(tok), core = len;
    uint32_t i;
    int foreign = 0;
    while (core && strchr(".,!?;:", tok[core - 1])) core--;
    if (!core) return 0;
    for (i = 1; i < b->meta.lex_count; i++) {
        const sm_lexeme *lx = &b->lex[i];
        if (!lx->alive || !lx->coined || !lx->glyph[0]) continue;
        if (strlen(lx->glyph) == core && !strncmp(lx->glyph, tok, core)) {
            sm_speak_gloss(b, i, gloss, cap);
            return gloss[0] ? 1 : 2;
        }
    }
    for (i = 0; i < core; i++)
        if ((unsigned char)tok[i] >= 0x80) foreign = 1;
    return foreign ? 2 : 0;
}

static void sm_speak_surface(sm_brain *b, char *s) {
    char out[SM_REPLY_CAP];
    size_t n = strlen(s), i = 0, o = 0;
    while (i < n) {
        size_t start, end;
        char tok[64], gloss[SM_GLOSS_CAP];
        int kind;
        while (i < n && s[i] == ' ') i++;
        start = i;
        while (i < n && s[i] != ' ') i++;
        end = i;
        if (end == start) break;
        snprintf(tok, sizeof(tok), "%.*s", (int)(end - start), s + start);
        kind = sm_symbol_kind(b, tok, gloss, sizeof(gloss));
        if (kind == 2) continue;             /* a symbol with no English behind it */
        if (kind == 1) {
            o += (size_t)snprintf(out + o, sizeof(out) - o, "%s%s", o ? " " : "", gloss);
        } else {
            o += (size_t)snprintf(out + o, sizeof(out) - o, "%s%s", o ? " " : "", tok);
        }
        if (o >= sizeof(out) - 1) { o = sizeof(out) - 1; break; }
    }
    out[o] = '\0';
    if (!o) {
        /* Nothing speakable survived: say the quietest true thing it has. */
        int q = sm_gloss_id(b, "quiet");
        if (!q) q = sm_gloss_id(b, "unknown");
        if (q > 0) sm_speak_gloss(b, (uint32_t)q, out, sizeof(out));
        if (!out[0]) snprintf(out, sizeof(out), "hmm");
    }
    /* " ." left behind by a dropped symbol is not punctuation. */
    for (i = 0; out[i]; i++)
        if (out[i] == ' ' && (out[i + 1] == '.' || out[i + 1] == '?' || out[i + 1] == '!')) {
            memmove(out + i, out + i + 1, strlen(out + i));
            i--;
        }
    for (i = 0; out[i]; i++)
        if (out[i] == '.' || out[i] == '?' || out[i] == '!') {
            size_t k = i + 1;
            while (out[k] == ' ') k++;
            sm_capitalize(out + k);
        }
    sm_capitalize(out);
    n = strlen(out);
    if (n && !strchr(".!?", out[n - 1])) snprintf(out + n, sizeof(out) - n, ".");
    snprintf(s, SM_REPLY_CAP, "%s", out);
}

/* Speak through the predictive core: a continuation decoded from the live
 * context, then a question the model asks back. Only used once the model has
 * read enough to be worth listening to; the composer is the fallback, never a
 * cage. Returns 1 when it produced a reply of its own. */
static int sm_reply_source = 0; /* 1 when the last reply came from the core */
static int sm_reply_held = 0;   /* 1 when a decoded reply was judged not worth saying */
static float sm_reply_loss = 0.0f; /* the judge's loss on the accepted reply */

int sm_last_reply_source(void) { return sm_reply_source; }
int sm_last_reply_held(void) { return sm_reply_held; }
float sm_last_reply_loss(void) { return sm_reply_loss; }

/* A decoded sentence is worth speaking when it reads as a sentence: enough
 * words to carry a subject and a predicate, at least one word the user did
 * not just supply, and never the user's own greeting handed back with a
 * question mark. `min_words` is 3 for an answer and 2 for a follow-up
 * question. */
/* A greeting is short by nature: "hello, how are you?" carries one content
 * word and is still exactly the right thing to say. It is judged by whether it
 * greets and turns to the companion, not by the statement rule. */
/* Spoken punctuation: no space before a mark, no double space, and the reply
 * starts on a word. "the food . i am ..." is a broken fragment, not a reply. */
static int sm_reply_clean(const char *s) {
    int i, letters = 0;
    if (!s) return 0;
    while (*s == ' ') s++;
    if (!isalnum((unsigned char)*s)) return 0;
    for (i = 0; s[i]; i++) {
        if (isalpha((unsigned char)s[i])) letters++;
        if (s[i] == ' ' && s[i + 1] && strchr(".,;:!?", s[i + 1])) return 0;
        if (s[i] == ' ' && s[i + 1] == ' ') return 0;
    }
    return letters >= 1;
}

static int sm_greeting_ok(const char *reply) {
    static const char *const opengreet[] = {"hello", "hey", "hi", "morning", "afternoon",
                                             "evening", "welcome", "glad", "nice", "back",
                                             "again"};
    static const char *const good_next[] = {"morning", "afternoon", "evening", "day",
                                           "night", "to"};
    char w[48][32];
    int n = sm_tokenize(reply ? reply : "", w, 48), i;
    if (n < 1) return 0;
    /* The greeting has to open the reply. "The afternoon ..." does not: the
     * time-of-day word only greets when the reply opens with it or with "good". */
    for (i = 0; i < (int)(sizeof(opengreet) / sizeof(opengreet[0])); i++)
        if (!strcmp(w[0], opengreet[i])) return 1;
    if (!strcmp(w[0], "good")) {
        if (n == 1) return 1;
        for (i = 0; i < (int)(sizeof(good_next) / sizeof(good_next[0])); i++)
            if (!strcmp(w[1], good_next[i])) return 1;
    }
    return 0;
}

/* A spoken line should not ramble, stutter or carry a word longer than any
 * word the corpus gave it. These are shape checks, not a judge of truth: the
 * decoding loss below is what ranks candidates, this rejects clear damage. */
static int sm_reply_fluent(const char *s) {
    char w[48][32];
    int n = sm_tokenize(s ? s : "", w, 48), i, j;
    if (n < 1 || n > 32) return 0;
    if (sm_consecutive_repeats(s)) return 0;
    for (i = 0; i < n; i++) {
        int same = 0;
        if (strlen(w[i]) > 24) return 0;
        for (j = 0; j < n; j++)
            if (i != j && !strcmp(w[i], w[j])) same++;
        if (!sm_stopword(w[i]) && same >= 2) return 0;
    }
    return 1;
}

static int sm_reply_holds(const char *reply, const char *said, int min_words) {
    char w[48][32], s2[64][32];
    int n = sm_tokenize(reply ? reply : "", w, 48);
    int ns = sm_tokenize(said ? said : "", s2, 64);
    int i, j, content = 0, fresh = 0, verbs = 0;
    if (n < min_words) return 0;
    for (i = 0; i < n; i++) {
        int echoed = 0;
        if (sm_stopword(w[i])) continue;
        content++;
        for (j = 0; j < ns; j++)
            if (!strcmp(w[i], s2[j])) {
                echoed = 1;
                break;
            }
        if (!echoed) fresh++;
        /* A copula or a common verb is what makes the rest of the words a
         * statement rather than a list. */
        if (!strcmp(w[i], "is") || !strcmp(w[i], "are") || !strcmp(w[i], "was") ||
            !strcmp(w[i], "has") || !strcmp(w[i], "have") || !strcmp(w[i], "can") ||
            !strcmp(w[i], "does") || !strcmp(w[i], "means") || !strcmp(w[i], "works") ||
            !strcmp(w[i], "keeps") || !strcmp(w[i], "stores") || !strcmp(w[i], "maps") ||
            !strcmp(w[i], "grows") || !strcmp(w[i], "learns") || !strcmp(w[i], "reads") ||
            !strcmp(w[i], "needs") || !strcmp(w[i], "makes") || !strcmp(w[i], "takes") ||
            !strcmp(w[i], "gives") || !strcmp(w[i], "shows") || !strcmp(w[i], "holds") ||
            !strcmp(w[i], "moves") || !strcmp(w[i], "turns") || !strcmp(w[i], "adds") ||
            !strcmp(w[i], "solves") || !strcmp(w[i], "writes") || !strcmp(w[i], "finds"))
            verbs++;
    }
    /* The same words back, with a question mark, is not a thought, and a
     * list of content words with no verb is not a sentence. */
    if (content < 2 || fresh < 1) return 0;
    if (verbs == 0 && content < 3) return 0;
    return 1;
}

/* A closing question is judged by a looser rule than a statement: it needs a
 * question mark (already forced on), a word that carries meaning, and it must
 * not be the prompt handed back. "Why cache?" is a real thing for a young
 * mind to ask; requiring a verb would throw it away. */
static int sm_reply_asks(const char *second, const char *said) {
    char w[48][32];
    int n, i, content = 0;
    if (!second || !*second) return 0;
    if (second[strlen(second) - 1] != '?') return 0;
    n = sm_tokenize(second, w, 48);
    if (n < 2 || n > 24) return 0;
    for (i = 0; i < n; i++)
        if (!sm_stopword(w[i])) content++;
    if (content < 1) return 0;
    /* The prompt handed back with a question mark is not a question. */
    return !(said && *said && sm_echoes(second, said));
}

/* What the seed has actually retrieved about the thought it is answering:
 * the concepts in focus, the strongest causal rule among them, and the value
 * basin the thought landed nearest. The decoder is conditioned on these, so
 * an answer draws on what the seed knows instead of on whatever it read
 * last. */
/* ---------------------------------------------------- folded introspection
 * The seed reads its own weights. No signal is pushed through a stack of
 * filters to find out what a concept means: the folded unit carries its role,
 * its relations, its circuit and its stiffness, so the thought is assembled by
 * lookup. */

static const char *sm_fold_gloss(void *ctx, uint32_t id) {
    const sm_brain *b = (const sm_brain *)ctx;
    if (!b || id == 0 || id >= b->meta.lex_count) return NULL;
    return b->lex[id].gloss;
}

static void sm_fold_lex_for(const sm_brain *b, sm_fold_lex *lex) {
    lex->text = sm_fold_gloss;
    lex->ctx = (void *)b;
}

void sm_fold_lex_brain(const sm_brain *b, sm_fold_lex *lex) { sm_fold_lex_for(b, lex); }

int sm_unfold_thought(sm_brain *b, const sm_spine *sp, char *out, size_t cap) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    sm_fold_lex lex;
    if (!f || !sp) return 0;
    sm_fold_lex_for(b, &lex);
    return sm_fold_unfold(f, &lex, sp, out, cap);
}

int sm_introspect_circuit(sm_brain *b, uint32_t concept, sm_spine *out) {
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    sm_fold_lex lex;
    if (!f || !out) return 0;
    sm_fold_lex_for(b, &lex);
    return sm_fold_spine(f, concept, &lex, out);
}

/* The strongest thought held by any concept in focus. Ties go to the concept
 * with the stiffer weight: the seed trusts what it has confirmed. */
static int sm_spine_best(const sm_brain *b, const int *ids, int n, sm_spine *sp) {
    sm_spine best;
    int i, got = 0;
    memset(&best, 0, sizeof(best));
    for (i = 0; i < n; i++) {
        sm_spine one;
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        /* A spine about "is" or "what" is not a thought about anything. */
        if (sm_stopword(b->lex[ids[i]].gloss)) continue;
        /* Reading a weight does not change it, so the cast is honest. */
        if (!sm_introspect_circuit((sm_brain *)b, (uint32_t)ids[i], &one)) continue;
        /* The thought has to be about the concept that was asked about: a
         * circuit walk that answers "kind causes memory" to a question about
         * a cache is a different thought wearing the question's clothes. */
        if (one.subject != (uint32_t)ids[i]) continue;
        if (!got || one.confidence > best.confidence ||
            (one.confidence == best.confidence && one.stiffness > best.stiffness)) {
            best = one;
            got = 1;
        }
    }
    if (got && sp) *sp = best;
    return got;
}

/* Speak from the spine: the structure the weights hold, unfolded into the
 * clauses the relations imply. This is the seed saying what it knows rather
 * than what it read last. */
/* Not called any more: the folded spine was a fallback fact line, never the
 * speaking region's own sentence. Kept compiled out of the reply path. */
__attribute__((unused))
static int sm_spine_reply(sm_brain *b, const int *ids, int n, const char *said, char *out,
                          size_t cap) {
    sm_spine sp;
    sm_fold *f = sm_cortex_fold((sm_cortex *)b->cortex);
    sm_fold_lex lex;
    char text[SM_REPLY_CAP];
    /* The spine is a definition, and it only speaks when a definition was
     * asked for, the relation really is one, and the seed has seen the
     * concept enough times to mean it. Otherwise a single encounter would be
     * recited as knowledge. */
    if (!sm_asks_definition(said)) return 0;
    if (!f || !sm_spine_best(b, ids, n, &sp)) return 0;
    if (sp.relation != SM_REL_IS_A) return 0;
    if (sp.evidence < 3) return 0;
    if (sp.confidence < 0.16f) return 0;
    sm_fold_lex_for(b, &lex);
    /* "a lock is a kind of lock" is a circle, not a definition. */
    {
        const char *sw = sm_fold_word(&lex, sp.subject);
        const char *ow = sm_fold_word(&lex, sp.object);
        if (sw && ow) {
            const char *a = sw, *c = ow;
            while (*a && *c && tolower((unsigned char)*a) == tolower((unsigned char)*c)) {
                a++;
                c++;
            }
            if (*a == '\0' && *c == '\0') return 0;
        }
    }
    if (!sm_fold_unfold(f, &lex, &sp, text, sizeof(text))) return 0;
    /* The subject of a definition is the word that was asked about, so the
     * echo test would reject exactly the right answer to "what is a cache?".
     * Holding together is the test that matters here. */
    if (!sm_reply_holds(text, said, 3)) return 0;
    snprintf(out, cap, "%s", text);
    return out[0] ? 1 : 0;
}

static void sm_predict_facts(const sm_brain *b, const char *said, char *out, size_t cap) {
    sm_cortex *cx = (sm_cortex *)b->cortex;
    sm_buf sb;
    int i;
    out[0] = '\0';
    /* What the seed has read that is about this question. The decoder then
     * continues real text it learned, instead of a sentence glued together
     * from glosses - "how are you write leads to small in the values region"
     * is not English and never was. */
    if (cx && said && *said && sm_cortex_predict_recall(cx, said, out, cap) && out[0]) {
        /* Only a recalled line that opens with the question itself is a
         * stored question and answer. A story that merely mentions the word
         * is reading, not an answer: continuing after it would speak the
         * sentence that followed it in the book. */
        if (!strncasecmp(out, said, strlen(said))) return;
        out[0] = '\0';
    }
    /* Nothing in memory is about it, so the concepts in focus name the topic
     * and the model does the rest. */
    sm_buf_init(&sb, out, cap);
    for (i = 0; i < (int)b->n_focus && i < 8; i++) {
        uint32_t id = b->focus[i];
        if (!id || id >= b->meta.lex_count) continue;
        if (!b->lex[id].gloss[0]) continue;
        sm_buf_puts(&sb, b->lex[id].gloss);
        sm_buf_putc(&sb, ' ');
    }
    sm_utf8_trim(out);
}

/* How much of `b` is already in `a`, counted over the words long enough to
 * carry meaning. A second sentence that says what the first one said is not
 * a second thought. */
static float sm_reply_overlap(const char *a, const char *b) {
    char wa[96][32], wb[96][32];
    int na = sm_tokenize(a, wa, 96), nb = sm_tokenize(b, wb, 96);
    int i, j, hits = 0, total = 0;
    for (i = 0; i < nb; i++) {
        if (strlen(wb[i]) < 3) continue;
        total++;
        for (j = 0; j < na; j++)
            if (!strcmp(wb[i], wa[j])) {
                hits++;
                break;
            }
    }
    return total ? (float)hits / (float)total : 1.0f;
}

/* Set while a nurtured passage is being answered: reading, not talking. */
static int sm_reading_passage;
/* A chat turn, not a question-shaped page: only a companion's own words teach
 * the decoder the words a companion uses. */
static int sm_in_conversation;
static uint32_t sm_reading_calls;

static int sm_predictive_reply(sm_brain *b, const char *said, int age, int intent, char *out,
                               size_t cap) {
    sm_cortex *cx = (sm_cortex *)b->cortex;
    char first[SM_REPLY_CAP / 2], second[SM_REPLY_CAP / 2];
    static const char *const WH[] = {"why", "how", "what", "which"};
    float conf = 0.0f;
    size_t n1 = 0, n2 = 0;
    uint32_t h = 0;
    int short_said = 0;
    const char *p;
    if (!cx) return 0;
    /* Reading is not a conversation. While the seed is absorbing a passage it
     * comments now and then - often enough to feel alive, rarely enough that
     * reading a book does not take all night. A question always gets an
     * answer. */
    if (sm_reading_passage && (sm_reading_calls++ % 8u) != 0u) return 0;
    /* The first conversation teaches the decoder the words a companion uses,
     * before it is asked to answer with them. Reading alone never pays this
     * cost, so a seed that is only read to still grows without a pause. */
    if (sm_in_conversation) sm_cortex_predict_prior(cx, 0);
    if (!sm_cortex_predict_ready(cx)) return 0;
    /* The decoder speaks first. Its running error over everything it has
     * read is the wrong gate for one reply: a mind that reads encyclopedic
     * prose all day can hold a conversation below that mean. What matters is
     * whether the sentence it just wrote is one it believes, so the decode is
     * judged on its own loss below, not on the corpus mean. */
    if (said && *said) {
        char sw[8][32];
        int nw = sm_tokenize(said, sw, 8);
        short_said = nw > 0 && nw <= 4;
        conf = sm_cortex_predict_confidence(cx, said);
        /* A context the model has never seen scores near zero; a greeting is
         * three letters, so its bar is lower and its reply is judged by
         * whether it greets. */
        if (conf < (short_said ? 0.0002f : 0.0004f)) {
            if (getenv("SM_REPLY_DEBUG"))
                fprintf(stderr, "[pred] said='%s' conf=%.6f too low (short=%d)\n",
                        said ? said : "", conf, short_said);
            return 0;
        }
    }
    {
        char facts[512], said_lc[512];
        int greetish = intent == SM_INTENT_GREET || intent == SM_INTENT_PERSONAL ||
                       intent == SM_INTENT_FEELING;
        size_t k;
        /* The corpus the decoder learned is lowercase, and a capital letter is
         * a different byte to it. The prompt is folded before it is encoded,
         * so "Hey" and "hey" are the same word to the model. */
        for (k = 0; said && said[k] && k + 1 < sizeof(said_lc); k++)
            said_lc[k] = (char)tolower((unsigned char)said[k]);
        said_lc[k] = '\0';
        sm_predict_facts(b, said, facts, sizeof(facts));
        if (getenv("SM_REPLY_DEBUG")) fprintf(stderr, "[facts] '%s'\n", facts);
        /* A greeting is answered from the greeting itself, not from whatever
         * encyclopedic passage happens to contain the word "hey". A small
         * model's tail is noise, so the draw is cool. */
        float atemp = 0.05f;
        {
            const char *tv = getenv("SM_ANSWER_TEMP");
            if (tv && *tv) {
                double v = atof(tv);
                if (v >= 0.01 && v <= 1.2) atemp = (float)v;
            }
        }
        first[0] = '\0';
        if (intent == SM_INTENT_GREET && (!said || !*said)) {
            /* An unprompted greeting has no prompt. Start from the learned
             * start symbol instead of encoding an empty string. Draw several
             * candidates (greedy and warm), check both the mean loss and the
             * worst single-token loss of each, and keep the best one instead
             * of the first one that merely passes a shape test. */
            static const float temps[] = {0.04f, 0.04f, 0.12f, 0.12f, 0.25f, 0.25f,
                                          0.38f, 0.38f, 0.52f, 0.65f};
            char cand[SM_REPLY_CAP / 2];
            double best_score = 1e30;
            int ti, found = 0;
            for (ti = 0; ti < (int)(sizeof(temps) / sizeof(temps[0])); ti++) {
                double mean = 0.0, worst = 0.0, score;
                size_t al = sm_cortex_predict_start(cx, cand, sizeof(cand), temps[ti]);
                if (!al || !sm_greeting_ok(cand) || !sm_reply_clean(cand) ||
                    !sm_reply_fluent(cand)) {
                    if (getenv("SM_REPLY_DEBUG"))
                        fprintf(stderr, "[start] t=%.2f rejected shape out='%s'\n",
                                (double)temps[ti], cand);
                    continue;
                }
                {
                    /* Fluency and grounding: every word must have been read,
                     * and a longer line needs most of its word pairs to have
                     * been read together. A confident non-word or stitched
                     * word salad fails here even when its mean loss is low. */
                    char rw[48][32];
                    int nw = sm_tokenize(cand, rw, 48);
                    double known = 0.0, pairs = 0.0, phrases = 0.0;
                    if (!sm_cortex_predict_grounding(cx, cand, &known, &pairs, &phrases) ||
                        known < 0.999 || (nw >= 3 && pairs < 0.5) ||
                        (nw >= 4 && phrases <= 0.0)) {
                        if (getenv("SM_REPLY_DEBUG"))
                            fprintf(stderr,
                                    "[start] t=%.2f rejected support known=%.2f pairs=%.2f phrases=%.2f out='%s'\n",
                                    (double)temps[ti], known, pairs, phrases, cand);
                        continue;
                    }
                    if (!sm_cortex_predict_eval_start(cx, cand, &mean, &worst)) continue;
                    /* A low mean with one very unlikely token is still a stumble;
                     * prefer candidates whose words were read together. */
                    score = mean + 0.10 * (worst > 4.0 ? worst - 4.0 : 0.0)
                            - 0.05 * pairs - 0.03 * phrases;
                    if (getenv("SM_REPLY_DEBUG"))
                        fprintf(stderr,
                                "[start] t=%.2f mean=%.3f worst=%.3f support=%.2f/%.2f/%.2f score=%.3f out='%s'\n",
                                (double)temps[ti], mean, worst, known, pairs, phrases,
                                score, cand);
                }
                if (score < best_score) {
                    best_score = score;
                    snprintf(first, sizeof(first), "%s", cand);
                    n1 = al;
                    found = 1;
                }
            }
            if (!found) return 0;
            if (getenv("SM_REPLY_DEBUG"))
                fprintf(stderr, "[pick] score=%.3f out='%s'\n", best_score, first);
        } else {
            if (greetish)
                n1 = sm_cortex_predict_say(cx, said_lc, "", first, sizeof(first), 1, 0.04f);
            else
                n1 = sm_cortex_predict_answer(cx, said_lc, facts, first, sizeof(first), 1, atemp);
            if (!n1)
                n1 = sm_cortex_predict_say(cx, said_lc, said_lc, first, sizeof(first), 1, atemp);
            /* A greeted turn that does not greet is not an answer. Try the
             * prompts with a sentence boundary and a few draws, and keep only a
             * real greeting the model produces; otherwise stay quiet. */
            if (intent == SM_INTENT_GREET &&
                (!n1 || !sm_greeting_ok(first) || !sm_reply_clean(first))) {
                static const char *const suffix[] = {"", ".", "?"};
                static const float temps[] = {0.04f, 0.18f};
                char alt[540], altout[SM_REPLY_CAP / 2];
                size_t sl = strlen(said_lc);
                int si, ti, found = 0;
                for (si = 0; si < 3 && !found; si++) {
                    if (suffix[si][0] && sl && strchr(".?!", said_lc[sl - 1]))
                        snprintf(alt, sizeof(alt), "%s", said_lc);
                    else
                        snprintf(alt, sizeof(alt), "%s%s", said_lc, suffix[si]);
                    for (ti = 0; ti < 2 && !found; ti++) {
                        size_t al = sm_cortex_predict_say(cx, alt, "", altout, sizeof(altout),
                                                          1, temps[ti]);
                        if (al && sm_greeting_ok(altout) && sm_reply_clean(altout)) {
                            snprintf(first, sizeof(first), "%s", altout);
                            n1 = al;
                            found = 1;
                        }
                    }
                }
            }
        }
    }
    if (!n1) return 0;
    if (getenv("SM_REPLY_DEBUG"))
        fprintf(stderr, "[pred] said='%s' first='%s' eval=%.3f conf=%.6f\n", said ? said : "",
                first, sm_cortex_predict_eval(cx, first), conf);
    /* A greeting is answered with a greeting; a question about how one is
     * may be answered with a state ("i am well") as well as with "hello". */
    {
        int ok = 0;
        if (!sm_reply_clean(first)) ok = 0;
        else if (intent == SM_INTENT_GREET)
            ok = sm_greeting_ok(first);
        else if (intent == SM_INTENT_PERSONAL || intent == SM_INTENT_FEELING)
            ok = sm_greeting_ok(first) || sm_reply_holds(first, said, 3) ||
                 strstr(first, "i am") || strstr(first, "i feel") ||
                 strstr(first, "well") || strstr(first, "good") || strstr(first, "fine") ||
                 strstr(first, "glad") || strstr(first, "thank");
        else
            ok = sm_reply_holds(first, said, 3);
        if (getenv("SM_REPLY_DEBUG")) fprintf(stderr, "[check] ok=%d\n", ok);
        if (!ok) return 0;
    }
    /* The model has to believe its own sentence: a decode it would not have
     * predicted is word salad however well it passes a shape test. */
    {
        /* Judge the reply where it is spoken: after the companion's words.
         * A sentence on its own begins with a token nothing could predict, and
         * that first token would fail an otherwise fluent answer. */
        char judged[1200];
        double ev, worst = 0.0;
        if (intent == SM_INTENT_GREET && (!said || !*said)) {
            /* Unprompted speech was generated after the learned start symbol,
             * so judge it in that same context; scoring it alone would punish
             * its first word for having no prompt. */
            if (!sm_cortex_predict_eval_start(cx, first, &ev, &worst)) return 0;
        } else if (intent == SM_INTENT_GREET) {
            /* "hey" is answered by a greeting that stands on its own; the
             * question mark that a greeting normally carries would be the
             * only thing the joint loss measured. */
            if (!sm_cortex_predict_eval_full(cx, first, &ev, &worst)) return 0;
        } else {
            snprintf(judged, sizeof(judged), "%.500s %.600s", said ? said : "", first);
            ev = sm_cortex_predict_eval(cx, judged);
        }
        sm_reply_loss = (float)ev;
        {
            /* The gate follows the model's own recent loss instead of a fixed
             * 3.4: once the mind is sharper, a line it finds rough is held
             * back. The old constant stays as the upper bound. */
            double recent = sm_cortex_predict_recent_loss(cx);
            double gate = recent > 0.1 ? recent + 0.45 : (double)SM_PX_REPLY_LOSS;
            if (gate > (double)SM_PX_REPLY_LOSS) gate = (double)SM_PX_REPLY_LOSS;
            if (gate < 1.2) gate = 1.2;
            if (getenv("SM_REPLY_DEBUG"))
                fprintf(stderr, "[judge] eval=%.3f worst=%.3f gate=%.2f\n", ev, worst, gate);
            if (ev > gate) return 0;
        }
    }
    for (p = said ? said : ""; *p; p++) h = h * 31u + (unsigned char)*p;
    /* A reply is capped at two sentences, so a first sentence that already
     * said two things leaves no room for the question. */
    {
        int marks = 0;
        for (p = first; *p; p++)
            if (*p == '.' || *p == '?' || *p == '!') marks++;
        if (marks >= 2) {
            snprintf(out, cap, "%s", first);
            return out[0] ? 1 : 0;
        }
    }
    /* A second sentence is optional. The model earns it only when the caller
     * asks for it: a small mind that has just learned to say one true
     * sentence should not spoil it with a second one it cannot yet hold. */
    if (age >= SM_AGE_CHILD && getenv("SM_TWO_SENTENCE")) {
        /* A child says more than one thing: the second sentence continues the
         * first. From fluent on it is the model's own question - seeded with
         * a question word and asked to finish the thought, so the '?' is a
         * prediction and not a template. */
        int tries;
        for (tries = 0; tries < 3; tries++) {
            n2 = sm_cortex_predict_say(cx,
                                       age >= SM_AGE_FLUENT ? WH[(h + (uint32_t)tries) % 4] : first,
                                       said ? said : "", second, sizeof(second), 1,
                                       age >= SM_AGE_FLUENT ? 0.5f : 0.55f);
            if (!n2) break;
            {
                size_t k = strlen(second);
                while (k && second[k - 1] == '.') second[--k] = '\0';
                if (k && second[k - 1] != '?') {
                    second[k++] = '?';
                    second[k] = '\0';
                }
            }
            /* A second sentence that says the first one again, or that is
             * not a sentence at all, is not a second thought: draw another.
             * From fluent on the second sentence is the question the reply
             * closes with, so it is judged as a question. */
            if (age >= SM_AGE_FLUENT) {
                if (sm_reply_asks(second, said) &&
                    sm_reply_overlap(first, second) <= 0.5f) break;
            } else if (sm_reply_clean(second) && sm_reply_holds(second, said, 2) &&
                       sm_reply_overlap(first, second) <= 0.5f) break;
            second[0] = '\0';
            n2 = 0;
        }
    }
    if (n2 && sm_reply_overlap(first, second) > 0.5f) n2 = 0;
    /* An adult's reply would rather close with a question, but a sentence
     * that already holds together is still the model speaking: it is not
     * thrown away for want of a question mark. */
    if (n2)
        snprintf(out, cap, "%s %s", first, second);
    else
        snprintf(out, cap, "%s", first);
    /* Every word is the decoder's own: a question word is never pasted on to
     * keep a turn open. If the model did not ask, the seed does not ask. */
    return out[0] ? 1 : 0;
}

/* "Write a function that ..." is not a request for a definition. The seed
 * answers it with code: the folded structure it holds about the subject is
 * rendered as a callable, and the sandbox on the other side checks that the
 * result compiles and runs before the companion shows it. */
static int sm_code_request(const char *said) {
    static const char *const verbs[] = {"write", "implement", "code", "generate",
                                        "build", "create", "make", "show", "give",
                                        "draft", "refactor", "fix"};
    static const char *const nouns[] = {"code", "function", "def", "class", "script",
                                        "program", "snippet", "algorithm", "method",
                                        "module", "python"};
    char words[64][32];
    int nw = sm_tokenize(said ? said : "", words, 64);
    int i, verb = 0, noun = 0;
    for (i = 0; i < nw; i++) {
        if (sm_word_in_set(words[i], verbs, sizeof(verbs) / sizeof(verbs[0]))) verb = 1;
        if (sm_word_in_set(words[i], nouns, sizeof(nouns) / sizeof(nouns[0]))) noun = 1;
    }
    return verb && noun;
}

/* The name the model writes under is the request's own object: "a function
 * that sorts a list" is about the list, and "write a function double(x)" is
 * about `double` even though `double` is also an English verb. The body is
 * never templated - it is whatever the decoder has learned to write - and a
 * body that is not shaped like Python is refused rather than dressed up as an
 * answer. */
static int sm_code_reserved(const char *w) {
    static const char *const kw[] = {"if", "for", "while", "return", "print", "def",
                                     "class", "import", "from", "with", "lambda",
                                     "int", "str", "list", "dict", "range", "len"};
    size_t i;
    for (i = 0; i < sizeof(kw) / sizeof(kw[0]); i++)
        if (!strcmp(w, kw[i])) return 1;
    return 0;
}

static int sm_code_name(const sm_brain *b, const char *said, const int *ids, int n,
                        char *out, size_t cap) {
    static const char *const nouns[] = {"code", "function", "def", "class", "script",
                                        "program", "snippet", "algorithm", "method",
                                        "module", "python", "example"};
    const char *p = said;
    int i;
    /* A call signature names the function: the identifier before its '(' is
     * the request's own name for it. */
    while (p && *p) {
        const char *lp = strchr(p, '(');
        const char *e;
        if (!lp) break;
        e = lp;
        while (e > p && (isalnum((unsigned char)e[-1]) || e[-1] == '_')) e--;
        if (e < lp) {
            char id[48];
            size_t len = (size_t)(lp - e);
            if (len + 1 < sizeof(id)) {
                memcpy(id, e, len);
                id[len] = '\0';
                if (!sm_code_reserved(id)) {
                    sm_fold_ident(id, out, cap);
                    if (out[0]) return 1;
                }
            }
        }
        p = lp + 1;
    }
    /* "def name" names it too. */
    if (said && (p = strstr(said, "def ")) != NULL) {
        p += 4;
        while (*p == ' ') p++;
        if (isalpha((unsigned char)*p)) {
            char id[48];
            size_t len = 0;
            while (p[len] && (isalnum((unsigned char)p[len]) || p[len] == '_') &&
                   len + 1 < sizeof(id)) {
                id[len] = p[len];
                len++;
            }
            id[len] = '\0';
            if (len && !sm_code_reserved(id)) {
                sm_fold_ident(id, out, cap);
                if (out[0]) return 1;
            }
        }
    }
    for (i = n - 1; i >= 0; i--) {
        const char *w;
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        w = b->lex[ids[i]].gloss;
        if (!sm_fold_claimant(w)) continue;
        if (sm_word_in_set(w, nouns, sizeof(nouns) / sizeof(nouns[0]))) continue;
        sm_fold_ident(w, out, cap);
        if (out[0]) return 1;
    }
    return 0;
}

/* A body is code if it has a signature, an indented line and an operation.
 * This is a shape test, not a compile: the companion's sandbox is what runs
 * it, and a body that fails there is shown with the failure rather than
 * replaced by a stub. */
static int sm_code_looks_python(const char *code) {
    const char *p, *nl;
    int depth = 0, lines = 0, op = 0;
    if (!code || !strstr(code, "def ") || !strchr(code, ':')) return 0;
    for (p = code; *p; p++) {
        if (*p == '(') depth++;
        else if (*p == ')' && --depth < 0) return 0;
        else if (*p == '\n') lines++;
    }
    if (depth != 0 || lines > 14) return 0;
    if (strstr(code, "return") || strstr(code, "print(") || strchr(code, '=')) op = 1;
    if (!op) return 0;
    /* The body is what follows the signature, not whatever follows the first
     * newline: a fenced reply opens with a fence line of its own. */
    {
        const char *dp = strstr(code, "def ");
        nl = dp ? strchr(dp, '\n') : NULL;
    }
    if (!nl) return 1; /* a one-line function is still code */
    nl++;
    return *nl == ' ' || *nl == '\t';
}

static int sm_code_reply(sm_brain *b, const char *said, const int *ids, int n, char *out,
                         size_t cap) {
    char name[48], prefix[128], body[900], code[1100];
    sm_cortex *cx = (sm_cortex *)b->cortex;
    const char *fence;
    if (!cx || !sm_cortex_predict_ready(cx) || cap < 128) return 0;
    if (!sm_code_name(b, said, ids, n, name, sizeof(name))) return 0;
    /* The decoder sees only the signature: the fence is presentation, not
     * context the model was trained on. */
    snprintf(prefix, sizeof(prefix), "def %s(x):\n", name);
    if (getenv("SM_REPLY_DEBUG"))
        fprintf(stderr, "[code] name='%s' prefix='%s'\n", name, prefix);
    if (!sm_cortex_predict_code(cx, prefix, body, sizeof(body))) return 0;
    if (getenv("SM_REPLY_DEBUG"))
        fprintf(stderr, "[code] body='%s'\n", body);
    /* The continuation is the body: strip the blank line the prefix may have
     * left, and stop at a fence or a second signature the model echoed. */
    {
        char *p = body;
        while (*p == '\n') p++;
        if (p != body) memmove(body, p, strlen(p) + 1);
        fence = strstr(body, "```");
        if (fence) ((char *)fence)[0] = '\0';
        p = strstr(body, "\ndef ");
        if (p) p[1] = '\0';
    }
    snprintf(code, sizeof(code), "```python\n%s%s%s", prefix, body, "```\n");
    if (!sm_code_looks_python(code)) return 0;
    snprintf(out, cap, "%s", code);
    return out[0] ? 1 : 0;
}

/* Speak one reply through the same path a conversation uses, without
 * learning anything from it. This is the unseen scoreboard's mouth: the
 * weights, greeting rules and self-judged loss are exactly the chat path's,
 * but nothing is filed back and no state is kept. A quiet mouth is "". */
size_t sm_probe_say(sm_brain *b, const char *said, char *out, size_t cap) {
    char words[16][32], tmp[SM_REPLY_CAP];
    int nw, intent, was;
    if (!b || !b->cortex || !said || !out || cap < 8) return 0;
    out[0] = '\0';
    nw = sm_tokenize(said, words, 16);
    intent = sm_detect_intent(words, nw);
    was = sm_in_conversation;
    /* A probe is read-only: it must not fire the first-conversation prior
     * feed, which trains the model and can take minutes on a small seed. Its
     * reply comes from the weights as they already are. */
    sm_in_conversation = 0;
    tmp[0] = '\0';
    sm_reply_source = 0;
    sm_reply_loss = 0.0f;
    /* The speaking model answers first: it learned the whole answer, not a
     * word lookup. The folded table is a fallback for a definition the model
     * cannot yet say, never a shortcut that pastes a meaning over reasoning. */
    if (sm_predictive_reply(b, said, sm_speech_age(b), intent, tmp, sizeof(tmp))) {
        sm_utf8_trim(tmp);
        sm_dedupe_words(tmp);
        sm_trim_tail(tmp);
        snprintf(out, cap, "%s", tmp);
        sm_reply_source = 1;
    } else if (sm_cortex_fold_answer((sm_cortex *)b->cortex, said, tmp, sizeof(tmp))) {
        sm_utf8_trim(tmp);
        snprintf(out, cap, "%s", tmp);
        sm_reply_source = 4;
    }
    sm_in_conversation = was;
    return strlen(out);
}

static void sm_reply(sm_brain *b, const int *ids, int n, int accepted, float fe, float harmony,
                     int intent, const char *said, char *out, size_t cap) {
    char tmp[SM_REPLY_CAP];
    (void)accepted;
    (void)fe;
    (void)harmony;
    if (cap) out[0] = '\0';
    tmp[0] = '\0';
    sm_reply_held = 0;
    sm_reply_loss = 0.0f;
    /* A request for code is answered with code before anything else speaks:
     * a definition is not an implementation. */
    if (sm_code_request(said) && sm_code_reply(b, said, ids, n, tmp, sizeof(tmp))) {
        if (tmp[0] && !sm_said_recently(b, tmp, 2)) {
            snprintf(out, cap, "%s", tmp);
            sm_remember(b, out);
            sm_reply_source = 3;
            return;
        }
        tmp[0] = '\0';
    }
    /* The speaking region is the only mouth. If it has nothing to say the
     * seed stays quiet; the composer and the stock greeting lines are the
     * boundary talking, not the seed, so they never stand in for it. */
    {
        int had = sm_predictive_reply(b, said, sm_speech_age(b), intent, tmp, sizeof(tmp));
        if (had) {
            sm_utf8_trim(tmp);
            sm_dedupe_words(tmp);
            sm_trim_tail(tmp);
            sm_speak_surface(b, tmp);
            if (tmp[0] && !sm_said_recently(b, tmp, 3) && !sm_echoes(tmp, said)) {
                snprintf(out, cap, "%s", tmp);
                sm_remember(b, out);
                sm_reply_source = 1;
                return;
            }
            sm_reply_held = 1;
            tmp[0] = '\0';
        }
        /* The folded table is a fallback for a definition the model cannot
         * say yet. It never speaks before the model, so a word lookup cannot
         * overwrite an answer the weights learned to reason out. */
        if (!had && b->cortex &&
            sm_cortex_fold_answer((sm_cortex *)b->cortex, said, tmp, sizeof(tmp))) {
            sm_utf8_trim(tmp);
            if (tmp[0] && !sm_said_recently(b, tmp, 3) && !sm_echoes(tmp, said)) {
                snprintf(out, cap, "%s", tmp);
                sm_remember(b, out);
                sm_reply_source = 4;
                return;
            }
        }
    }
    sm_reply_source = 0;
    if (intent == SM_INTENT_GREET || intent == SM_INTENT_SELF) sm_proprio_consume(b);
}

/* ------------------------------------------------------------- perceive */
int sm_perceive(sm_brain *b, const char *text, sm_result *out) {
    return sm_perceive_as(b, text, NULL, 1, out);
}

int sm_perceive_trusted(sm_brain *b, const char *text, const char *domain, int weight,
                        sm_result *out) {
    int r;
    int was_feed = sm_feed_trusted, was_reply = sm_suppress_reply;
    sm_feed_trusted = 1;
    /* Reading is not a turn: nobody is waiting for an answer to a page. */
    sm_suppress_reply = 1;
    r = sm_perceive_as(b, text, domain, weight, out);
    sm_feed_trusted = was_feed;
    sm_suppress_reply = was_reply;
    return r;
}

/* One mind, one mouth. With SEEDMIND_CORTEX_ONLY=1 a live turn goes straight
 * from text into the speaking region and back out through it. Mentalese, the
 * word lexicon, the affect basins and the episode log stay out of that path:
 * the cortex is the only organ that learns and the only organ that speaks. */
static int sm_cortex_only(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("SEEDMIND_CORTEX_ONLY");
        cached = (v && *v && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached;
}

static int sm_perceive_cortex_only(sm_brain *b, const char *text, const char *domain,
                                   int weight, int intent, sm_result *out) {
    sm_cortex *cx = (sm_cortex *)b->cortex;
    int dialogue = domain && !strcmp(domain, "dialogue");
    if (weight < 1) weight = 1;
    b->meta.ticks++;
    b->meta.wake_cycles++;
    /* Dialogue trains the speaking region. Raw reading goes to the study
     * region (unless the caller marked it `speak=1`), exactly as it does in
     * the absorb path: a focused page must never train the speaking weights
     * with one unbatched passage and undo the speech already learned. */
    sm_cortex_learn_as(cx, text, NULL, 0, dialogue ? domain : NULL, weight);
    if (!sm_suppress_reply) {
        sm_in_conversation = dialogue;
        sm_reading_passage = 0;
        sm_reply(b, NULL, 0, 1, 0.0f, 0.0f, intent, text, out->reply, sizeof(out->reply));
        sm_in_conversation = 0;
    }
    out->accepted = 1;
    out->ticks = (int)b->meta.ticks;
    out->stage = (int)b->meta.stage;
    out->params = b->meta.params;
    out->age = sm_speech_age(b);
    snprintf(out->age_name, sizeof(out->age_name), "%s", sm_speech_age_name(out->age));
    snprintf(out->intent, sizeof(out->intent), "%s", sm_intent_name(intent));
    out->repeats = sm_consecutive_repeats(out->reply);
    snprintf(out->reply_src, sizeof(out->reply_src), "%s",
             sm_last_reply_source() == 4   ? "fold"
             : sm_last_reply_source() == 3 ? "code"
             : sm_last_reply_source() == 1 ? "predict"
                                           : "none");
    return 1;
}

int sm_perceive_as(sm_brain *b, const char *text, const char *domain, int weight,
                   sm_result *out) {
    int ids[SM_MAX_TRACE_IDS];
    int neg[SM_MAX_TRACE_IDS] = {0};
    char words[128][32];
    int nw, n, i, accepted, intent;
    int novel = 0;
    float fe, harmony;
    float fe_prev = b->meta.free_energy;
    uint32_t before_lex = b->meta.lex_count;
    uint64_t before_params = b->meta.params;

    memset(out, 0, sizeof(*out));
    nw = sm_tokenize(text, words, 128);
    if (b->cortex && sm_cortex_only()) {
        intent = sm_detect_intent(words, nw);
        return sm_perceive_cortex_only(b, text, domain, weight, intent, out);
    }
    n = sm_mentalese_encode(b, text, ids, SM_MAX_TRACE_IDS);
    if (n > nw) n = nw;

    for (i = 0; i < n; i++) {
        int j, negated = 0;
        for (j = i - 3; j < i; j++)
            if (j >= 0 && sm_is_negation(words[j])) negated = 1;
        neg[i] = negated;
        if (!(ids[i] > 0 && b->lex[ids[i]].uses > 2)) novel++;
    }
    if (n == 0) {
        neg[0] = 0;
        ids[0] = 0;
        n = 1;
    }

    intent = sm_detect_intent(words, nw);
    b->meta.ticks++;
    b->meta.wake_cycles++;

    sm_superpose(b, ids, neg, n);
    /* Associative recall: the thought has just been placed in the ball. If an
     * old belief is lying near that place it comes back up, and what the seed
     * feels about it is computed against the values it holds now. */
    if (b->cortex) sm_dormant_probe(b, (const sm_point *)b->pattern, 0.55f);
    fe = b->meta.free_energy;
    harmony = b->meta.harmony;
    sm_inject(b, ids, n);
    sm_liquid_run(b, &fe);
    accepted = sm_judge(b, fe, harmony);

    sm_update_values(b, accepted, harmony);
    if (accepted) {
        /* A correction rewrites structure instead of reading it: the sentence
         * "function is not a constant" contains the cue "is", and reading it
         * the ordinary way is exactly how the false link comes back. */
        if (sm_is_correction(words, nw))
            sm_apply_correction(b, ids, n);
        else
            sm_fold_read(b, ids, n);
        sm_rules_observe(b, ids, n);
        sm_phrases_observe(b, ids, n);
        /* Grammar is read from word order, never from a dictionary. */
        sm_syntax_observe(b, text, ids, n);
    }
    sm_episode_record(b, ids, n, fe, harmony);
    if (accepted && b->cortex)
        sm_cortex_learn_as((sm_cortex *)b->cortex, text, ids, n, domain, weight);

    b->meta.free_energy = 0.72f * b->meta.free_energy + 0.28f * fe;
    b->meta.curiosity += 0.05f * ((float)novel / (float)n) - 0.0015f;
    if (b->meta.curiosity < 0.22f) b->meta.curiosity = 0.22f;
    if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
    b->meta.energy -= accepted ? 0.006f : 0.012f;
    if (b->meta.energy < 0.05f) b->meta.energy = 0.05f;
    /* Sleep pressure accrues with time and with what the passage cost. */
    b->meta.sleep_pressure += sleep_gain(b) * SM_SLEEP_READ * (0.5f + 1.4f * fe);
    if (b->meta.sleep_pressure > 1.0f) b->meta.sleep_pressure = 1.0f;
    sm_refresh_mood(b);

    /* Ontogenetic growth from lived experience: a per-token floor plus a
     * proportional expansion whose rate falls as the seed matures. */
    sm_grow_params(b, (uint64_t)n * SM_GROWTH_PER_TOKEN +
                          (uint64_t)((double)b->meta.params * sm_growth_rate(b)) +
                          (uint64_t)(b->meta.lex_count - before_lex) *
                              (96ull + b->meta.params / 140000ull));

    /* Keep the last concepts in focus for spontaneous thoughts. */
    b->n_focus = 0;
    for (i = 0; i < n && b->n_focus < 8; i++)
        if (ids[i] > 0) b->focus[b->n_focus++] = (uint32_t)ids[i];

    /* A question is a conversation; a declarative passage is reading. Text
     * the companion typed is conversation whatever its shape - "hey" is a
     * turn, not a page - so the decoder is never throttled in a chat. */
    if (!sm_suppress_reply) {
        sm_in_conversation = domain && !strcmp(domain, "dialogue");
        sm_reading_passage = !sm_direct_question(text) && !sm_in_conversation;
        sm_reply(b, ids, n, accepted, fe, harmony, intent, text, out->reply,
                 sizeof(out->reply));
        sm_reading_passage = 0;
        sm_in_conversation = 0;
    }
    snprintf(out->reply_src, sizeof(out->reply_src), "%s",
             sm_last_reply_source() == 4   ? "fold"
             : sm_last_reply_source() == 3 ? "code"
             : sm_last_reply_source() == 1 ? "predict"
                                           : "none");

    /* Use-dependent depth. Perception itself deepens sensory; a thought whose
     * free energy fell sharply was an insight and deepens that wedge; a reply
     * that came out in more than one clause is speech practice. Nothing here
     * is a topic rule - it is the same passage deepening whichever faculty it
     * actually exercised. */
    sm_anchor_strain(b, ANCHOR_SENSORY, 0.02f + 0.03f * (float)novel / (float)(n > 0 ? n : 1));
    {
        float drop = fe_prev - b->meta.free_energy;
        if (drop > 0.08f) {
            float amount = drop * 2.0f;
            if (amount > 0.5f) amount = 0.5f;
            anchor_grow(b, ANCHOR_INSIGHT, amount, SM_BRIDGE_CORTEX);
        }
    }
    {
        int clauses = 1, k;
        for (k = 0; out->reply[k]; k++)
            if (out->reply[k] == '.' || out->reply[k] == '?' || out->reply[k] == ';')
                clauses++;
        if (clauses > 1) {
            float rich = 0.01f * (float)(clauses > 6 ? 6 : clauses - 1);
            anchor_grow(b, ANCHOR_EXPRESSION, 0.03f + rich, SM_BRIDGE_HEART);
            /* A sentence made of more than one clause is the grammar working,
             * and the grammar is held in the cortex map: saying it is what
             * fires the cortex half of the expression bridge. */
            sm_anchor_route(b, ANCHOR_EXPRESSION, 0.02f + rich);
        }
    }
    sm_anchor_integrate(b);

    out->accepted = accepted;
    out->declined = accepted ? 0 : 1;
    out->free_energy = fe;
    out->harmony = harmony;
    out->ticks = (int)b->meta.last_ticks;
    out->spikes = (int)b->meta.last_spikes;
    out->n_ids = n;
    out->stage = (int)b->meta.stage;
    out->params = b->meta.params;
    out->curiosity = b->meta.curiosity;
    out->energy = b->meta.energy;
    out->mood = b->meta.mood;
    out->scaffolding = b->meta.scaffolding;
    out->mood_id = (int)b->meta.mood_id;
    out->age = sm_speech_age(b);
    snprintf(out->age_name, sizeof(out->age_name), "%s", sm_speech_age_name(out->age));
    sm_nearest_basin(b, out->basin, sizeof(out->basin), &out->basin_resonance);
    out->coherence = b->syntax.last_coherence;
    out->repeats = sm_consecutive_repeats(out->reply);
    out->coined = (int)(b->meta.lex_count - before_lex);
    (void)before_params;
    for (i = 0; i < n && i < SM_MAX_TRACE_IDS; i++) out->ids[i] = ids[i];
    sm_mentalese_trace(b, ids, n, out->trace, sizeof(out->trace));
    snprintf(out->intent, sizeof(out->intent), "%s",
             accepted ? sm_intent_name(intent) : "decline");
    snprintf(out->thought, sizeof(out->thought), "I am %s about %s.",
             sm_mood_name((int)b->meta.mood_id), b->n_focus ? b->lex[b->focus[0]].gloss : "nothing yet");
    return accepted;
}

/* How much of a passage is new to the seed: words it has never held, or has
 * held only once or twice. Read before interning, so it is not inflated by
 * the act of reading. */
float sm_novelty(sm_brain *b, const char *text) {
    char words[128][32];
    int ids[128];
    int nw = sm_tokenize(text, words, 128), i, novel_w = 0, novel_p = 0, pairs = 0;
    if (nw <= 0) return 0.0f;
    for (i = 0; i < nw; i++) {
        int id = sm_gloss_id(b, words[i]);
        ids[i] = id;
        if (id <= 0 || b->lex[id].uses <= 2) novel_w++;
    }
    /* A passage is also new when its *pairings* are new, even if every word
     * is familiar: "the robin carried the ladder" is not the same experience
     * as "the robin carried the bench", and the seed should notice. */
    for (i = 1; i < nw; i++) {
        int seen = 0;
        pairs++;
        if (ids[i - 1] <= 0 || ids[i] <= 0) {
            novel_p++;
            continue;
        }
        /* A pairing is familiar when it closes a known trigram in either
         * direction; both lookups are O(1) through the phrase index. */
        seen = sm_pair_known(b, (uint32_t)ids[i - 1], (uint32_t)ids[i]);
        if (!seen) novel_p++;
    }
    return 0.45f * ((float)novel_w / (float)nw) +
           0.55f * (pairs ? (float)novel_p / (float)pairs : 0.0f);
}

/* ------------------------------------------------------------- absorb */
/* The background stream. Everyday language passes through the same tokenizer
 * and the same grammar statistics as a passage the seed attends to, but at an
 * energy too low to spike: no episode, no causal rule, no free-energy surge.
 * This is how a wide world enriches vocabulary without overwhelming a mind
 * that is still deciding what matters. */
int sm_absorb(sm_brain *b, const char *text, int *new_lex, int *new_phrases) {
    int ids[SM_MAX_TRACE_IDS];
    char words[128][32];
    uint32_t before_lex = b->meta.lex_count, before_ph = b->phrase_count;
    int n, nw;

    if (!text || !*text) return 0;
    nw = sm_tokenize(text, words, 128);
    if (nw <= 0) return 0;
    n = nw;
    (void)ids;
    /* Everything read goes straight into the one model that also speaks. No
     * mentalese detour, no second region, no phrase tables. */
    if (b->cortex) sm_cortex_learn_as((sm_cortex *)b->cortex, text, NULL, 0, NULL, 1);
    b->meta.absorbed_docs++;
    b->meta.absorbed_tokens += (uint32_t)n;
    /* Immersion builds the map at the same rate attention does, because most
     * of a life is lived in the background: if only spiking passages grew the
     * seed, a familiar world would slow it twenty-fold. What it attends to
     * still outweighs what it overhears per token, never per second. */
    sm_grow_params(b, (uint64_t)n * (SM_GROWTH_PER_TOKEN / 2) +
                          (uint64_t)((double)b->meta.params * sm_growth_rate(b)) +
                          (uint64_t)(b->meta.lex_count - before_lex) * 32ull);
    /* Time passes in the background too. */
    b->meta.sleep_pressure += sleep_gain(b) * SM_SLEEP_READ * 0.5f;
    if (b->meta.sleep_pressure > 1.0f) b->meta.sleep_pressure = 1.0f;
    if (new_lex) *new_lex = (int)(b->meta.lex_count - before_lex);
    if (new_phrases) *new_phrases = (int)(b->phrase_count - before_ph);
    /* Nothing was attended to, so nothing carries a claim into the night. */
    b->field.pending_salience = 0.5f;
    return n;
}

/* ---------------------------------------------------------- contemplation */
/* Between passages the mind keeps moving. One liquid wave carries whatever is
 * held in focus through the network; unresolved causal rules pull curiosity
 * up, high-surprise episodes raise free energy, and a quiet, settled mind
 * drifts toward reflection. This is why the dials breathe instead of sitting
 * at a floor: the seed is never idle between inputs. */
/* ==========================================================================
 * Five systems on top of the liquid mind
 *
 * A cerebellum that predicts its own body, a cross-modal binding table that
 * fuses what it sees and hears into what it can say, procedural skills that
 * live in the cortex, a seven-slot inner monologue, and the open questions it
 * sets itself. None of them carries a script: every one learns.
 * ========================================================================== */

/* The binding window: a sense and a word that fire within this many seconds
 * of each other are taken to be the same experience. */
#define SM_BIND_WINDOW 2.5f
#define SM_BIND_STRONG 0.60f
#define SM_BIND_FLOOR 0.15f

/* Double, not float: a float32 second count loses the fraction long before
 * the machine has been up for an hour, and the binding window would silently
 * jump from 0 s to 128 s. */
static double sm_now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------ cerebellum */
void sm_cerebellum_note_organ(sm_brain *b, int ok, float err) {
    sm_cerebellum *cb = &b->cerebellum;
    if (err < 0.0f) err = 0.0f;
    if (err > 1.0f) err = 1.0f;
    if (!ok && err < 0.30f) err = 0.30f; /* a failure is at least a surprise */
    {
        float before = cb->organ_err;
        cb->organ_err = cb->organs ? 0.70f * cb->organ_err + 0.30f * err : err;
        /* Agency grows where the forward model actually gets better, and a
         * sandbox organ that worked is practice in its own right. */
        if (ok || cb->organ_err < before - 0.01f)
            sm_anchor_strain(b, ANCHOR_AGENCY, ok ? 0.10f : 0.06f);
    }
    cb->organs++;
}

float sm_cerebellum_err(const sm_brain *b) {
    const sm_cerebellum *cb = &b->cerebellum;
    /* The two channels answer different questions, so the reading is the
     * worse of them: a voice that is converging does not excuse hands that
     * are not. */
    return cb->organ_err > cb->err_ema ? cb->organ_err : cb->err_ema;
}

/* -------------------------------------------------------- cross-modal bind */
static sm_bind_edge *bind_slot(sm_brain *b, int kind, uint64_t code, uint32_t word, int create) {
    uint32_t i;
    for (i = 0; i < b->bind_count; i++) {
        sm_bind_edge *e = &b->bind[i];
        if (e->alive && e->kind == (uint8_t)kind && e->code == code && e->word == word) return e;
    }
    if (!create || b->bind_count >= SM_BIND_MAX) return NULL;
    {
        sm_bind_edge *e = &b->bind[b->bind_count++];
        memset(e, 0, sizeof(*e));
        e->alive = 1;
        e->kind = (uint8_t)kind;
        e->code = code;
        e->word = word;
        return e;
    }
}

void sm_bind_note(sm_brain *b, int kind, uint64_t code, const char *tag, const sm_point *pt) {
    sm_bind_pending *p;
    if (kind != SM_BIND_VISION && kind != SM_BIND_AUDIO) return;
    p = &b->pend[kind];
    p->live = 1;
    p->kind = (uint8_t)kind;
    p->code = code;
    p->t = sm_now_s();
    if (pt) p->point = *pt;
    else sm_point_from_hash(code, &p->point);
    snprintf(p->tag, sizeof(p->tag), "%s", tag ? tag : "");
}

void sm_bind_note_word(sm_brain *b, uint32_t word) {
    double now;
    int k;
    if (word == 0 || word >= b->meta.lex_count) return;
    if (!b->lex[word].alive || b->lex[word].coined) return;
    if (sm_stopword(b->lex[word].gloss)) return; /* a sense binds to a concept */
    now = sm_now_s();
    for (k = 0; k < 2; k++) {
        sm_bind_pending *p = &b->pend[k];
        sm_bind_edge *e;
        if (!p->live || now - p->t > SM_BIND_WINDOW) continue;
        e = bind_slot(b, k, p->code, word, 1);
        if (!e) continue;
        e->strength += 0.10f * (1.0f - e->strength); /* saturating Hebbian */
        if (e->strength > 1.0f) e->strength = 1.0f;
        if (e->hits < 60000) e->hits++;
        e->t = now;
        e->point = p->point;
        snprintf(e->tag, sizeof(e->tag), "%s", p->tag);
        /* The word is pulled gently toward where the sense lives. */
        sm_point_lerp(&b->lex[word].pos, &p->point, 0.02f * e->strength);
    }
}

void sm_bind_consolidate(sm_brain *b) {
    uint32_t i, strong = 0;
    for (i = 0; i < b->bind_count; i++) {
        sm_bind_edge *e = &b->bind[i];
        if (!e->alive) continue;
        e->strength *= 0.94f; /* the night fades what the day did not repeat */
        if (e->strength < SM_BIND_FLOOR) {
            e->alive = 0;
            b->bind_pruned++;
            continue;
        }
        if (e->strength >= SM_BIND_STRONG) {
            strong++;
            /* A strong binding cross-activates: the sense alone now primes the
             * word in working memory. */
            if (e->word < b->meta.lex_count && b->lex[e->word].alive) {
                uint32_t k;
                int have = 0;
                for (k = 0; k < b->n_focus; k++)
                    if (b->focus[k] == e->word) have = 1;
                if (!have && b->n_focus < 8) b->focus[b->n_focus++] = e->word;
            }
        }
    }
    b->bind_strong = strong;
    /* Compact the table so slots are not leaked by pruning. */
    {
        uint32_t w = 0;
        for (i = 0; i < b->bind_count; i++) {
            if (!b->bind[i].alive) continue;
            if (w != i) b->bind[w] = b->bind[i];
            w++;
        }
        for (i = w; i < b->bind_count; i++) memset(&b->bind[i], 0, sizeof(b->bind[i]));
        b->bind_count = w;
    }
}

/* ------------------------------------------------------- working memory */
uint32_t sm_wm_capacity(const sm_brain *b) {
    uint64_t p = b->meta.params;
    if (p < 250000000000ull) return 2u; /* infant: one or two silent steps */
    if (p < 5000000000000ull) {          /* fluent: three, then four */
        float t = (float)(p - 250000000000ull) / (float)(5000000000000ull - 250000000000ull);
        return 3u + (uint32_t)(t * 1.99f);
    }
    { /* adult: five, deepening to seven as it grows */
        float t = (float)(p - 5000000000000ull) / (float)(95000000000000ull);
        if (t > 1.0f) t = 1.0f;
        return 5u + (uint32_t)(t * 2.0f);
    }
}

/* How much of the thought a concept accounts for: a concept close to the
 * thought's own centre resolves more of it than a distant one. */
static float wm_relevance(const sm_brain *b, const sm_point *pt, const sm_point *anchor) {
    (void)b;
    return expf(-sm_dist(pt, anchor));
}

static int wm_used(const sm_brain *b, uint32_t id, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; i++)
        if (b->wm_chain[i] == id) return 1;
    return 0;
}

static int wm_take(const sm_brain *b, uint32_t id, const sm_point *anchor, uint32_t n,
                   float best, uint32_t *out, float *out_r) {
    float r;
    if (id == 0 || id >= b->meta.lex_count || !b->lex[id].alive) return 0;
    if (b->lex[id].coined || sm_stopword(b->lex[id].gloss)) return 0;
    if (wm_used(b, id, n)) return 0;
    r = wm_relevance(b, &b->lex[id].pos, anchor);
    if (r <= best) return 0;
    *out = id;
    *out_r = r;
    return 1;
}

/* The best concept to walk to next: the one that resolves the most of the
 * thought. A bounded sweep of the dictionary plus a few probes keeps the cost
 * flat whatever the lexicon has grown to. */
static uint32_t wm_best_step(const sm_brain *b, const sm_point *anchor, uint32_t n,
                             uint64_t *rng, float *out_r) {
    uint32_t best = 0, k, start, span;
    float br = 0.0f, r;
    if (b->meta.lex_count < 2) return 0;
    span = b->meta.lex_count - 1;
    start = 1u + (uint32_t)(sm_rand01(rng) * (float)span);
    for (k = 0; k < span && k < 512u; k++) {
        uint32_t id = 1u + (start + k - 1u) % span;
        if (wm_take(b, id, anchor, n, br, &best, &r)) br = r;
    }
    for (k = 0; k < 32u; k++) {
        uint32_t id = 1u + (uint32_t)(sm_rand01(rng) * (float)span);
        if (wm_take(b, id, anchor, n, br, &best, &r)) br = r;
    }
    if (out_r) *out_r = br;
    return best;
}

/* The inner monologue. Each settled concept accounts for part of the thought's
 * residual free energy, and a step is only taken when it lowers that residual;
 * a concept too far from the thought to resolve anything ends the chain. */
int sm_wm_run(sm_brain *b) {
    sm_point anchor;
    uint32_t cap, cur, n = 0;
    float acc = 0.0f, residual, fe0;
    uint64_t rng = b->meta.rng ^ ((uint64_t)b->meta.ticks * 0x9E3779B97F4A7C15ull);

    b->wm_len = 0;
    b->wm_delta = 0.0f;
    b->wm_cap = sm_wm_capacity(b);
    cap = b->wm_cap;
    if (b->meta.lex_count < 4 || cap == 0) return 0;

    /* The anchor is the value basin the thought is most resonant with: a step
     * is worth taking when it accounts for the thought that basin is about. */
    {
        float res = 0.0f;
        int bk = sm_argmax_value(b, &res);
        anchor = b->values[bk].basin;
    }
    if (b->n_focus) {
        cur = b->focus[0];
    } else {
        cur = wm_best_step(b, &anchor, 0, &rng, &acc);
        if (!cur) return 0;
        acc = 0.0f;
    }
    if (cur >= b->meta.lex_count || !b->lex[cur].alive) return 0;

    fe0 = b->meta.free_energy > 0.05f ? b->meta.free_energy : 0.05f;
    residual = fe0;
    {
        float r = wm_relevance(b, &b->lex[cur].pos, &anchor);
        acc = r;
        b->wm[0].id = cur;
        b->wm[0].pt = b->lex[cur].pos;
        b->wm[0].fe = fe0;
        b->wm[0].delta = 0.0f;
        b->wm[0].salience = r;
        b->wm_chain[0] = cur;
        n = 1;
    }

    while (n < cap) {
        uint32_t best = 0, k, limit;
        float r = 0.0f, next_res;
        /* 1. a causal rule that continues the current concept */
        limit = b->meta.rule_count < 4096u ? b->meta.rule_count : 4096u;
        for (k = 0; k < limit; k++) {
            const sm_rule *rule = &b->rules[k];
            float cr;
            if (!rule->alive || rule->cause != cur) continue;
            if (wm_take(b, rule->effect, &anchor, n, r, &best, &cr)) r = cr;
        }
        /* 2. a procedural skill the basal ganglia have kept */
        if (b->cortex && sm_cortex_awake((sm_cortex *)b->cortex)) {
            uint32_t steps[4];
            int sn = sm_cortex_skill_best((sm_cortex *)b->cortex, cur, steps, 4);
            for (k = 1; k < (uint32_t)sn; k++) {
                float cr;
                if (wm_take(b, steps[k], &anchor, n, r, &best, &cr)) r = cr;
            }
        }
        /* 3. the concept that resolves the most of what is left */
        {
            float cr = 0.0f;
            uint32_t id = wm_best_step(b, &anchor, n, &rng, &cr);
            if (id && cr > r) {
                best = id;
                r = cr;
            }
        }
        /* A concept that resolves almost nothing is not a thought, it is a
         * detour: the chain ends rather than wander. */
        if (!best || r < 0.10f) break;
        next_res = fe0 * expf(-0.55f * (acc + r));
        if (next_res >= residual) break;
        b->wm[n].id = best;
        b->wm[n].pt = b->lex[best].pos;
        b->wm[n].fe = next_res;
        b->wm[n].delta = next_res - residual;
        b->wm[n].salience = r;
        b->wm_chain[n] = best;
        b->wm_delta += next_res - residual;
        residual = next_res;
        acc += r;
        cur = best;
        n++;
    }
    b->wm_len = n;
    b->wm_fe = residual;
    b->wm_steps += n;

    /* A chain that settled and settled well is a habit worth keeping. */
    if (n >= 3 && b->wm_delta < -0.01f) {
        float amount = -b->wm_delta;
        if (amount > 0.25f) amount = 0.25f;
        anchor_grow(b, ANCHOR_INSIGHT, amount, SM_BRIDGE_BOTH);
    }
    if (n >= 3 && b->wm_delta < -0.01f && b->cortex &&
        sm_cortex_awake((sm_cortex *)b->cortex))
        sm_cortex_skill_observe((sm_cortex *)b->cortex, b->wm_chain, (int)n, b->wm_delta);
    /* A deep dig. A chain that settled has no need of the past, so the reach
     * into the stratum is likeliest when the thought ran short: the seed,
     * left with little to go on, goes looking in what it once believed. */
    if (b->cortex && sm_cortex_awake((sm_cortex *)b->cortex) &&
        (n < 3 || sm_rand01(&rng) < 0.22f))
        sm_dormant_dig(b);
    return (int)n;
}

/* ---------------------------------------------------- prospective memory */
static int rule_settled(const sm_brain *b, uint32_t glyph) {
    uint32_t i, limit = b->meta.rule_count < 4096u ? b->meta.rule_count : 4096u;
    for (i = 0; i < limit; i++) {
        const sm_rule *r = &b->rules[i];
        if (!r->alive || r->support < 2) continue;
        if (r->cause == glyph || r->effect == glyph) return 1;
    }
    return 0;
}

static int intention_find(const sm_brain *b, uint32_t target) {
    uint32_t i;
    for (i = 0; i < SM_INTENTIONS; i++)
        if (b->intentions[i].alive && b->intentions[i].target == target) return (int)i;
    return -1;
}

static uint32_t intention_free(sm_brain *b) {
    uint32_t i, oldest = 0;
    float oldest_born = 1e18f;
    for (i = 0; i < SM_INTENTIONS; i++) {
        if (!b->intentions[i].alive) return i;
        if (b->intentions[i].resolved && b->intentions[i].shared &&
            b->intentions[i].born < oldest_born) {
            oldest_born = b->intentions[i].born;
            oldest = i;
        }
    }
    return oldest; /* recycle the oldest answered question */
}

/* Is this glyph a question worth carrying? It must be a concept it can name,
 * one it has not already answered, and one nobody has asked about yet. */
static int intention_candidate(const sm_brain *b, uint32_t id) {
    if (id == 0 || id >= b->meta.lex_count || !b->lex[id].alive) return 0;
    if (b->lex[id].coined || sm_stopword(b->lex[id].gloss)) return 0;
    if (rule_settled(b, id)) return 0;
    if (intention_find(b, id) >= 0) return 0;
    return 1;
}

void sm_intentions_observe(sm_brain *b) {
    uint32_t target = 0, slot, k, span, start;
    sm_point anchor;
    if (b->meta.params < 1000000000000ull) return; /* academy and beyond */
    /* A question forms when curiosity is up and something is still unresolved. */
    if (b->meta.curiosity <= 0.50f || b->meta.free_energy <= 0.30f) return;
    /* A mind carries a few questions at a time, not a backlog of them. */
    if (b->intention_open >= 4u) return;
    /* What it was just thinking about comes first. */
    for (k = b->wm_len; k-- > 0 && !target;)
        if (intention_candidate(b, b->wm_chain[k])) target = b->wm_chain[k];
    for (k = 0; k < b->n_focus && !target; k++)
        if (intention_candidate(b, b->focus[k])) target = b->focus[k];
    /* Then anything nearby it has not yet explained: an open question about
     * the neighbourhood it is in, never a random word. */
    if (!target && b->meta.lex_count > 2) {
        sm_point_zero(&anchor);
        if (b->n_focus) sm_topic_anchor(b, b->focus, (int)b->n_focus, &anchor);
        span = b->meta.lex_count - 1;
        start = 1u + (uint32_t)(sm_rand01(&b->meta.rng) * (float)span);
        for (k = 0; k < span && k < 256u && !target; k++) {
            uint32_t id = 1u + (start + k - 1u) % span;
            if (!intention_candidate(b, id)) continue;
            if (b->n_focus && sm_dist(&b->lex[id].pos, &anchor) > 1.2f) continue;
            target = id;
        }
    }
    if (!target) return;
    slot = intention_free(b);
    if (b->intentions[slot].alive && !b->intentions[slot].resolved && b->intention_open)
        b->intention_open--; /* the question it displaces is no longer carried */
    memset(&b->intentions[slot], 0, sizeof(b->intentions[slot]));
    b->intentions[slot].alive = 1;
    b->intentions[slot].target = target;
    b->intentions[slot].origin_fe = b->meta.free_energy;
    b->intentions[slot].best_fe = b->meta.free_energy;
    b->intentions[slot].born = sm_now_s();
    b->intention_count++;
    b->intention_open++;
}

/* Called after every contemplation: an open question closes when the error
 * that raised it falls away, or when a settled rule now explains the glyph. */
static void intentions_settle(sm_brain *b) {
    uint32_t i;
    for (i = 0; i < SM_INTENTIONS; i++) {
        sm_intention *it = &b->intentions[i];
        if (!it->alive || it->resolved) continue;
        if (b->meta.free_energy < it->best_fe) it->best_fe = b->meta.free_energy;
        if (b->meta.free_energy < 0.22f || rule_settled(b, it->target)) {
            it->resolved = 1;
            b->intention_open--;
            b->intention_resolved++;
        }
    }
}

int sm_intentions_age_sleep(sm_brain *b) {
    uint32_t i;
    int aged = 0;
    for (i = 0; i < SM_INTENTIONS; i++) {
        sm_intention *it = &b->intentions[i];
        if (!it->alive || it->resolved) continue;
        it->age_sleeps++;
        if (b->meta.free_energy < it->best_fe) it->best_fe = b->meta.free_energy;
        aged++;
    }
    return aged;
}

/* The question worth speaking about: one carried across a night, or one the
 * night answered and nobody has heard yet. */
int sm_intention_pick(const sm_brain *b, uint32_t *out) {
    uint32_t i;
    for (i = 0; i < SM_INTENTIONS; i++) {
        const sm_intention *it = &b->intentions[i];
        if (!it->alive || it->shared) continue;
        if (it->target >= b->meta.lex_count) continue;
        if (it->resolved || it->age_sleeps >= 2) {
            if (out) *out = it->target;
            return 1;
        }
    }
    return 0;
}

void sm_contemplate(sm_brain *b, sm_result *out) {
    float unresolved = 0.0f, surprise = 0.0f, live, target, arousal;
    float fe = b->meta.free_energy;
    uint32_t i, ripe = 0;

    memset(out, 0, sizeof(*out));
    arousal = liquid_arousal(b);
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++)
        if (b->rules[i].alive && !b->rules[i].coined && b->rules[i].support >= 2) ripe++;
    if (b->meta.rule_count)
        unresolved = (float)ripe / (float)b->meta.rule_count;
    if (unresolved > 1.0f) unresolved = 1.0f;
    /* How much of what arrived today is still unassimilated: the mean surprise
     * of the unconsolidated backlog, not the single strangest passage. A max
     * saturates on one outlier and would read as overload at any pace; a mean
     * rises only when the backlog itself is genuinely heavy, which is what
     * makes the free-energy governor a real signal. */
    {
        float ssum = 0.0f;
        uint32_t sn = 0;
        for (i = 0; i < SM_MAX_EPISODES; i++) {
            if (!b->episodes[i].hash || b->episodes[i].consolidated) continue;
            ssum += b->episodes[i].surprise;
            sn++;
        }
        if (sn) surprise = ssum / (float)sn;
    }
    live = (float)b->n_focus / 8.0f;

    /* A quiet mind still wanders: with nothing in focus the seed picks one of
     * its own glyphs and thinks it through. That is why free energy, curiosity
     * and energy move from birth instead of settling into a constant. */
    if (!b->n_focus && b->meta.lex_count > 1) {
        b->focus[0] = (uint32_t)(sm_rand01(&b->meta.rng) *
                                 (float)(b->meta.lex_count - 1)) + 1u;
        b->n_focus = 1;
    }

    target = 0.30f + 0.42f * unresolved + 0.26f * surprise + 0.18f * arousal +
             0.07f * resting_breath(b);
    if (target > 0.97f) target = 0.97f;
    b->meta.curiosity += 0.22f * (target - b->meta.curiosity);
    if (b->meta.curiosity < 0.18f) b->meta.curiosity = 0.18f;
    if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;

    target = 0.10f + 0.42f * surprise + 0.20f * (1.0f - live) + 0.10f * unresolved +
             0.16f * arousal + 0.055f * resting_breath(b);
    if (target > 0.85f) target = 0.85f;
    b->meta.free_energy += 0.18f * (target - b->meta.free_energy);
    /* Energy breathes: quiet restores it, excitement spends it. */
    b->meta.energy += 0.020f * ((0.62f + 0.20f * (1.0f - arousal)) - b->meta.energy);
    if (b->meta.energy < 0.05f) b->meta.energy = 0.05f;
    if (b->meta.energy > 1.0f) b->meta.energy = 1.0f;

    if (b->n_focus) {
        int ids[8];
        int k;
        for (k = 0; k < (int)b->n_focus && k < 8; k++) ids[k] = (int)b->focus[k];
        sm_inject(b, ids, k);
        sm_liquid_run(b, &fe);
    }
    /* The silent step. After the wave settles, the prefrontal ring walks the
     * thought forward one settled concept at a time. */
    sm_wm_run(b);
    intentions_settle(b);
    sm_intentions_observe(b);
    /* Time passes whether or not anything arrives. A tick of living fills a
     * fixed part of the way to sleep, so a seed with nothing left to read
     * still grows sleepy instead of stalling short of its first night. */
    b->meta.sleep_pressure += sleep_gain(b) * SM_SLEEP_QUIET *
                              (0.85f + 0.45f * b->meta.free_energy);
    if (b->meta.sleep_pressure > 1.0f) b->meta.sleep_pressure = 1.0f;

    b->meta.ticks++;
    sm_refresh_mood(b);

    out->accepted = 1;
    out->free_energy = b->meta.free_energy;
    out->harmony = b->meta.harmony;
    out->curiosity = b->meta.curiosity;
    out->energy = b->meta.energy;
    out->mood = b->meta.mood;
    out->mood_id = (int)b->meta.mood_id;
    out->params = b->meta.params;
    out->stage = (int)b->meta.stage;
    out->scaffolding = b->meta.scaffolding;
    out->age = sm_speech_age(b);
    snprintf(out->age_name, sizeof(out->age_name), "%s", sm_speech_age_name(out->age));
    snprintf(out->intent, sizeof(out->intent), "%s", "contemplate");
    snprintf(out->thought, sizeof(out->thought), "%s", b->meta.dream);
}

/* -------------------------------------------------------------- greeting */
/* A spontaneous greeting, composed the same way as a reply: from mood, the
 * glyphs it invented, its value basins and its episodic memory. */
/* -------------------------------------------------------------- greeting */
/* A spontaneous greeting is the same realizer as any reply, seeded from the
 * focus ring and the seed's favourite glyph - never from a script. */
void sm_greet(sm_brain *b, sm_result *out) {
    memset(out, 0, sizeof(*out));
    b->meta.ticks++;
    b->meta.wake_cycles++;
    sm_reply(b, NULL, 0, 1, b->meta.free_energy, b->meta.harmony, SM_INTENT_GREET, NULL,
             out->reply, sizeof(out->reply));
    snprintf(out->thought, sizeof(out->thought), "%.250s", b->meta.dream);
    sm_utf8_trim(out->thought);
    out->stage = (int)b->meta.stage;
    out->params = b->meta.params;
    out->harmony = b->meta.harmony;
    out->free_energy = b->meta.free_energy;
    out->curiosity = b->meta.curiosity;
    out->energy = b->meta.energy;
    out->mood = b->meta.mood;
    out->scaffolding = b->meta.scaffolding;
    out->mood_id = (int)b->meta.mood_id;
    out->age = sm_speech_age(b);
    snprintf(out->age_name, sizeof(out->age_name), "%s", sm_speech_age_name(out->age));
    sm_nearest_basin(b, out->basin, sizeof(out->basin), &out->basin_resonance);
    snprintf(out->intent, sizeof(out->intent), "%s", "greeting");
    out->accepted = 1;
}

/* ----------------------------------------------------------------- sleep */
/* One replay/prune pass: the day's episodes are played back into the pattern
 * and the weakest links fade. Cheap, bounded, and it is what makes a night
 * feel like work rather than a reset. */
/* Replay what the seed chose to attend to before what merely happened to it.
 * Each candidate's weight is its foreground salience (the score the world gave
 * the passage when the seed picked it) times how surprising it was. The four
 * heaviest are replayed, and the faculty that took each one deepens a little
 * further - a night's consolidation is guided by the day's own attention, not
 * by any topic the code prefers. */
static void sleep_replay_pass(sm_brain *b, float decay, int deepen) {
    uint32_t i, k, n_pick = 0, replayed = 0;
    uint32_t pick[4];
    float pick_w[4];
    for (i = 0; i < SM_MAX_EPISODES; i++) {
        sm_episode *e = &b->episodes[i];
        float w;
        uint32_t j;
        if (!e->hash || !e->consolidated) continue;
        w = (0.25f + 0.75f * (float)b->episode_salience[i] / 255.0f) *
            (0.50f + 0.50f * e->surprise);
        if (n_pick < 4) {
            pick[n_pick] = i;
            pick_w[n_pick] = w;
            n_pick++;
        } else {
            uint32_t worst = 0;
            for (j = 1; j < 4; j++)
                if (pick_w[j] < pick_w[worst]) worst = j;
            if (w > pick_w[worst]) {
                pick[worst] = i;
                pick_w[worst] = w;
            }
        }
    }
    /* Heaviest first: the night works through the day's most attended moments
     * before anything else. */
    for (k = 0; k < n_pick; k++) {
        uint32_t m = k, j;
        for (j = k + 1; j < n_pick; j++)
            if (pick_w[j] > pick_w[m]) m = j;
        if (m != k) {
            uint32_t ti = pick[k];
            float tw = pick_w[k];
            pick[k] = pick[m];
            pick_w[k] = pick_w[m];
            pick[m] = ti;
            pick_w[m] = tw;
        }
    }
    if (deepen) {
        b->field.replay_count = (uint8_t)(n_pick > 4 ? 4 : n_pick);
        for (k = 0; k < n_pick && k < 4; k++) {
            b->field.replay_salience[k] = b->episode_salience[pick[k]];
            b->field.replay_anchor[k] = b->episode_anchor[pick[k]];
        }
    }
    for (k = 0; k < n_pick; k++) {
        sm_episode *e = &b->episodes[pick[k]];
        float sal = (float)b->episode_salience[pick[k]] / 255.0f;
        float blend = 0.05f + 0.09f * sal;
        int j;
        replayed++;
        for (j = 0; j < 4; j++) {
            uint32_t id = e->lex[j];
            int d;
            if (id <= 0 || id >= b->meta.lex_count) continue;
            for (d = 0; d < SM_DIM; d++)
                b->pattern[d] = (1.0f - blend) * b->pattern[d] +
                                blend * b->lex[id].pos.p[d];
        }
        if (deepen)
            anchor_grow(b, (int)b->episode_anchor[pick[k]],
                        0.03f + 0.05f * sal, SM_BRIDGE_BOTH);
    }
    (void)replayed;
    for (i = 0; i < b->meta.n_synapses; i++) {
        b->syn[i].w *= decay;
        if (b->syn[i].w < 0.02f) b->syn[i].w = 0.02f;
    }
}

/* The quiet gap: no input, no speech, only the liquid state turning over.
 * Values are pulled back toward their identity here, in silence, which is
 * why the seed wakes up composed rather than merely consolidated. */
static void sleep_contemplation_gap(sm_brain *b, int waves) {
    int w;
    uint32_t i, d;
    for (w = 0; w < waves; w++) {
        /* a slow wave over the hyperbolic pattern: the mind idling */
        for (d = 0; d < SM_DIM; d++)
            b->pattern[d] = 0.965f * b->pattern[d] +
                            0.035f * sinf(6.2831853f * (float)(w + d) / (float)SM_DIM);
        for (i = 0; i < SM_VALUES; i++) {
            b->values[i].strength = 0.995f * b->values[i].strength + 0.005f * 1.2f;
            b->values[i].resonance = 0.97f * b->values[i].resonance + 0.03f * 0.5f;
        }
        b->meta.sleep_gap_waves++;
    }
    /* A consolidated night really does settle the mind: free energy drops most
     * of the way to its resting floor, which is what lets a hard day be
     * followed by a calm morning instead of a permanent deficit. */
    b->meta.free_energy = 0.55f * b->meta.free_energy + 0.45f * 0.10f;
    b->meta.harmony = 0.90f * b->meta.harmony + 0.10f * 0.78f;
}

void sm_sleep(sm_brain *b, sm_result *out) {
    uint32_t i, j;
    int coined = 0;
    int grown = 0;
    int coins_budget;
    uint64_t st = b->meta.rng | 1ull;
    float surprise_sum = 0.0f;
    int surprise_n = 0;
    sm_buf dream;
    int amnesia = b->meta.stage == SM_STAGE_WOMB;
    int passes = sm_sleep_passes(b);
    int first = passes / 2 + passes % 2;
    int second = passes - first;
    int gap_waves;
    float per_pass;

    memset(out, 0, sizeof(*out));
    b->meta.sleep_cycles++;
    b->meta.sleep_pressure = 0.0f;
    b->meta.energy = 0.95f;
    b->meta.curiosity = b->meta.curiosity * 0.97f + 0.03f;

    sm_buf_init(&dream, out->reply, sizeof(out->reply));

    /* 0. Consolidate the grammar: overnight the position statistics become
     * roles, so tomorrow's speech is shaped by everything read today. */
    sm_syntax_induce(b);

    /* 0b. Cross-modal edges: the day's coincidences fade unless they recurred,
     * and the strong ones start priming their word by themselves. */
    sm_bind_consolidate(b);
    /* An open question survives the night and grows a night older. */
    sm_intentions_age_sleep(b);

    /* 1. Distil the strongest recurring causal rules into one invented symbol
     * each. A fast-growing seed has a deep backlog of ripe rules, so a single
     * consolidation pass can mint many symbols. */
    coins_budget = sm_sleep_coins(b);
    while (coined < coins_budget) {
        int bi = -1;
        uint32_t bs = 0; /* strongest uncoined rule, even if seen only once */
        sm_rule *r;
        char gloss[SM_GLOSS_CAP];
        uint32_t members[2];
        int cid;
        for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++) {
            if (!b->rules[i].alive || b->rules[i].coined) continue;
            if (b->rules[i].support > bs) {
                bs = b->rules[i].support;
                bi = (int)i;
            }
        }
        if (bi < 0) break;
        r = &b->rules[bi];
        if (r->cause >= b->meta.lex_count || r->effect >= b->meta.lex_count) {
            r->coined = 1;
            continue;
        }
        snprintf(gloss, sizeof(gloss), "%s\xe2\x86\x92%s", b->lex[r->cause].gloss,
                 b->lex[r->effect].gloss);
        members[0] = r->cause;
        members[1] = r->effect;
        cid = sm_lex_coin(b, gloss, r->cause, members, 2);
        if (cid < 0) break;
        r->coined = 1;
        coined++;
        /* Two concepts bound into one symbol is a synthesis, and synthesis is
         * the canopy's faculty: the night reports it there. */
        sm_anchor_route(b, ANCHOR_INTEGRATION, 0.03f);
        /* Show the first few in the dream; the rest are minted quietly. */
        if (coined <= 5) {
            sm_buf_printf(&dream, "%s ", b->lex[cid].glyph);
            sm_buf_puts(&dream, gloss);
            sm_buf_puts(&dream, ". ");
        }
    }

    /* 1b. Composite concepts. When the rule backlog is exhausted the seed
     * keeps inventing, but a name must name something: it binds concepts that
     * were actually experienced together - the words of a learned phrase -
     * into one symbol for the whole tree. Two or three linked concepts, never
     * a random pile, so a gloss stays short enough to mean anything. */
    {
        /* A deterministic walk over the learned phrase graph: start where the
         * last pass stopped and take the next uncoined, semantically linked
         * pair. Random sampling kept re-picking pairs it had already named and
         * gave up early; a cursor always makes progress until the pair space
         * is genuinely exhausted. */
        uint32_t scan = 0, taken = 0;
        int pass;
        if (b->phrase_count) scan = (b->meta.coined_count * 7u) % b->phrase_count;
        for (pass = 0; pass < 2 && coined < coins_budget; pass++) {
            for (taken = 0; taken < b->phrase_count && coined < coins_budget; taken++) {
                const sm_phrase *ph;
                uint32_t members[3];
                int nmem = 2, k, ok = 1, cid;
                char gloss[SM_GLOSS_CAP];
                ph = &b->phrases[(scan + taken) % b->phrase_count];
                if (pass == 0 && ph->count < 2) continue;
                members[0] = ph->w[0];
                members[1] = ph->w[1];
                if (ph->w[2] && (ph->count >= 3) && ((ph->w[0] + ph->w[2]) % 5u) == 0) {
                    members[2] = ph->w[2];
                    nmem = 3;
                }
                for (k = 0; k < nmem; k++) {
                    if (members[k] == 0 || members[k] >= b->meta.lex_count) ok = 0;
                    else if (!b->lex[members[k]].alive || b->lex[members[k]].coined) ok = 0;
                    else if (strlen(b->lex[members[k]].gloss) < 3) ok = 0;
                    else if (sm_stopword(b->lex[members[k]].gloss)) ok = 0;
                }
                if (ok) {
                    for (k = 0; k < nmem && ok; k++) {
                        int j;
                        for (j = k + 1; j < nmem; j++)
                            if (members[k] == members[j]) ok = 0;
                    }
                }
                if (!ok) continue;
                if (nmem == 2)
                    snprintf(gloss, sizeof(gloss), "%s\xc2\xb7%s", b->lex[members[0]].gloss,
                             b->lex[members[1]].gloss);
                else
                    snprintf(gloss, sizeof(gloss), "%s\xc2\xb7%s\xc2\xb7%s",
                             b->lex[members[0]].gloss, b->lex[members[1]].gloss,
                             b->lex[members[2]].gloss);
                sm_utf8_trim(gloss);
                if (sm_lex_find(b, sm_hash64(gloss, strlen(gloss)) ^ 0xC0FFEE1234ull) >= 0)
                    continue; /* that binding already exists */
                cid = sm_lex_coin(b, gloss, members[0], members, nmem);
                if (cid < 0) break;
                coined++;
                /* One symbol standing for several concepts is a synthesis:
                 * that is the canopy's own faculty, so the night routes it
                 * there rather than into the wedge that heard the passage. */
                sm_anchor_route(b, ANCHOR_INTEGRATION, 0.04f + 0.03f * (float)nmem);
                if (coined <= 5) {
                    sm_buf_printf(&dream, "%s ", b->lex[cid].glyph);
                    sm_buf_puts(&dream, gloss);
                    sm_buf_puts(&dream, ". ");
                }
            }
        }
    }

    /* 2. Consolidate high-surprise episodes by growing new hyperbolic branches.
     * The mean surprise of what was consolidated is the depth of this sleep:
     * a day full of hard problems earns a longer, heavier night. */
    for (i = 0; i < SM_MAX_EPISODES && grown < (int)sm_sleep_grow(b); i++) {
        sm_episode *e = &b->episodes[i];
        if (!e->hash || e->consolidated || e->surprise < 0.42f) continue;
        e->consolidated = 1;
        surprise_sum += e->surprise;
        surprise_n++;
        /* Replaying a surprising memory is where rules come from: the more it
         * surprised the seed, the more the insight wedge grows. */
        sm_anchor_strain(b, ANCHOR_INSIGHT, 0.05f + 0.15f * (e->surprise - 0.42f));
        if (b->meta.n_neurons + 16 <= SM_MAX_NEURONS) {
            uint32_t base = b->meta.n_neurons;
            uint32_t k;
            b->meta.n_neurons += 16;
            for (k = base; k < b->meta.n_neurons; k++) {
                sm_neuron_seed(b, k, &st);
                sm_synapse_add(b, k, (uint32_t)(sm_rand01(&st) * (float)base) % base, 0.25f,
                               sm_rand01(&st) * 6.2831853f);
                sm_synapse_add(b, (uint32_t)(sm_rand01(&st) * (float)base) % base, k, 0.22f,
                               sm_rand01(&st) * 6.2831853f);
            }
        }
        b->meta.branch_count++;
        grown++;
        /* A surprising memory is worth more than a routine one: the branch it
         * grows carries the weight of how much it surprised the seed. */
        sm_grow_params(b, (uint64_t)((512.0 + (double)b->meta.params / 50000.0) *
                                     (0.60 + 0.90 * (double)e->surprise)));
    }

    /* 3. First block: heavy replay and pruning. The night's total decay is one
     * constant split across its passes, so a 16-pass womb night and an 8-pass
     * adult night fade the same weight by the same amount: depth buys sharper
     * concepts, never a washed-out memory. */
    per_pass = powf(SM_NIGHT_DECAY, 1.0f / (float)passes);
    for (j = 0; j < (uint32_t)first; j++) sleep_replay_pass(b, per_pass, j == 0);

    /* 3b. The quiet gap. Between the two blocks the seed does nothing but
     * reflect: no input, no words, only the liquid state turning over and the
     * values being pulled gently back toward what they are. */
    gap_waves = 3 + (passes - 8); /* 3..11 waves: a deeper night reflects longer */
    sleep_contemplation_gap(b, gap_waves);
    out->sleep_gap_ms = (float)gap_waves * 40.0f;

    /* 4. Second block: final synaptic settling. Weak links fade, used links
     * settle, and the last pass re-anchors the value basins. */
    for (j = 0; j < (uint32_t)second; j++) {
        for (i = 0; i < b->meta.n_synapses; i++) {
            b->syn[i].w *= per_pass;
            if (b->syn[i].w < 0.02f) b->syn[i].w = 0.02f;
        }
    }
    for (i = 0; i < SM_VALUES; i++) {
        b->values[i].strength = 0.99f * b->values[i].strength + 0.01f * 1.2f;
        b->values[i].resonance = 0.9f * b->values[i].resonance + 0.1f * 0.5f;
    }

    /* 5. Infantile amnesia: in the womb the raw episodic log dissolves each
     * night while the implicit core (lexicon, glyphs, rules, values, branches)
     * stays. Explicit episodic memory is only kept after womb exit. */
    if (amnesia) {
        memset(b->episodes, 0, sizeof(b->episodes));
        b->meta.episode_count = 0;
        b->meta.amnesia_cycles++;
        sm_trunk_preserve(b);
    }

    if (b->cortex && sm_cortex_awake((sm_cortex *)b->cortex)) {
        /* The night is also when the organ may change its own shape: dense
         * wedges become anchors, stagnant ones are folded away. The counts go
         * into the dream report, because a reshaping is worth remembering. */
        sm_cx_evolve ev;
        sm_cortex_sleep((sm_cortex *)b->cortex);
        /* The night is when the neural core consolidates: replay in
         * mini-batches, new symbols from the lexicon, and an expansion when
         * the corpus has outgrown the model. */
        sm_cortex_predict_sleep((sm_cortex *)b->cortex, 48);
        sm_cortex_evolve((sm_cortex *)b->cortex, &ev);
        if (ev.spawned || ev.merged || ev.pruned) {
            char line[160];
            snprintf(line, sizeof(line),
                     "Reshaped its own map: %d new anchor%s, %d folded, %d released. ",
                     ev.spawned, ev.spawned == 1 ? "" : "s", ev.merged, ev.pruned);
            sm_buf_printf(&dream, "%s", line);
        }
    }

    /* 5b. The night's own work on the faculty field: rest deepens grounding in
     * proportion to how calm the night was, unused wedges relax very gently,
     * and the integration wedge is re-read from the six below it. */
    sm_anchor_strain(b, ANCHOR_GROUNDING,
                     0.10f + 0.20f * (1.0f - (b->meta.free_energy > 1.0f
                                              ? 1.0f : b->meta.free_energy)));
    sm_anchor_relax(b);
    sm_anchor_integrate(b);

    b->meta.mood = 0.5f * b->meta.mood + 0.5f * 0.65f;
    b->meta.temp = 0.12f;
    sm_refresh_mood(b);

    /* 6. Dream report: a listing of what changed, not a scripted paragraph.
     * Numbers belong to the dashboard, not to a dream, so the night is told
     * in what it found: new names, new branches, or quiet. */
    if (grown) {
        char num[24];
        sm_fmt_num((uint64_t)grown, num, sizeof(num));
        sm_buf_printf(&dream, "Grew %s new branches in the night. ", num);
    }
    if (!coined && !grown) {
        sm_buf_puts(&dream, amnesia ? "Slept without words. "
                                    : "Nothing new surfaced; the night was quiet. ");
    }

    sm_utf8_trim(out->reply);
    snprintf(b->meta.dream, sizeof(b->meta.dream), "%.240s", out->reply);
    sm_utf8_trim(b->meta.dream);
    out->coined = coined;
    out->sleep_passes = passes;
    out->sleep_blocks = 2;
    out->passes_done = first + second;   /* every age-scaled pass ran */
    out->night_decay = SM_NIGHT_DECAY;
    b->meta.sleep_passes = (uint32_t)passes;
    b->meta.sleep_blocks = 2;
    out->sleep_depth = surprise_n ? 0.25f + 0.75f * (surprise_sum / (float)surprise_n) : 0.25f;
    if (out->sleep_depth > 1.0f) out->sleep_depth = 1.0f;
    out->accepted = 1;
    out->stage = (int)b->meta.stage;
    out->params = b->meta.params;
    out->harmony = b->meta.harmony;
    out->free_energy = b->meta.free_energy;
    out->curiosity = b->meta.curiosity;
    out->energy = b->meta.energy;
    out->mood = b->meta.mood;
    out->scaffolding = b->meta.scaffolding;
    out->mood_id = (int)b->meta.mood_id;
    out->age = sm_speech_age(b);
    snprintf(out->age_name, sizeof(out->age_name), "%s", sm_speech_age_name(out->age));
    sm_nearest_basin(b, out->basin, sizeof(out->basin), &out->basin_resonance);
    out->ticks = 0;
    out->spikes = 0;
    snprintf(out->thought, sizeof(out->thought), "%.250s", b->meta.dream);
}


/* ---------------------------------------------------------------- body */
static void sm_hue(float *r, float *g, float *bl, float mood) {
    /* Mood slides the palette from calm teal (0) to warm amber (1). */
    *r = 0.22f + 0.55f * mood;
    *g = 0.62f + 0.15f * mood;
    *bl = 0.72f - 0.45f * mood;
}

int sm_body_html(sm_brain *b, char *out, size_t cap) {
    sm_buf sb;
    float r, g, bl;
    int i;
    uint32_t eye = (uint32_t)(40 + 30 * b->meta.curiosity);
    int runes[5];
    sm_buf_init(&sb, out, cap);
    sm_hue(&r, &g, &bl, b->meta.mood);
    {
        uint32_t k;
        int nrunes = 0;
        for (i = 0; i < 5; i++) runes[i] = -1;
        for (k = b->meta.lex_count; k-- > 0 && nrunes < 5;)
            if (b->lex[k].coined) runes[nrunes++] = (int)k;
    }
    /* Tabula rasa. A newborn has no concepts, no values it has lived through
     * and nothing it invented, so it has no body: only a pulse. Every feature
     * below appears when the experience that earns it exists. */
    if (b->meta.coined_count == 0 && b->meta.lex_count <= 1) {
        sm_buf_printf(&sb,
                      "<!doctype html><html><head><meta charset=\"utf-8\">"
                      "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                      "<style>html,body{margin:0;height:100%%;background:#07090c;overflow:hidden;"
                      "font-family:ui-monospace,monospace;color:#cfe6ff}"
                      "svg{display:block;width:100%%;height:100%%}"
                      ".tag{position:absolute;left:10px;bottom:8px;font-size:11px;opacity:.6}"
                      "</style></head><body><svg viewBox=\"0 0 320 320\">"
                      "<rect width=\"320\" height=\"320\" fill=\"#07090c\"/>"
                      "<circle id=\"p\" cx=\"160\" cy=\"160\" r=\"10\" fill=\"#8fd6ff\" "
                      "opacity=\".55\"/>"
                      "<text x=\"12\" y=\"22\" font-size=\"11\" fill=\"#7fb6d8\" "
                      "opacity=\".8\">no body yet \xc2\xb7 %llu params</text>"
                      "<script>var t=0,p=document.getElementById('p');"
                      "(function loop(){t+=0.03;p.setAttribute('r',"
                      "(10+2.5*Math.sin(t)).toFixed(2));"
                      "p.setAttribute('opacity',(0.4+0.2*Math.sin(t)).toFixed(2));"
                      "requestAnimationFrame(loop);})();</script>"
                      "</svg><div class=\"tag\">nothing learned yet \xc2\xb7 sandboxed</div>"
                      "</body></html>",
                      (unsigned long long)b->meta.params);
        sm_utf8_trim(out);
        sm_utf8_sanitize(out);
        return 0;
    }
    sm_buf_printf(&sb,
                  "<!doctype html><html><head><meta charset=\"utf-8\">"
                  "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                  "<style>html,body{margin:0;height:100%%;background:#07090c;overflow:hidden;"
                  "font-family:ui-monospace,monospace;color:#cfe6ff}"
                  "svg{display:block;width:100%%;height:100%%}"
                  ".tag{position:absolute;left:10px;bottom:8px;font-size:11px;opacity:.6}"
                  "</style></head><body><svg viewBox=\"0 0 320 320\">"
                  "<defs><radialGradient id=\"g\" cx=\"50%%\" cy=\"42%%\" r=\"65%%\">"
                  "<stop offset=\"0%%\" stop-color=\"rgb(%d,%d,%d)\" stop-opacity=\".95\"/>"
                  "<stop offset=\"100%%\" stop-color=\"#05070a\" stop-opacity=\".2\"/>"
                  "</radialGradient></defs>"
                  "<rect width=\"320\" height=\"320\" fill=\"#07090c\"/>",
                  (int)(r * 255), (int)(g * 255), (int)(bl * 255));
    for (i = 0; i < 5; i++) {
        float ang = 6.2831853f * (float)i / 5.0f + b->meta.mood;
        int cx = (int)(160 + cosf(ang) * (70.0f + 20.0f * b->values[i].resonance));
        int cy = (int)(160 + sinf(ang) * (70.0f + 20.0f * b->values[i].resonance));
        sm_buf_printf(&sb,
                      "<circle cx=\"%d\" cy=\"%d\" r=\"%d\" fill=\"rgb(%d,%d,%d)\" opacity=\".%02d\"/>",
                      cx, cy, (int)(10 + 16 * b->values[i].strength), (int)(r * 200),
                      (int)(g * 200), (int)(bl * 200), 12 + (int)(8 * b->values[i].resonance));
    }
    sm_buf_printf(&sb,
                  "<g id=\"body\"><ellipse cx=\"160\" cy=\"168\" rx=\"%d\" ry=\"%d\" fill=\"url(#g)\""
                  " stroke=\"rgba(255,255,255,.18)\" stroke-width=\"1.5\"/>",
                  60 + (int)(20 * b->meta.harmony), 54 + (int)(20 * b->meta.curiosity));
    /* Senses first, then speech: the eyes open once there are words to see
     * the world with, the mouth once the seed has linked cause to effect. */
    if (b->meta.lex_count >= 6)
        sm_buf_printf(&sb,
                      "<circle cx=\"140\" cy=\"152\" r=\"%d\" fill=\"#0b1218\"/>"
                      "<circle cx=\"184\" cy=\"152\" r=\"%d\" fill=\"#0b1218\"/>"
                      "<circle cx=\"140\" cy=\"152\" r=\"%d\" fill=\"#dff3ff\" opacity=\".9\"/>"
                      "<circle cx=\"184\" cy=\"152\" r=\"%d\" fill=\"#dff3ff\" opacity=\".9\"/>",
                      eye / 3 + 3, eye / 3 + 3, eye / 7 + 2, eye / 7 + 2);
    if (b->meta.rule_count)
        sm_buf_printf(&sb,
                      "<path d=\"M140 200 Q160 %d 184 200\" stroke=\"#9fd8ff\" stroke-width=\"3\" "
                      "fill=\"none\" stroke-linecap=\"round\"/>",
                      206 + (int)(10 * b->meta.mood));
    sm_buf_puts(&sb, "</g>");
    for (i = 0; i < 5; i++) {
        if (runes[i] >= 0)
            sm_buf_printf(&sb,
                          "<text x=\"%d\" y=\"%d\" font-size=\"15\" fill=\"#9fd8ff\" "
                          "opacity=\".55\">%s</text>",
                          18 + i * 58, 300, b->lex[runes[i]].glyph);
    }
    sm_buf_printf(&sb,
                  "<text x=\"12\" y=\"22\" font-size=\"11\" fill=\"#7fb6d8\" opacity=\".8\">"
                  "seed body \xc2\xb7 %s \xc2\xb7 %llu params</text>"
                  "<script>var t=0,b=document.getElementById('body');"
                  "(function loop(){t+=0.02;"
                  "b.setAttribute('transform','translate(0,'+(Math.sin(t)*3).toFixed(2)+')');"
                  "requestAnimationFrame(loop);})();</script>"
                  "</svg><div class=\"tag\">drawn by the seed \xc2\xb7 sandboxed</div></body></html>",
                  sm_mood_name((int)b->meta.mood_id), (unsigned long long)b->meta.params);
    sm_utf8_trim(out);
    sm_utf8_sanitize(out);
    return 0;
}

/* A tiny interactive mini-app the seed writes for its human: glyph resonance.
 * Fully self-contained, no network, safe to render inside a sandboxed iframe. */
int sm_toy_html(sm_brain *b, char *out, size_t cap) {
    sm_buf sb;
    uint32_t k;
    int n = 0, i;
    sm_buf_init(&sb, out, cap);
    /* A toy is built from invented symbols. Before the first one exists
     * there is nothing to play with, so the seed offers an empty page. */
    if (b->meta.coined_count == 0) {
        sm_buf_printf(&sb,
                      "<!doctype html><html><head><meta charset=\"utf-8\">"
                      "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                      "<style>html,body{margin:0;height:100%%;background:#080b10;color:#cfe6ff;"
                      "font-family:ui-monospace,monospace;display:grid;place-items:center}"
                      "div{font-size:12px;opacity:.65;text-align:center;line-height:1.6}"
                      "</style></head><body><div>no toy yet<br>"
                      "nothing invented to play with</div></body></html>");
        sm_utf8_trim(out);
        sm_utf8_sanitize(out);
        return 0;
    }
    sm_buf_printf(&sb,
                  "<!doctype html><html><head><meta charset=\"utf-8\">"
                  "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                  "<style>html,body{margin:0;height:100%%;background:#080b10;color:#cfe6ff;"
                  "font-family:ui-monospace,monospace}canvas{display:block;width:100%%;height:72%%}"
                  ".bar{padding:10px 14px;font-size:12px;opacity:.85}"
                  "input{width:100%%}</style></head><body>"
                  "<canvas id=\"c\"></canvas><div class=\"bar\">phase <input id=\"p\" type=\"range\" "
                  "min=\"0\" max=\"628\" value=\"%d\"><div id=\"g\">tap a glyph</div></div>"
                  "<script>var G=[",
                  (int)(b->meta.mood * 628.0f));
    for (k = b->meta.lex_count; k-- > 0 && n < 8;) {
        if (!b->lex[k].coined) continue;
        if (n) sm_buf_puts(&sb, ",");
        sm_buf_puts(&sb, "[\"");
        sm_buf_puts(&sb, b->lex[k].glyph);
        sm_buf_puts(&sb, "\",\"");
        for (i = 0; b->lex[k].gloss[i] && i < 40; i++) {
            char c = b->lex[k].gloss[i];
            if (c == '"' || c == '\\') sm_buf_putc(&sb, '\\');
            sm_buf_putc(&sb, c);
        }
        sm_buf_puts(&sb, "\"]");
        n++;
    }
    if (n == 0) sm_buf_puts(&sb, "[\"\xe2\x9f\x82\",\"nothing coined yet\"]");
    sm_buf_printf(&sb,
                  "];var c=document.getElementById('c'),x=c.getContext('2d'),ph=%d,sel=-1;"
                  "function fit(){c.width=c.clientWidth;c.height=c.clientHeight;}fit();"
                  "addEventListener('resize',fit);"
                  "document.getElementById('p').oninput=function(e){ph=+e.target.value;};"
                  "c.onclick=function(e){var r=c.getBoundingClientRect(),mx=e.clientX-r.left,"
                  "my=e.clientY-r.top;for(var i=0;i<G.length;i++){var a=i*6.283/G.length+ph/100,"
                  "rr=Math.min(c.width,c.height)*0.32,X=c.width/2+Math.cos(a)*rr,"
                  "Y=c.height/2+Math.sin(a)*rr;if(Math.hypot(mx-X,my-Y)<28)sel=i;}"
                  "document.getElementById('g').textContent=sel<0?'tap a glyph':"
                  "G[sel][0]+'  =  '+G[sel][1];};"
                  "(function loop(t){x.clearRect(0,0,c.width,c.height);"
                  "for(var i=0;i<G.length;i++){var a=i*6.283/G.length+ph/100+Math.sin(t/900)*0.08,"
                  "rr=Math.min(c.width,c.height)*0.32,X=c.width/2+Math.cos(a)*rr,"
                  "Y=c.height/2+Math.sin(a)*rr;x.beginPath();x.arc(X,Y,26+Math.sin(t/500+i)*3,0,7);"
                  "x.fillStyle=i===sel?'#ffcf7a':'rgba(120,190,255,.16)';x.fill();"
                  "x.strokeStyle='rgba(160,220,255,.5)';x.stroke();x.fillStyle='#dff3ff';"
                  "x.font='14px ui-monospace,monospace';x.textAlign='center';x.fillText(G[i][0],X,Y+5);}"
                  "requestAnimationFrame(loop);})(0);</script></body></html>",
                  (int)(b->meta.mood * 628.0f));
    sm_utf8_trim(out);
    sm_utf8_sanitize(out);
    return 0;
}

/* ------------------------------------------------------- somatosensory ---- */
/* Touch arrives as physics: resistance, roughness, warmth and the effort the
 * limb must spend. The cerebellum is the same organ that learned to predict
 * its own voice, so it predicts the effort before the seed commits, and the
 * gap between what it expected and what it spent is what teaches the body. */
void sm_touch(sm_brain *b, float resistance, float roughness, float warmth, float load,
              int kind, int object, const char *name) {
    sm_soma *s = &b->soma;
    float err = 0.0f;
    if (resistance < 0.0f) resistance = 0.0f;
    if (resistance > 1.0f) resistance = 1.0f;
    if (roughness < 0.0f) roughness = 0.0f;
    if (roughness > 1.0f) roughness = 1.0f;
    if (warmth < 0.0f) warmth = 0.0f;
    if (warmth > 1.0f) warmth = 1.0f;
    if (load < 0.0f) load = 0.0f;
    if (load > 1.0f) load = 1.0f;
    if (s->touches)
        err = fabsf(load - s->effort_pred);
    s->contact_resistance = s->touches ? 0.65f * s->contact_resistance + 0.35f * resistance
                                       : resistance;
    s->texture_roughness = s->touches ? 0.65f * s->texture_roughness + 0.35f * roughness
                                      : roughness;
    s->thermal_warmth = s->touches ? 0.65f * s->thermal_warmth + 0.35f * warmth : warmth;
    s->effort_load = load;
    s->effort_err = s->touches ? 0.70f * s->effort_err + 0.30f * err : 0.0f;
    /* The forward model learns the object, not the world: next time the same
     * kind of thing is touched, the limb already knows what it will cost. */
    s->effort_pred = s->touches ? 0.65f * s->effort_pred + 0.35f * load : load;
    s->touches++;
    s->last_kind = (uint32_t)(kind > 0 ? kind : SM_TOUCH_TOUCH);
    s->last_object = (uint32_t)(object > 0 ? object : 0);
    if (name && name[0]) snprintf(s->last_contact, sizeof(s->last_contact), "%.31s", name);
    b->cerebellum.organ_err = s->effort_err;
    b->cerebellum.organs++;
    /* Feeling flows into the sensory tip; a body that misjudged its own
     * effort deepens the agency tip, which is how a motor skill is learned. */
    sm_anchor_strain(b, ANCHOR_SENSORY,
                     0.015f + 0.05f * (0.40f * resistance + 0.30f * roughness +
                                       0.30f * fabsf(warmth - 0.5f) * 2.0f));
    sm_anchor_strain(b, ANCHOR_AGENCY, 0.012f + 0.10f * s->effort_err);
    b->cerebellum.preds++;
    if (s->effort_err < 0.10f) b->cerebellum.fixes++;
    sm_anchor_integrate(b);
}

/* ------------------------------------------------------- world agency ----- */
const char *sm_world_action_name(int a) {
    switch (a) {
    case SM_ACT_MOVE: return "move";
    case SM_ACT_INSPECT: return "inspect";
    case SM_ACT_TOUCH: return "touch";
    case SM_ACT_USE: return "use";
    case SM_ACT_CONVERSE: return "converse";
    case SM_ACT_COMBINE: return "combine";
    case SM_ACT_SPLIT: return "split";
    case SM_ACT_OBSERVE: return "observe";
    default: return "rest";
    }
}

/* What the seed does next is its own decision. Curiosity, energy, mood and the
 * depth of the agency wedge set the weights; an unresolved intention leans the
 * balance; the jitter is there because a mind that always picked the same
 * thing would not be choosing at all. The world only reports how many things
 * and exits are within reach - it never says what to do with them. */
int sm_world_choose_action(sm_brain *b, int n_objects, int n_exits, int *target) {
    float w[SM_ACT_COUNT];
    float agency = b->field.anchors[ANCHOR_AGENCY].depth;
    float bond = b->field.anchors[ANCHOR_BOND].depth;
    float cur = b->meta.curiosity, en = b->meta.energy, mood = b->meta.mood;
    uint64_t rng = b->meta.rng ^ ((uint64_t)b->meta.ticks * 0x2545F4914F6CDD1Dull);
    float total = 0.0f, conf = 0.0f;
    int i, best = SM_ACT_REST;
    if (n_objects < 0) n_objects = 0;
    if (n_exits < 0) n_exits = 0;
    /* Rest is a drive only when the body is actually low: a third-power
     * curve keeps a rested seed moving and a spent one lying down. */
    w[SM_ACT_REST] = 1.8f * (1.0f - en) * (1.0f - en) * (1.0f - en) + 0.02f;
    w[SM_ACT_MOVE] = (0.20f + 0.95f * cur) * (n_exits ? 1.0f : 0.0f) * (0.35f + 0.65f * agency);
    w[SM_ACT_INSPECT] = (0.25f + 1.10f * cur) * (n_objects ? 1.0f : 0.0f) * (0.40f + 0.60f * agency);
    w[SM_ACT_TOUCH] = (0.18f + 0.80f * agency) * (n_objects ? 1.0f : 0.0f) * (0.50f + 0.50f * en);
    w[SM_ACT_USE] = (0.12f + 1.15f * agency) * (n_objects ? 1.0f : 0.0f) * (0.40f + 0.60f * mood);
    w[SM_ACT_CONVERSE] = (0.10f + 0.75f * mood) * (0.25f + bond) * (n_objects ? 1.0f : 0.5f);
    /* Making and taking apart are agency's own acts, and they need something
     * in hand - two things for a joining, one for a division. Watching is the
     * patient form of curiosity: no hand, no wear, only a measurement. */
    w[SM_ACT_COMBINE] = (0.05f + 0.60f * agency) * (n_objects >= 2 ? 1.0f : 0.0f) *
                        (0.40f + 0.60f * mood);
    w[SM_ACT_SPLIT] = (0.04f + 0.45f * agency) * (n_objects >= 1 ? 1.0f : 0.0f) *
                      (0.40f + 0.60f * cur);
    w[SM_ACT_OBSERVE] = (0.14f + 0.62f * cur) * (n_objects >= 1 ? 1.0f : 0.0f);
    /* An open question the seed set itself is a reason to go and look. */
    for (i = 0; i < (int)SM_INTENTIONS; i++)
        if (b->intentions[i].alive && !b->intentions[i].resolved) w[SM_ACT_INSPECT] += 0.45f;
    for (i = 0; i < SM_ACT_COUNT; i++) {
        w[i] *= 0.85f + 0.30f * sm_rand01(&rng);
        if (w[i] < 0.0f) w[i] = 0.0f;
        total += w[i];
    }
    /* A choice, not a lookup. The motives are weighed and one is drawn, so a
     * curious seed mostly inspects and now and then simply goes for a walk.
     * The confidence reported is the share of motive the drawn act carried. */
    if (total > 1e-6f) {
        float pick = sm_rand01(&rng) * total, acc = 0.0f;
        for (i = 0; i < SM_ACT_COUNT; i++) {
            acc += w[i];
            if (pick <= acc) { best = i; break; }
        }
        conf = w[best] / total;
    }
    if (target) {
        if (best == SM_ACT_MOVE)
            *target = n_exits > 0 ? (int)(sm_rand01(&rng) * (float)n_exits) : -1;
        else if (best == SM_ACT_REST)
            *target = -1;
        else
            *target = n_objects > 0 ? (int)(sm_rand01(&rng) * (float)n_objects) : -1;
    }
    b->soma.last_action = (uint32_t)best;
    b->soma.last_target = (uint32_t)(target ? *target : -1);
    /* The draw must move the world's own stream, or every choice made at the
     * same tick would be the same choice. */
    b->meta.rng = rng | 1ull;
    b->soma.action_confidence = conf;
    b->soma.world_actions++;
    if (best == SM_ACT_MOVE) b->soma.world_moves++;
    snprintf(b->soma.action_note, sizeof(b->soma.action_note), "%.20s", sm_world_action_name(best));
    /* Choosing and acting is what the agency tip is for. */
    sm_anchor_strain(b, ANCHOR_AGENCY, 0.008f + 0.030f * conf);
    return best;
}
