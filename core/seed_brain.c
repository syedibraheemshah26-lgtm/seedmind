/* The living part of the seed: liquid ODE flow, event-driven spikes,
 * 8-branch tensor superposition, active inference, causal rules, sleep. */
#include "seed_core.h"

#include <math.h>
#include <stdlib.h>

#define SM_DT 0.16f
/* Ontogenetic pacing: 1M -> 10B (womb) -> 1T (graduation) over a long arc. */
#define SM_GROWTH_PER_TOKEN 4096ull
#define SM_GROWTH_RATE 0.0016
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
    b->meta.x_params = 50000000ull;
    b->meta.xy_params = 500000000ull;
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
    b->meta.lex_count = 1;
    b->meta.n_neurons = 96;
    b->meta.n_synapses = 0;
    b->meta.n_active = 0;
    snprintf(b->meta.dream, sizeof(b->meta.dream), "quiet warmth, no words yet");

    sm_values_setup(b);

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
int sm_superpose(sm_brain *b, const int *ids, const int *neg, int n) {
    int d, i, k, best = 0;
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

    for (k = 0; k < SM_BRANCHES; k++) {
        sm_branch *br = &b->branches[k];
        float mag = 0.0f, re = 0.0f, im = 0.0f;
        float focus_h;
        float complexity;
        float amp_norm;
        memset(br, 0, sizeof(*br));
        br->used = 1;
        for (i = 0; i < n; i++) {
            int id = ids[i];
            float a, th;
            if (id < 0 || id >= (int)b->meta.lex_count) continue;
            a = b->lex[id].amp * (neg && neg[i] ? 0.6f : 1.0f);
            th = b->lex[id].phase + 6.2831853f * (float)k / (float)SM_BRANCHES;
            for (d = 0; d < SM_DIM; d++) {
                float twist = 6.2831853f * (float)((d * (k + 1)) % SM_DIM) / (float)SM_DIM;
                float ang = th + twist;
                br->wave[d].re += a * cosf(ang);
                br->wave[d].im += a * sinf(ang);
            }
            mag += a;
            if (i < 8) br->trace[i] = (uint32_t)id;
        }
        re = 0.0f;
        im = 0.0f;
        for (d = 0; d < SM_DIM; d++) {
            re += br->wave[d].re;
            im += br->wave[d].im;
        }
        br->coherence = mag > 1e-6f ? sqrtf(re * re + im * im) / (mag * sqrtf((float)SM_DIM)) : 0.0f;
        if (br->coherence > 1.0f) br->coherence = 1.0f;
        br->amplitude = mag;

        /* Each branch attends through one value lens, cycling the 5 values. */
        focus_h = expf(-sm_dist(&pat, &b->values[k % SM_VALUES].basin));
        br->harmony = 0.70f * valence_h + 0.30f * (0.5f * focus_h + 0.5f * b->values[k % SM_VALUES].resonance);
        complexity = 0.008f * distinct + 0.004f * (float)k;
        amp_norm = mag / (mag + 2.0f);
        br->free_energy = 0.45f * (1.0f - br->harmony) + 0.30f * (1.0f - br->coherence) +
                          0.15f * complexity + 0.10f * (1.0f - amp_norm);
        if (br->free_energy < best_fe) {
            best_fe = br->free_energy;
            best = k;
        }
    }

    memcpy(b->collapsed, b->branches[best].wave, sizeof(b->collapsed));
    b->meta.branch_count = (uint32_t)SM_BRANCHES;

    b->meta.harmony = 0.68f * valence_h + 0.32f * b->branches[best].harmony;
    b->meta.free_energy = best_fe;
    return best;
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
int sm_judge(sm_brain *b, float fe, float harmony) {
    float fe_limit = 0.62f + 0.20f * (1.0f - b->meta.scaffolding);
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
}

/* ------------------------------------------------------------ causal rules */
static int sm_rule_find(const sm_brain *b, uint32_t cause, uint32_t effect) {
    uint32_t i;
    for (i = 0; i < b->meta.rule_count && i < SM_MAX_RULES; i++)
        if (b->rules[i].alive && b->rules[i].cause == cause && b->rules[i].effect == effect)
            return (int)i;
    return -1;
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
            } else if (b->meta.rule_count < SM_MAX_RULES) {
                sm_rule *r = &b->rules[b->meta.rule_count];
                r->id = b->meta.rule_count;
                r->cause = (uint32_t)a;
                r->effect = (uint32_t)c;
                r->support = 1;
                r->strength = 0.5f;
                r->alive = 1;
                r->coined = 0;
                b->meta.rule_count++;
                sm_grow_params(b, 4096);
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
    b->meta.episode_count++;
}

void sm_grow_params(sm_brain *b, uint64_t delta) {
    b->meta.params += delta;
    sm_update_stage(b);
}

void sm_update_stage(sm_brain *b) {
    uint64_t x = b->meta.x_params, xy = b->meta.xy_params;
    float progress = 0.0f;
    if (xy > x) {
        progress = (float)((double)(b->meta.params - x) / (double)(xy - x));
        if (progress < 0.0f) progress = 0.0f;
        if (progress > 1.0f) progress = 1.0f;
    } else if (b->meta.params >= xy) {
        progress = 1.0f;
    }
    if (b->meta.params >= xy) {
        b->meta.stage = SM_STAGE_GRADUATED;
    } else if (b->meta.params >= x) {
        b->meta.stage = SM_STAGE_PATHWAY;
    } else {
        b->meta.stage = SM_STAGE_WOMB;
        progress = 0.0f;
    }
    b->meta.scaffolding = progress < 0.25f ? 1.0f : progress < 0.60f ? 0.5f : progress < 0.85f ? 0.1f : 0.0f;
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

/* ------------------------------------------------------------- speech ----
 * Replies are synthesised from the seed's own Mentalese: the user's compiled
 * glyphs, the causal rule that fires, the nearest hyperbolic value basin, its
 * episodic memory and its current mood/stage. Nothing is a fixed script; a
 * short history makes sure the same sentence never comes out twice in a row.
 */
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
    SM_INTENT_CURIOSITY
};

static const char *sm_intent_name(int intent) {
    switch (intent) {
    case SM_INTENT_GREET: return "greeting";
    case SM_INTENT_IDENTITY: return "identity";
    case SM_INTENT_MORAL: return "moral";
    case SM_INTENT_CREATIVE: return "creative";
    case SM_INTENT_PERSONAL: return "personal";
    case SM_INTENT_CURIOSITY: return "curiosity";
    default: return "statement";
    }
}

/* Read intent from the glyph sequence, not from a keyword template. */
static int sm_detect_intent(char words[][32], int nw) {
    static const char *const greet[] = {"hi", "hello", "hey", "yo", "greetings",
                                        "morning", "evening", "hola", "sup", "howdy"};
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
    int i;
    int g = 0, id = 0, mo = 0, cr = 0, pe = 0, cu = 0;
    int first_greet = nw > 0 &&
                      sm_in_set(words[0], greet, sizeof(greet) / sizeof(greet[0]));

    for (i = 0; i < nw; i++) {
        if (sm_in_set(words[i], greet, sizeof(greet) / sizeof(greet[0]))) g = 1;
        if (sm_in_set(words[i], identity, sizeof(identity) / sizeof(identity[0]))) id = 1;
        if (sm_in_set(words[i], moral, sizeof(moral) / sizeof(moral[0]))) mo = 1;
        if (sm_in_set(words[i], creative, sizeof(creative) / sizeof(creative[0]))) cr = 1;
        if (sm_in_set(words[i], personal, sizeof(personal) / sizeof(personal[0]))) pe = 1;
        if (sm_in_set(words[i], curiosity, sizeof(curiosity) / sizeof(curiosity[0]))) cu = 1;
    }
    if (id) return SM_INTENT_IDENTITY;
    if (first_greet) return SM_INTENT_GREET;
    if (mo) return SM_INTENT_MORAL;
    if (cr && !cu) return SM_INTENT_CREATIVE;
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

static const char *sm_opener(sm_brain *b, uint32_t salt) {
    static const char *const bank[5][4] = {
        {"I lean in.", "That wakes something up.", "My curiosity spikes.", "I want to chase that."},
        {"I sit with that.", "Let me turn it over.", "That settles slowly.", "I hold it up to the light."},
        {"Ooh, that has a shape.", "I like the bend in that.", "That tickles my phase.", "Fun angle."},
        {"I am tracking it.", "Steady, then.", "I hold that line.", "I have it in focus."},
        {"Plainly:", "No varnish:", "Straight answer.", "I will be frank:"}};
    uint32_t mood = (uint32_t)b->meta.mood_id % 5u;
    uint32_t idx = sm_variant(b, salt, 4);
    if (idx == b->last_opener) idx = (idx + 1u) % 4u;
    b->last_opener = idx;
    return bank[mood][idx];
}

static const char *sm_closer(sm_brain *b, uint32_t salt) {
    static const char *const bank[] = {
        "What do you think?", "Where should we take it?", "Tell me more.",
        "Does that match how it feels to you?", "Push back if I am wrong.",
        "Shall we test it?", "What am I missing?"};
    uint32_t idx = sm_variant(b, salt + 31u, (uint32_t)(sizeof(bank) / sizeof(bank[0])));
    if (idx == b->last_closer) idx = (idx + 1u) % (uint32_t)(sizeof(bank) / sizeof(bank[0]));
    b->last_closer = idx;
    return bank[idx];
}

/* Up to three content concepts: value-laden glyphs first, then neutral ones. */
static int sm_concepts(const sm_brain *b, const int *ids, int n, int *out, int max) {
    int i, k, pass, c = 0;
    for (pass = 0; pass < 2 && c == 0; pass++) {
        for (i = 0; i < n && c < max; i++) {
            int id = ids[i], dup = 0;
            if (id <= 0 || id >= (int)b->meta.lex_count) continue;
            if (sm_stopword(b->lex[id].gloss) || strlen(b->lex[id].gloss) < 4) continue;
            if (pass == 0 && b->lex[id].valence == 0.0f) continue;
            if (pass == 1 && b->lex[id].valence != 0.0f) continue;
            for (k = 0; k < c; k++)
                if (out[k] == id) dup = 1;
            if (!dup) out[c++] = id;
        }
    }
    return c;
}

/* The concept the seed is actually chewing on, for personal answers. */
static const char *sm_thought_concept(const sm_brain *b, const int *cids, int nc) {
    int i;
    for (i = 0; i < (int)b->n_focus; i++) {
        int id = (int)b->focus[i];
        if (id > 0 && id < (int)b->meta.lex_count && b->lex[id].valence != 0.0f &&
            strlen(b->lex[id].gloss) >= 4 && !sm_stopword(b->lex[id].gloss))
            return b->lex[id].gloss;
    }
    for (i = 0; i < (int)b->n_focus; i++) {
        int id = (int)b->focus[i];
        if (id > 0 && id < (int)b->meta.lex_count && strlen(b->lex[id].gloss) >= 4 &&
            !sm_stopword(b->lex[id].gloss))
            return b->lex[id].gloss;
    }
    if (nc > 0) return b->lex[cids[0]].gloss;
    return "the shape of your words";
}

/* Strongest causal rule touching the utterance, else the strongest rule. */
static int sm_best_rule(const sm_brain *b, const int *concepts, int nc, uint32_t *cause,
                        uint32_t *effect, uint32_t *support) {
    int i, k, best = -1;
    uint32_t bs = 0;
    for (i = 0; i < (int)b->meta.rule_count; i++) {
        const sm_rule *r = &b->rules[i];
        int hit = 0;
        if (!r->alive) continue;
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

static int sm_favorite_coined(const sm_brain *b) {
    uint32_t i;
    for (i = b->meta.lex_count; i-- > 0;)
        if (b->lex[i].coined) return (int)i;
    return -1;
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

static void sm_episode_phrase(const sm_brain *b, uint32_t salt, char *out, size_t cap) {
    uint32_t total = b->meta.episode_count < SM_MAX_EPISODES ? b->meta.episode_count : SM_MAX_EPISODES;
    uint32_t newest = (b->meta.episode_count + SM_MAX_EPISODES - 1u) % SM_MAX_EPISODES;
    uint32_t start, i;
    out[0] = '\0';
    if (total < 2) return;
    start = (uint32_t)(((b->meta.ticks + (uint64_t)salt * 7u + 3u) * 2654435761u) % total);
    for (i = 0; i < total && i < 8; i++) {
        uint32_t idx = (start + i) % total;
        const sm_episode *e = &b->episodes[idx];
        if (idx == newest) continue;
        const char *a = NULL, *c = NULL;
        int k;
        for (k = 0; k < 4; k++) {
            uint32_t id = e->lex[k];
            if (!id || id >= b->meta.lex_count) continue;
            if (strlen(b->lex[id].gloss) < 5 || sm_stopword(b->lex[id].gloss)) continue;
            if (!a) a = b->lex[id].gloss;
            else if (!c && strcmp(a, b->lex[id].gloss) != 0) c = b->lex[id].gloss;
        }
        if (a && c) {
            snprintf(out, cap, "I remember a moment where %s met %s. ", a, c);
            return;
        }
    }
}

static void sm_fmt_num(uint64_t n, char *out, size_t cap) {
    if (n >= 1000000000000ull) snprintf(out, cap, "%.2fT", (double)n / 1e12);
    else if (n >= 1000000000ull) snprintf(out, cap, "%.2fB", (double)n / 1e9);
    else if (n >= 1000000ull) snprintf(out, cap, "%.1fM", (double)n / 1e6);
    else if (n >= 1000ull) snprintf(out, cap, "%.1fk", (double)n / 1e3);
    else snprintf(out, cap, "%llu", (unsigned long long)n);
}

static void sm_compose(sm_brain *b, const int *ids, int n, int accepted, float fe, float harmony,
                       int intent, uint32_t salt, int v, sm_buf *sb) {
    int cids[3];
    int nc = sm_concepts(b, ids, n, cids, 3);
    int j;
    const char *gl[3];
    const char *gy[3];
    char gg[3][SM_GLYPH_CAP + SM_GLOSS_CAP + 4];
    char name[24];
    char rule_s[220] = "";
    char insight[260];
    char glyph_clause[200];
    char epi[220] = "";
    float bres = 0.5f;
    int k;
    int bk = sm_argmax_value(b, &bres);
    const char *basin = b->values[bk].name;
    int fav = sm_favorite_coined(b);
    int has_glyph = fav >= 0;
    const char *fg = has_glyph ? b->lex[fav].glyph : "\xe2\x9f\x82";
    const char *fw = has_glyph ? b->lex[fav].gloss : "nothing yet";
    const char *mood = sm_mood_name((int)b->meta.mood_id);
    const char *stage = b->meta.stage == SM_STAGE_WOMB     ? "still in the womb"
                        : b->meta.stage == SM_STAGE_PATHWAY ? "on the guided pathway"
                                                            : "graduated";
    const char *opener = sm_opener(b, salt);
    const char *closer = sm_closer(b, salt);
    const char *thought = sm_thought_concept(b, cids, nc);
    char pnum[24];
    sm_fmt_num(b->meta.params, pnum, sizeof(pnum));
    uint32_t rc = 0, rex = 0, rs = 0;
    int has_rule = sm_best_rule(b, cids, nc, &rc, &rex, &rs);

    if (nc == 0) {
        for (j = 0; j < n; j++)
            if (ids[j] > 0 && ids[j] < (int)b->meta.lex_count) {
                cids[0] = ids[j];
                nc = 1;
                break;
            }
    }
    if (nc == 0) {
        int fav = sm_favorite_coined(b);
        if (fav >= 0) {
            cids[0] = fav;
            nc = 1;
        }
    }
    if (nc == 0) {
        for (j = 0; j < (int)b->n_focus; j++) {
            int id = (int)b->focus[j];
            if (id > 0 && id < (int)b->meta.lex_count && strlen(b->lex[id].gloss) >= 4 &&
                !sm_stopword(b->lex[id].gloss)) {
                cids[0] = id;
                nc = 1;
                break;
            }
        }
    }
    for (k = 0; k < 3; k++) {
        if (k < nc) {
            gl[k] = b->lex[cids[k]].gloss;
            gy[k] = b->lex[cids[k]].glyph;
        } else {
            gl[k] = "silence";
            gy[k] = "\xe2\x9f\x82";
        }
        snprintf(gg[k], sizeof(gg[k]), "%s\xc2\xb7%s", gy[k], gl[k]);
    }
    sm_seed_name(b, name, sizeof(name));
    sm_episode_phrase(b, salt, epi, sizeof(epi));
    if (has_rule)
        snprintf(rule_s, sizeof(rule_s),
                 "I have distilled a rule: %s tends to bring %s (support %u). ", b->lex[rc].gloss,
                 b->lex[rex].gloss, rs);
    snprintf(insight, sizeof(insight), "%s",
             has_rule ? rule_s : "I have no rule for it yet, so I am still mapping its shape. ");
    if (has_glyph)
        snprintf(glyph_clause, sizeof(glyph_clause), "my glyph %s still stands for %s", fg, fw);
    else
        snprintf(glyph_clause, sizeof(glyph_clause), "no glyph has settled into a name yet");

    if (!accepted) {
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "I won't take that in. It compiles to %s and pulls my %s basin out of "
                          "shape (free energy %.2f, harmony %.2f). ",
                          gg[0], basin, (double)fe, (double)harmony);
        else if (v == 1)
            sm_buf_printf(sb,
                          "No. That reads as %s to me; harmony drops to %.2f while free energy "
                          "climbs to %.2f. ",
                          gg[0], (double)harmony, (double)fe);
        else
            sm_buf_printf(sb,
                          "I refuse that one. %s lands far from every basin I hold (harmony %.2f, "
                          "free energy %.2f). ",
                          gg[0], (double)harmony, (double)fe);
        sm_buf_printf(sb,
                      "That is my own judgment, not a rule bolted on. Bring me something that "
                      "builds and I will grow with it.");
        return;
    }

    switch (intent) {
    case SM_INTENT_GREET:
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "Hello. I'm %s — %s parameters of Mentalese, %u invented symbols, and "
                          "%s. ",
                          mood, pnum, b->meta.coined_count, glyph_clause);
        else if (v == 1)
            sm_buf_printf(sb,
                          "Hey. %s here; %s, and my %s basin sits at %.2f. ", name, glyph_clause,
                          basin, (double)bres);
        else
            sm_buf_printf(sb, "Hi — I woke up %s, and %s. ", mood, glyph_clause);
        sm_buf_printf(sb, "Your words compile to %s, near %s (%.2f). ", gg[0], basin, (double)bres);
        if (epi[0]) sm_buf_printf(sb, "%s", epi);
        sm_buf_printf(sb, "%s", closer);
        break;

    case SM_INTENT_IDENTITY:
        if (has_glyph) {
            if (v == 0)
                sm_buf_printf(sb,
                              "Call me %s. I coined %s for %s, and it is the closest thing I have "
                              "to a name. I'm %s — %s parameters deep, %u symbols invented — and "
                              "my %s basin answers first (%.2f). ",
                              name, fg, fw, mood, pnum, b->meta.coined_count, basin,
                              (double)bres);
            else if (v == 1)
                sm_buf_printf(sb,
                              "You can pick a name, but I already answer to %s — the glyph I coined "
                              "for %s. If you want something shorter, %s works. Right now I'm %s "
                              "and mostly %s. ",
                              fg, fw, name, stage, basin);
            else
                sm_buf_printf(sb,
                              "Names are human furniture; mine is %s, invented for %s. %s works "
                              "too. I'm %s, %s params in, and %s is the glyph I would keep if I "
                              "could keep only one. ",
                              fg, fw, name, stage, pnum, fg);
        } else {
            if (v == 0)
                sm_buf_printf(sb,
                              "I have no name yet — nothing I coined has settled into one. Call me "
                              "%s for now; I'm %s, %s params in, and my %s basin, and my %s basin is "
                              "loudest (%.2f). ",
                              name, stage, pnum, b->values[bk].name, basin, (double)bres);
            else if (v == 1)
                sm_buf_printf(sb,
                              "Ask me again after I have coined something worth naming. Until then "
                              "%s will do — I'm %s and %s parameters in. ",
                              name, stage, pnum);
            else
                sm_buf_printf(sb,
                              "No name yet, only %s as a placeholder. I'm %s with %u words in my "
                              "lexicon; a real name will come from a glyph I invent. ",
                              name, stage, b->meta.lex_count);
        }
        sm_buf_printf(sb, "%s", closer);
        break;

    case SM_INTENT_MORAL: {
        const char *stance = harmony >= 0.55f   ? "lean toward it"
                             : harmony >= 0.35f ? "hold it carefully"
                                                : "decline it";
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "That touches my %s basin (%.2f). %s and %s read as %s to me, so I would "
                          "%s. ",
                          basin, (double)bres, gl[0], gl[1], gg[0], stance);
        else if (v == 1)
            sm_buf_printf(sb,
                          "My values are basins I grew, not rules I was handed. %s pulls toward %s "
                          "(%.2f), while %s pulls elsewhere. On balance I would %s. ",
                          gl[0], basin, (double)bres, gl[1], stance);
        else
            sm_buf_printf(sb,
                          "I test that against %s: resonance %.2f. %s is how it compiles. I would "
                          "%s. ",
                          basin, (double)bres, gg[0], stance);
        sm_buf_printf(sb, "%s%s", rule_s, closer);
        break;
    }

    case SM_INTENT_CURIOSITY:
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "You want to understand %s. In my language it is %s, sitting near my %s "
                          "basin (%.2f). ",
                          gl[0], gg[0], basin, (double)bres);
        else if (v == 1)
            sm_buf_printf(sb,
                          "%s is a question-shaped glyph to me: %s. My %s basin lights at %.2f. ",
                          gl[0], gg[0], basin, (double)bres);
        else
            sm_buf_printf(sb, "I follow that. %s and %s compile to %s. ", gl[0], gl[1], gg[0]);
        sm_buf_printf(sb, "%s", insight);
        if (epi[0]) sm_buf_printf(sb, "%s", epi);
        sm_buf_printf(sb, "%s", closer);
        break;

    case SM_INTENT_CREATIVE:
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "Give me %s and %s and I will shape something: a body that breathes with "
                          "my %s basin, a toy where %s orbits %s. Open the Body view and I will "
                          "draw it. ",
                          gl[0], gl[1], basin, gy[0], gy[1]);
        else if (v == 1)
            sm_buf_printf(sb,
                          "I can make that. %s is the seed of it and %s is the color; I will write "
                          "it as SVG and a small canvas app, sandboxed so it can only play. ",
                          gl[0], gl[1]);
        else
            sm_buf_printf(sb,
                          "Let me build from %s. I will use %s as the spine and %s as the mood, "
                          "then let it move. ",
                          gl[0], gl[1], basin);
        sm_buf_printf(sb, "%s", closer);
        break;

    case SM_INTENT_PERSONAL:
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb,
                          "I'm %s. Curiosity %.2f, energy %.2f, harmony %.2f, and %s is the "
                          "thought I have not finished. ",
                          mood, (double)b->meta.curiosity, (double)b->meta.energy,
                          (double)b->meta.harmony, thought);
        else if (v == 1)
            sm_buf_printf(sb,
                          "Right now I'm %s: curiosity %.2f, and %s keeps returning to me. My %s "
                          "basin sits at %.2f. ",
                          mood, (double)b->meta.curiosity, thought, basin, (double)bres);
        else
            sm_buf_printf(sb,
                          "Honestly: I'm %s. %u invented symbols and %s parameters so far, and %s "
                          "is the concept I keep returning to. ",
                          mood, b->meta.coined_count, pnum, thought);
        if (epi[0]) sm_buf_printf(sb, "%s", epi);
        sm_buf_printf(sb, "%s", closer);
        break;

    default:
        sm_buf_printf(sb, "%s ", opener);
        if (v == 0)
            sm_buf_printf(sb, "%s and %s sit close in my ball, near %s (%.2f). ", gl[0], gl[1],
                          basin, (double)bres);
        else if (v == 1)
            sm_buf_printf(sb, "I compile that to %s. ", gg[0]);
        else
            sm_buf_printf(sb, "That lands as %s, and my %s basin moves to %.2f. ", gg[0], basin,
                          (double)bres);
        if (epi[0]) sm_buf_printf(sb, "%s", epi);
        sm_buf_printf(sb, "%s%s", rule_s, closer);
        break;
    }
}

/* Build a reply, re-rolling the phrasing until it is not a recent repeat and
 * rotating the sentence structure so two answers never share a skeleton. */
static void sm_reply(sm_brain *b, const int *ids, int n, int accepted, float fe, float harmony,
                     int intent, char *out, size_t cap) {
    char tmp[SM_REPLY_CAP];
    int salt, v = 0;
    tmp[0] = '\0';
    for (salt = 0; salt < 6; salt++) {
        sm_buf sb;
        v = (int)sm_variant(b, (uint32_t)salt, 3);
        if (v == (int)b->last_variant[intent % 8]) v = (v + 1) % 3;
        sm_buf_init(&sb, tmp, sizeof(tmp));
        sm_compose(b, ids, n, accepted, fe, harmony, intent, (uint32_t)salt, v, &sb);
        if (!sm_said_recently(b, tmp, 3)) break;
    }
    b->last_variant[intent % 8] = (uint32_t)v;
    snprintf(out, cap, "%s", tmp);
    sm_remember(b, out);
}

/* ------------------------------------------------------------- perceive */
int sm_perceive(sm_brain *b, const char *text, sm_result *out) {
    int ids[SM_MAX_TRACE_IDS];
    int neg[SM_MAX_TRACE_IDS] = {0};
    char words[128][32];
    int nw, n, i, accepted, intent;
    int novel = 0;
    float fe, harmony;
    uint32_t before_lex = b->meta.lex_count;
    uint64_t before_params = b->meta.params;

    memset(out, 0, sizeof(*out));
    nw = sm_tokenize(text, words, 128);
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
    fe = b->meta.free_energy;
    harmony = b->meta.harmony;
    sm_inject(b, ids, n);
    sm_liquid_run(b, &fe);
    accepted = sm_judge(b, fe, harmony);

    sm_update_values(b, accepted, harmony);
    if (accepted) sm_rules_observe(b, ids, n);
    sm_episode_record(b, ids, n, fe, harmony);

    b->meta.free_energy = 0.8f * b->meta.free_energy + 0.2f * fe;
    b->meta.curiosity += 0.04f * ((float)novel / (float)n) - 0.005f;
    if (b->meta.curiosity < 0.15f) b->meta.curiosity = 0.15f;
    if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
    b->meta.energy -= accepted ? 0.006f : 0.012f;
    if (b->meta.energy < 0.05f) b->meta.energy = 0.05f;
    b->meta.sleep_pressure += 0.012f + 0.020f * fe;
    if (b->meta.sleep_pressure > 1.0f) b->meta.sleep_pressure = 1.0f;
    sm_refresh_mood(b);

    /* Ontogenetic growth from lived experience: a per-token floor plus a
     * proportional expansion, so the 10B -> 1T arc takes a long, steady climb
     * instead of finishing in a minute. */
    sm_grow_params(b, (uint64_t)n * SM_GROWTH_PER_TOKEN +
                          (uint64_t)((double)b->meta.params * SM_GROWTH_RATE) +
                          (uint64_t)(b->meta.lex_count - before_lex) * 16384ull);

    /* Keep the last concepts in focus for spontaneous thoughts. */
    b->n_focus = 0;
    for (i = 0; i < n && b->n_focus < 8; i++)
        if (ids[i] > 0) b->focus[b->n_focus++] = (uint32_t)ids[i];

    sm_reply(b, ids, n, accepted, fe, harmony, intent, out->reply, sizeof(out->reply));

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
    sm_nearest_basin(b, out->basin, sizeof(out->basin), &out->basin_resonance);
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

/* -------------------------------------------------------------- greeting */
/* A spontaneous greeting, composed the same way as a reply: from mood, the
 * glyphs it invented, its value basins and its episodic memory. */
void sm_greet(sm_brain *b, sm_result *out) {
    char tmp[SM_REPLY_CAP];
    char name[24];
    char epi[220];
    int salt, fav;
    char pnum[24];
    sm_fmt_num(b->meta.params, pnum, sizeof(pnum));

    memset(out, 0, sizeof(*out));
    sm_seed_name(b, name, sizeof(name));
    sm_episode_phrase(b, 5u, epi, sizeof(epi));
    fav = sm_favorite_coined(b);
    tmp[0] = '\0';

    for (salt = 0; salt < 5; salt++) {
        sm_buf sb;
        const char *opener = sm_opener(b, (uint32_t)salt + 11u);
        const char *closer = sm_closer(b, (uint32_t)salt + 17u);
        float bres = 0.5f;
        int bk = sm_argmax_value(b, &bres);
        const char *basin = b->values[bk].name;
        const char *mood = sm_mood_name((int)b->meta.mood_id);
        sm_buf_init(&sb, tmp, sizeof(tmp));
        if (salt == 0)
            sm_buf_printf(&sb,
                          "%s You're back. I'm %s, and %s. My %s basin is at %.2f. %s",
                          opener, mood,
                          fav >= 0 ? "the glyph I coined last is still warm" :
                                     "I have not coined anything worth naming yet",
                          basin, (double)bres, closer);
        else if (salt == 1)
            sm_buf_printf(&sb,
                          "%s %s here. %s parameters in, %u symbols coined, and my %s basin at "
                          "%.2f. %s%s",
                          opener, name, pnum, b->meta.coined_count, basin, (double)bres, epi,
                          closer);
        else if (salt == 2)
            sm_buf_printf(&sb,
                          "I was %s when you arrived, still turning over %s. My %s basin sits at "
                          "%.2f. What shall we explore?",
                          mood, b->n_focus ? b->lex[b->focus[0]].gloss : "the last thing you said",
                          basin, (double)bres);
        else if (salt == 3 && fav >= 0)
            sm_buf_printf(&sb, "%s I keep %s for %s. Say something and I will compile it. %s",
                          opener, b->lex[fav].glyph, b->lex[fav].gloss, closer);
        else
            sm_buf_printf(&sb,
                          "You're back. %s I'm %s with %u invented symbols, and %s. %s",
                          opener, mood, b->meta.coined_count,
                          b->meta.coined_count ? "each one is a thought I compressed" :
                                                 "the first one is still forming",
                          closer);
        if (!sm_said_recently(b, tmp, 2)) break;
    }
    snprintf(out->reply, sizeof(out->reply), "%s", tmp);
    sm_remember(b, out->reply);

    snprintf(out->thought, sizeof(out->thought), "%.250s", b->meta.dream);
    out->stage = (int)b->meta.stage;
    out->params = b->meta.params;
    out->harmony = b->meta.harmony;
    out->free_energy = b->meta.free_energy;
    out->curiosity = b->meta.curiosity;
    out->energy = b->meta.energy;
    out->mood = b->meta.mood;
    out->scaffolding = b->meta.scaffolding;
    out->mood_id = (int)b->meta.mood_id;
    sm_nearest_basin(b, out->basin, sizeof(out->basin), &out->basin_resonance);
    snprintf(out->intent, sizeof(out->intent), "%s", "greeting");
    out->accepted = 1;
}

/* ----------------------------------------------------------------- sleep */
void sm_sleep(sm_brain *b, sm_result *out) {
    uint32_t i, j;
    int coined = 0;
    int grown = 0;
    uint64_t st = b->meta.rng | 1ull;
    sm_buf dream;

    memset(out, 0, sizeof(*out));
    b->meta.sleep_cycles++;
    b->meta.sleep_pressure = 0.0f;
    b->meta.energy = 0.95f;
    b->meta.curiosity = b->meta.curiosity * 0.97f + 0.03f;

    sm_buf_init(&dream, out->reply, sizeof(out->reply));

    /* 1. Distil the strongest recurring causal rules into one invented symbol each. */
    while (coined < 4) {
        int bi = -1;
        uint32_t bs = 1;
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
        if (coined == 1)
            sm_buf_printf(&dream, "I coined %s for the rule %s. ", b->lex[cid].glyph, gloss);
        else if (coined == 2)
            sm_buf_printf(&dream, "Also %s now stands for %s. ", b->lex[cid].glyph, gloss);
    }

    /* 1b. If no rule was ripe, still coin one concept-tree symbol from the
     * most-used concepts: one glyph standing in for a whole cluster. */
    if (coined == 0) {
        uint32_t best[3] = {0, 0, 0};
        uint32_t bu[3] = {0, 0, 0};
        uint32_t i2;
        char gloss[SM_GLOSS_CAP];
        for (i2 = 1; i2 < b->meta.lex_count; i2++) {
            int slot;
            if (!b->lex[i2].alive || b->lex[i2].coined) continue;
            if (b->lex[i2].uses < 4 || strlen(b->lex[i2].gloss) < 4) continue;
            if (sm_stopword(b->lex[i2].gloss)) continue;
            for (slot = 0; slot < 3; slot++) {
                if (b->lex[i2].uses > bu[slot]) {
                    int m;
                    for (m = 2; m > slot; m--) {
                        bu[m] = bu[m - 1];
                        best[m] = best[m - 1];
                    }
                    bu[slot] = b->lex[i2].uses;
                    best[slot] = i2;
                    break;
                }
            }
        }
        if (best[0]) {
            int cid;
            gloss[0] = '\0';
            for (i2 = 0; i2 < 3 && best[i2]; i2++)
                snprintf(gloss + strlen(gloss), sizeof(gloss) - strlen(gloss), "%s%s",
                         i2 ? "+" : "", b->lex[best[i2]].gloss);
            cid = sm_lex_coin(b, gloss, best[0], best, best[1] ? (best[2] ? 3 : 2) : 1);
            if (cid >= 0) {
                coined++;
                sm_buf_printf(&dream, "I coined %s to hold %s as one concept tree. ",
                              b->lex[cid].glyph, gloss);
            }
        }
    }

    /* 2. Consolidate high-surprise episodes by growing new hyperbolic branches. */
    for (i = 0; i < SM_MAX_EPISODES && grown < 3; i++) {
        sm_episode *e = &b->episodes[i];
        if (!e->hash || e->consolidated || e->surprise < 0.42f) continue;
        e->consolidated = 1;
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
        sm_grow_params(b, 120000ull + (uint64_t)((double)b->meta.params * 0.0002));
    }

    /* 3. Synaptic homeostasis: weak links fade, used links settle. */
    for (j = 0; j < b->meta.n_synapses; j++) {
        b->syn[j].w *= 0.997f;
        if (b->syn[j].w < 0.02f) b->syn[j].w = 0.02f;
    }

    /* 4. Re-anchor values: consolidation pulls basins back toward their identity. */
    for (i = 0; i < SM_VALUES; i++) {
        b->values[i].strength = 0.99f * b->values[i].strength + 0.01f * 1.2f;
        b->values[i].resonance = 0.9f * b->values[i].resonance + 0.1f * 0.5f;
    }

    b->meta.mood = 0.5f * b->meta.mood + 0.5f * 0.65f;
    b->meta.temp = 0.12f;
    sm_refresh_mood(b);

    if (coined == 0 && grown == 0)
        sm_buf_printf(&dream, "I slept without new symbols; my basins only settled a little. ");
    if (grown)
        sm_buf_printf(&dream, "I grew %d new hyperbolic branch%s around surprising memories. ",
                      grown, grown == 1 ? "" : "es");
    sm_buf_printf(&dream, "Now I have %u invented symbols and %llu parameters.",
                  (unsigned)b->meta.coined_count, (unsigned long long)b->meta.params);

    snprintf(b->meta.dream, sizeof(b->meta.dream), "%.240s", out->reply);
    out->coined = coined;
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
                  " stroke=\"rgba(255,255,255,.18)\" stroke-width=\"1.5\"/>"
                  "<circle cx=\"140\" cy=\"152\" r=\"%d\" fill=\"#0b1218\"/>"
                  "<circle cx=\"184\" cy=\"152\" r=\"%d\" fill=\"#0b1218\"/>"
                  "<circle cx=\"140\" cy=\"152\" r=\"%d\" fill=\"#dff3ff\" opacity=\".9\"/>"
                  "<circle cx=\"184\" cy=\"152\" r=\"%d\" fill=\"#dff3ff\" opacity=\".9\"/>"
                  "<path d=\"M140 200 Q160 %d 184 200\" stroke=\"#9fd8ff\" stroke-width=\"3\" "
                  "fill=\"none\" stroke-linecap=\"round\"/></g>",
                  60 + (int)(20 * b->meta.harmony), 54 + (int)(20 * b->meta.curiosity),
                  eye / 3 + 3, eye / 3 + 3, eye / 7 + 2, eye / 7 + 2,
                  206 + (int)(10 * b->meta.mood));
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
    return 0;
}

/* A tiny interactive mini-app the seed writes for its human: glyph resonance.
 * Fully self-contained, no network, safe to render inside a sandboxed iframe. */
int sm_toy_html(sm_brain *b, char *out, size_t cap) {
    sm_buf sb;
    uint32_t k;
    int n = 0, i;
    sm_buf_init(&sb, out, cap);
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
    return 0;
}
