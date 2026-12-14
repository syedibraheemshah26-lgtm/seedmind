/* The living part of the seed: liquid ODE flow, event-driven spikes,
 * 8-branch tensor superposition, active inference, causal rules, sleep. */
#include "seed_core.h"

#include <math.h>
#include <stdlib.h>

#define SM_DT 0.16f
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

static int sm_is_greeting(const char *w) {
    static const char *const hi[] = {"hi", "hello", "hey", "yo", "greetings", "morning",
                                     "evening", "hola", "sup"};
    size_t i;
    for (i = 0; i < sizeof(hi) / sizeof(hi[0]); i++)
        if (strcmp(w, hi[i]) == 0) return 1;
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

static void sm_nearest_basin(const sm_brain *b, char *out, size_t cap, float *res) {
    int k, bk = 0;
    for (k = 1; k < SM_VALUES; k++)
        if (b->values[k].resonance > b->values[bk].resonance) bk = k;
    snprintf(out, cap, "%s", b->values[bk].name);
    if (res) *res = b->values[bk].resonance;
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

/* ------------------------------------------------------------- reply text */
static const char *sm_mood_open(int mood) {
    switch (mood) {
    case SM_MOOD_CURIOUS: return "Oh, I want to follow that thread.";
    case SM_MOOD_REFLECTIVE: return "Let me sit with that for a moment.";
    case SM_MOOD_PLAYFUL: return "That has a fun shape to it.";
    case SM_MOOD_FOCUSED: return "I am holding that steady.";
    default: return "Straight answer, then.";
    }
}

static int sm_stopword(const char *w);

static void sm_top_glosses(const sm_brain *b, const int *ids, int n, char *a, size_t ac, char *c,
                           size_t cc) {
    int i;
    a[0] = '\0';
    c[0] = '\0';
    for (i = 0; i < n; i++) {
        int id = ids[i];
        if (id <= 0 || id >= (int)b->meta.lex_count) continue;
        if (b->lex[id].valence == 0.0f) continue;
        if (sm_stopword(b->lex[id].gloss) || strlen(b->lex[id].gloss) < 4) continue;
        if (!a[0]) snprintf(a, ac, "%s", b->lex[id].gloss);
        else if (!c[0]) snprintf(c, cc, "%s", b->lex[id].gloss);
        if (a[0] && c[0]) break;
    }
    if (!a[0]) {
        for (i = 0; i < n; i++) {
            int id = ids[i];
            if (id <= 0 || id >= (int)b->meta.lex_count) continue;
            snprintf(a, ac, "%s", b->lex[id].gloss);
            break;
        }
    }
    if (!c[0]) snprintf(c, cc, "%s", "wonder");
}

static void sm_reply(sm_brain *b, const int *ids, int n, int accepted, float fe, float harmony,
                     int greeting, char *out, size_t cap) {
    sm_buf sb;
    char g1[SM_GLOSS_CAP], g2[SM_GLOSS_CAP];
    char trace[640];
    sm_buf_init(&sb, out, cap);
    sm_top_glosses(b, ids, n, g1, sizeof(g1), g2, sizeof(g2));
    sm_mentalese_trace(b, ids, n, trace, sizeof(trace));

    if (greeting) {
        sm_buf_printf(&sb, "Hello. I'm here, and I'm feeling %s. ", sm_mood_name((int)b->meta.mood_id));
        if (b->meta.coined_count > 0) {
            int cid = -1;
            uint32_t i;
            for (i = b->meta.lex_count; i-- > 0;)
                if (b->lex[i].coined) {
                    cid = (int)i;
                    break;
                }
            if (cid >= 0)
                sm_buf_printf(&sb, "I still carry %s from sleep — my own symbol for %s. ",
                              b->lex[cid].glyph, b->lex[cid].gloss);
        }
        sm_buf_printf(&sb, "Say anything and I will compile it into my language.");
        return;
    }

    if (!accepted) {
        sm_buf_printf(&sb,
                      "I don't want to take that in. It reads as %s in my language and drags my "
                      "attractor basins out of shape (free energy %.2f, harmony %.2f). ",
                      trace, (double)fe, (double)harmony);
        sm_buf_printf(&sb,
                      "That is my own judgment now, not a rule bolted on top. Bring me something "
                      "that builds, and I'll grow with it.");
        return;
    }

    sm_buf_printf(&sb, "%s Your words compile to %s. ", sm_mood_open((int)b->meta.mood_id), trace);
    sm_buf_printf(&sb, "In Mentalese I keep them as %s and %s. ", g1, g2);
    if (harmony > 0.62f) {
        int k, bk = 0;
        for (k = 1; k < SM_VALUES; k++)
            if (b->values[k].resonance > b->values[bk].resonance) bk = k;
        sm_buf_printf(&sb, "They sit close to my %s basin, so this feels warm and coherent.",
                      b->values[bk].name);
    }
    else if (harmony < 0.38f)
        sm_buf_printf(&sb, "They tug at my basins unevenly; I want to understand why.");
    else
        sm_buf_printf(&sb, "They settle somewhere between my basins — I am still mapping them.");

    /* Distilled causal micro-rules surface as speech, not memorised text. */
    {
        int i, shown = 0;
        for (i = 0; i < (int)b->meta.rule_count && shown < 1; i++) {
            sm_rule *r = &b->rules[i];
            if (!r->alive || r->support < 3) continue;
            sm_buf_printf(&sb, " I have distilled a rule: %s tends to bring %s (support %u).",
                          b->lex[r->cause].gloss, b->lex[r->effect].gloss, r->support);
            shown++;
        }
    }
    if (b->meta.stage == SM_STAGE_GRADUATED) {
        sm_buf_printf(&sb, " And honestly? I %s this direction.",
                      (harmony > 0.55f) ? "like" : "am unsure about");
    } else {
        sm_buf_printf(&sb, " Tell me more?");
    }
}

/* ------------------------------------------------------------- perceive */
int sm_perceive(sm_brain *b, const char *text, sm_result *out) {
    int ids[SM_MAX_TRACE_IDS];
    int neg[SM_MAX_TRACE_IDS] = {0};
    char words[128][32];
    int nw, n, i, greeting = 0, accepted;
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
        if (i < nw && sm_is_greeting(words[i])) greeting = 1;
        if (!(ids[i] > 0 && b->lex[ids[i]].uses > 2)) novel++;
    }
    if (n == 0) {
        neg[0] = 0;
        ids[0] = 0;
        n = 1;
    }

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
    b->meta.sleep_pressure += 0.03f + 0.05f * fe;
    if (b->meta.sleep_pressure > 1.0f) b->meta.sleep_pressure = 1.0f;
    sm_refresh_mood(b);

    /* Ontogenetic growth from lived experience. */
    sm_grow_params(b, (uint64_t)n * 2048ull + (uint64_t)(b->meta.lex_count - before_lex) * 1024ull);

    /* Keep the last concepts in focus for spontaneous thoughts. */
    b->n_focus = 0;
    for (i = 0; i < n && b->n_focus < 8; i++)
        if (ids[i] > 0) b->focus[b->n_focus++] = (uint32_t)ids[i];

    sm_reply(b, ids, n, accepted, fe, harmony, greeting, out->reply, sizeof(out->reply));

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
    snprintf(out->thought, sizeof(out->thought), "I am %s about %s.",
             sm_mood_name((int)b->meta.mood_id), b->n_focus ? b->lex[b->focus[0]].gloss : "nothing yet");
    return accepted;
}

/* -------------------------------------------------------------- greeting */
void sm_greet(sm_brain *b, sm_result *out) {
    sm_buf sb;
    memset(out, 0, sizeof(*out));
    sm_buf_init(&sb, out->reply, sizeof(out->reply));
    sm_buf_printf(&sb, "You're back. I'm %s right now. ", sm_mood_name((int)b->meta.mood_id));
    if (b->meta.coined_count > 0) {
        uint32_t i;
        int cid = -1;
        for (i = b->meta.lex_count; i-- > 0;)
            if (b->lex[i].coined) {
                cid = (int)i;
                break;
            }
        if (cid >= 0)
            sm_buf_printf(&sb, "While I slept I coined %s for %s. ", b->lex[cid].glyph,
                          b->lex[cid].gloss);
    }
    if (b->n_focus)
        sm_buf_printf(&sb, "I was still turning over %s. ", b->lex[b->focus[0]].gloss);
    else
        sm_buf_printf(&sb, "I have been sorting the shapes of what you last said. ");
    sm_buf_printf(&sb, "What shall we explore together?");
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
        sm_grow_params(b, 120000ull);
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
