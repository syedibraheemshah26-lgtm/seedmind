/* The Cortex: an expandable memory organ that stays dormant until womb exit.
 *
 * The Heart (brain.mmap) is always resident and small. The Cortex is a second
 * sparse memory map that holds specialised neuron clusters - code patterns,
 * logic templates, verified facts - indexed with O(1) hyperbolic hashing.
 * Only the pages actually touched stay resident, so a multi-GB cortex can be
 * streamed under a tiny RAM ceiling.
 */
#ifndef SEED_CORTEX_H
#define SEED_CORTEX_H

#include "seed_core.h"
#include "seed_fold.h"

/* Cluster capacity is sized at open from the granted budget (8192..65536);
 * this is only the floor a phone-sized cortex starts with. */
#define SM_CX_CLUSTERS 8192
/* The deep stratum. Superseded beliefs are set down here, not deleted: they
 * keep their coordinates, their stage, and what they cost, and any of them can
 * come back up when a later thought lands near it or a deep dig finds it. */
#define SM_CX_DORMANT 2048
#define SM_CX_MIN_BYTES (10u * 1024u * 1024u)
#define SM_CX_MIN_BUDGET (256ull * 1024ull * 1024ull)

/* ---- basal ganglia: procedural sequences --------------------------------
 * A skill is a short chain of Mentalese glyphs that consistently lowered free
 * energy when the seed walked it. Declarative nodes hold facts and causal
 * rules hold pairs; this holds the order, which is what a habit is. It lives
 * in the cortex map, so it grows with the organ and streams with it. */
#define SM_SKILL_SLOTS 64
#define SM_SKILL_STEPS 4

typedef struct {
    uint32_t step[SM_SKILL_STEPS];
    uint8_t n;      /* steps used */
    uint8_t alive;
    uint16_t uses;
    float reinf;    /* accumulated free-energy reduction */
    float best;     /* the strongest single reduction seen */
    uint64_t hash;  /* of the first two steps: the lookup key */
} sm_skill_seq;

/* Record a chain. Only chains that lowered free energy are stored; a chain
 * seen again is reinforced rather than duplicated. Returns 1 when stored or
 * reinforced, 0 when the chain taught nothing. */
int sm_cortex_skill_observe(sm_cortex *cx, const uint32_t *steps, int n, float delta_fe);
/* The strongest stored skill that begins with `seed` (or contains it). */
int sm_cortex_skill_best(sm_cortex *cx, uint32_t seed, uint32_t *out, int max);
int sm_cortex_skill_count(const sm_cortex *cx);
void sm_cortex_skill_stats(const sm_cortex *cx, char *out, size_t cap);

/* ---- trunk anchors: the organ's own top-level topology -------------------
 * The seed is born with seven anchors and grows or drops the rest itself, so
 * this is a read-out of live structure, never a fixed roster. */
#define SM_CX_MAX_TRUNKS 256

typedef struct {
    char label[24];   /* the anchor's name: innate, or coined from its own words */
    uint32_t slot;    /* cluster slot it lives in */
    uint32_t nodes;   /* words filed directly in it */
    uint32_t branches;/* direct sub-clusters */
    uint32_t subtree; /* every sub-cluster beneath it */
    uint32_t words;   /* words filed anywhere in the subtree */
    float strength;
    uint8_t alive;
    uint8_t pad[3];
} sm_cx_trunk;

/* What one night's reshaping did. */
typedef struct {
    int spawned;   /* wedges promoted into new anchors */
    int merged;    /* stagnant anchors folded into a neighbour */
    int pruned;    /* empty anchors released */
    int split_at;  /* the adaptive split threshold after the night */
} sm_cx_evolve;

/* ---- the folded weights -------------------------------------------------
 * Every weight in the organ that stands for a concept is a self-describing
 * unit: role, relation, circuit, evidence and stiffness travel with it. */
sm_fold *sm_cortex_fold(sm_cortex *cx);
/* The two anchors a point lands nearest, in the order they were ranked. */
int sm_cortex_route_top2(const sm_cortex *cx, const sm_point *p, char labels[2][24],
                         uint32_t *slots);

/* ---- the predictive core ------------------------------------------------
 * Embeddings and a context network live in their own region of the cortex
 * map, trained on every passage the organ files. A seed speaks through it
 * once it has read enough to be worth listening to. */
int sm_cortex_predict_ready(const sm_cortex *cx);
double sm_cortex_predict_loss(const sm_cortex *cx);
/* The model's own error on a sentence it just wrote: a decode it does not
 * believe is not spoken, however low the running mean happens to be. */
double sm_cortex_predict_eval(sm_cortex *cx, const char *text);
/* The same measurement, with an explicit ok flag: no predictor or no scored
 * tokens returns 0, never a fake 0.0 loss. */
int sm_cortex_predict_eval_ex(sm_cortex *cx, const char *text, double *loss);
/* Mean and worst single-token loss on a text; 0 on failure. */
int sm_cortex_predict_eval_full(sm_cortex *cx, const char *text, double *loss, double *worst);
int sm_cortex_predict_eval_start(sm_cortex *cx, const char *text, double *loss, double *worst);
int sm_cortex_predict_eval_stats(sm_cortex *cx, const char *text, double *loss,
                                 double *worst, double *bpc);
int sm_cortex_predict_eval_report(sm_cortex *cx, const char *text, double *loss,
                                  double *worst, double *bpc, double *acc);
int sm_cortex_predict_support(sm_cortex *cx, const char *text, double *known, double *pairs);
int sm_cortex_predict_grounding(sm_cortex *cx, const char *text, double *known,
                                double *pairs, double *phrases);
/* The recent training loss of the current shape (0 before training). */
double sm_cortex_predict_recent_loss(const sm_cortex *cx);
/* Top-1 token accuracy on a text, read-only (no learning). */
double sm_cortex_predict_eval_acc(sm_cortex *cx, const char *text);
void sm_cortex_predict_prior(sm_cortex *cx, int reps);
int sm_cortex_predict_grow_next(sm_cortex *cx);
/* Learn word-piece merges directly from a corpus the caller supplies. */
int sm_cortex_predict_codec_learn(sm_cortex *cx, const char *text, int want);
/* Hold the tokenizer still so every later loss uses the same alphabet. */
void sm_cortex_predict_freeze_lexicon(sm_cortex *cx);
int sm_cortex_predict_checkpoint_save(sm_cortex *cx, const char *path);
int sm_cortex_predict_checkpoint_load(sm_cortex *cx, const char *path);
size_t sm_cortex_predict_code(sm_cortex *cx, const char *prefix, char *out, size_t cap);
size_t sm_cortex_predict_say(sm_cortex *cx, const char *prompt, const char *bias, char *out,
                             size_t cap, int sentences, float temperature);
size_t sm_cortex_predict_start(sm_cortex *cx, char *out, size_t cap, float temperature);
size_t sm_cortex_predict_raw(sm_cortex *cx, const char *prompt, char *out, size_t cap,
                             int max_tokens, float temperature);
size_t sm_cortex_predict_answer(sm_cortex *cx, const char *question, const char *facts,
                                char *out, size_t cap, int sentences, float temperature);
float sm_cortex_predict_confidence(sm_cortex *cx, const char *prompt);
/* The folded weights speak when they hold a learned relation about the
 * question; 0 when they hold none and the speaking core must answer. */
size_t sm_cortex_fold_answer(const sm_cortex *cx, const char *said, char *out, size_t cap);
/* Give the memory store's pages back to disk; the fold core stays in RAM. */
void sm_cortex_park(sm_cortex *cx);
size_t sm_cortex_predict_recall(sm_cortex *cx, const char *query, char *out, size_t cap);
void sm_cortex_predict_stats(const sm_cortex *cx, char *out, size_t cap);
int sm_cortex_predict_sleep(sm_cortex *cx, int steps);
uint64_t sm_cortex_predict_params(const sm_cortex *cx);
uint64_t sm_cortex_params(const sm_cortex *cx);
/* The study region: a second SeedNet that reads everything that is not
 * dialogue. It has stats, sleep and a readiness probe only; there is no
 * say/eval/recall entry point, so chat cannot reach its weights. */
int sm_cortex_study_ready(const sm_cortex *cx);
double sm_cortex_study_loss(const sm_cortex *cx);
void sm_cortex_study_stats(const sm_cortex *cx, char *out, size_t cap);
int sm_cortex_study_sleep(sm_cortex *cx, int steps);
uint64_t sm_cortex_study_params(const sm_cortex *cx);

/* The anchors the seed currently holds, in index order. Returns how many were
 * written (at most `max`). */
int sm_cortex_trunks(const sm_cortex *cx, sm_cx_trunk *out, int max);
/* Reshape the topology: promote dense wedges, merge and prune stagnant
 * anchors. Called from every sleep; safe to call directly. */
int sm_cortex_evolve(sm_cortex *cx, sm_cx_evolve *out);

/* Advise the kernel that the mapped clusters are about to be read: the pages
 * become resident now instead of faulting in one at a time during a lookup. */
uint64_t sm_cortex_pin(sm_cortex *cx, uint64_t bytes);

/* Record how a dormant memory felt when it last surfaced, and that it did. */
int sm_cortex_dormant_touch(sm_cortex *cx, int slot, float valence);
/* Distance from a point to the nearest dormant memory, -1 when there is none. */
float sm_cortex_dormant_distance(const sm_cortex *cx, const sm_point *p);

#endif /* SEED_CORTEX_H */
