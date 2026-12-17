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

/* Advise the kernel that the mapped clusters are about to be read: the pages
 * become resident now instead of faulting in one at a time during a lookup. */
/* Record how a dormant memory felt when it last surfaced, and that it did. */
int sm_cortex_dormant_touch(sm_cortex *cx, int slot, float valence);
/* Distance from a point to the nearest dormant memory, -1 when there is none. */
float sm_cortex_dormant_distance(const sm_cortex *cx, const sm_point *p);

uint64_t sm_cortex_pin(sm_cortex *cx, uint64_t bytes);

#endif /* SEED_CORTEX_H */
