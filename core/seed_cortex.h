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

#define SM_CX_CLUSTERS 8192
#define SM_CX_MIN_BYTES (10u * 1024u * 1024u)
#define SM_CX_MIN_BUDGET (256ull * 1024ull * 1024ull)

/* Advise the kernel that the mapped clusters are about to be read: the pages
 * become resident now instead of faulting in one at a time during a lookup. */
uint64_t sm_cortex_pin(sm_cortex *cx, uint64_t bytes);

#endif /* SEED_CORTEX_H */
