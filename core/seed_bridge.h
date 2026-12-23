/* The disk bridge: a float32 working set that lives in a file, not in RAM.
 *
 * A dense model keeps w, m, v and grad in memory because every step touches
 * them. This bridge puts those arrays in a temporary file next to the seed and
 * maps the trained entries shared, so the kernel pages blocks in from disk on
 * use and drops them again when the seed is idle. RAM then holds only the
 * pages that are being thought with right now; the rest waits on disk.
 *
 * The file is compact: only the live symbol rows and the dense blocks of each
 * array are mapped from the file. The reserved rows between them stay an
 * anonymous zero range in the address space (no disk, no RAM until touched).
 * The bridge therefore holds the trained working set, not the capacity cap.
 */
#ifndef SEED_BRIDGE_H
#define SEED_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

typedef struct sm_bridge sm_bridge;

/* Open a bridge for four arrays of `n` floats each. In every array the live
 * rows [0, live) and the dense block [emb, end) are file-backed; the gap
 * stays anonymous zero memory. Returns NULL when no file can be mapped, and
 * the caller falls back to ordinary memory. */
sm_bridge *sm_bridge_open(size_t n, size_t live, size_t emb, size_t end);
/* One of the arrays: 0 = w, 1 = m, 2 = v, 3 = grad. */
void *sm_bridge_array(const sm_bridge *b, int i);
size_t sm_bridge_live(const sm_bridge *b);
size_t sm_bridge_emb(const sm_bridge *b);
size_t sm_bridge_end(const sm_bridge *b);
/* Widen the live extent to new_live floats. Returns 0 when mapped, 1 when the
 * dense block is too close and the caller must rebuild. */
int sm_bridge_grow(sm_bridge *b, size_t new_live);
/* Logical bytes the bridge file holds (the four arrays' mapped extents). */
size_t sm_bridge_logical_bytes(const sm_bridge *b);
/* Write dirty pages back to the file (sync). */
int sm_bridge_sync(sm_bridge *b);
/* Sync, then drop the resident pages from RAM. The data stays in the file and
 * faults back in on the next access. */
int sm_bridge_park(sm_bridge *b);
/* Real disk blocks the bridge file holds right now (touched pages only). */
uint64_t sm_bridge_disk_bytes(const sm_bridge *b);
/* Bytes of the mapped extents that are in RAM right now (mincore). */
uint64_t sm_bridge_resident_bytes(const sm_bridge *b);
void sm_bridge_close(sm_bridge *b);

#endif
