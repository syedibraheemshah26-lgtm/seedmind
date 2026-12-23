/* The disk bridge: a float32 working set that lives in a file, not in RAM.
 *
 * A dense model keeps w, m, v and grad in memory because every step touches
 * them. This bridge puts those arrays in an unlinked file next to the seed
 * and maps it shared, so the kernel pages blocks in from disk on use and can
 * drop them again when the seed is idle. RAM then holds only the pages that
 * are being thought with right now; the rest waits on disk. `park` asks the
 * kernel to give the pages back at once (after a sync), so an idle seed costs
 * its core, not its whole working set. No data is lost: the file keeps it.
 */
#ifndef SEED_BRIDGE_H
#define SEED_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

typedef struct sm_bridge sm_bridge;

/* Open a zero-filled disk-backed region of `bytes`. Uses SEEDMIND_BRIDGE_DIR,
 * then TMPDIR, then /tmp; returns NULL when no file can be mapped, and the
 * caller falls back to ordinary memory. */
sm_bridge *sm_bridge_open(size_t bytes);
void *sm_bridge_base(const sm_bridge *b);
size_t sm_bridge_bytes(const sm_bridge *b);
/* Write dirty pages back to the file (sync). */
int sm_bridge_sync(sm_bridge *b);
/* Sync, then drop the resident pages from RAM. The data stays in the file and
 * faults back in on the next access. */
int sm_bridge_park(sm_bridge *b);
/* Real disk blocks the bridge file holds right now (touched pages only). */
uint64_t sm_bridge_disk_bytes(const sm_bridge *b);
void sm_bridge_close(sm_bridge *b);

#endif
