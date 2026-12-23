/* Sparse page helpers: make "only trained entries are stored" true on every
 * filesystem, not only on filesystems that keep ftruncate holes sparse.
 *
 * The cortex map is a file-backed shared mapping. On Linux, MADV_REMOVE both
 * zeroes a range and releases the file blocks behind it; an old seed that was
 * written before the sparse layout therefore shrinks when it is opened again.
 * Where the call is not supported it returns 0 and the caller falls back to an
 * ordinary clear, so correctness never depends on the filesystem. */
#ifndef SEED_SPARSE_H
#define SEED_SPARSE_H

#include <stddef.h>

/* The size of one virtual-memory page. */
size_t sm_pages_size(void);

/* Release every full page wholly inside [addr, addr+len) and leave it zero.
 * Returns 1 when the kernel released the blocks, 0 when it could not. */
int sm_pages_release(void *addr, size_t len);

/* Zero [addr, addr+len) and release its blocks when possible. */
void sm_pages_release_zero(void *addr, size_t len);

#endif
