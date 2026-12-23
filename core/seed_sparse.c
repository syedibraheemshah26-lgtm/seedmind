/* Sparse page helpers: see seed_sparse.h. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_sparse.h"

#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

size_t sm_pages_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 4096u;
}

int sm_pages_release(void *addr, size_t len) {
    uintptr_t a, lo, hi;
    size_t page = sm_pages_size();
    if (!addr || !len) return 0;
    a = (uintptr_t)addr;
    lo = (a + page - 1u) & ~(uintptr_t)(page - 1u);
    hi = (a + len) & ~(uintptr_t)(page - 1u);
    if (hi <= lo) return 0;
#ifdef MADV_REMOVE
    if (madvise((void *)lo, hi - lo, MADV_REMOVE) == 0) return 1;
#endif
    return 0;
}

void sm_pages_release_zero(void *addr, size_t len) {
    uintptr_t a, lo, hi;
    size_t page = sm_pages_size();
    if (!addr || !len) return;
    a = (uintptr_t)addr;
    lo = (a + page - 1u) & ~(uintptr_t)(page - 1u);
    hi = (a + len) & ~(uintptr_t)(page - 1u);
    if (hi > lo) {
        /* The full pages can leave the file; the partial edges are cleared
         * in place so the whole range really reads as zero. */
        if (!sm_pages_release((void *)lo, hi - lo)) {
            memset(addr, 0, len);
            return;
        }
        if (lo > a) memset(addr, 0, lo - a);
        if (a + len > hi) memset((void *)hi, 0, (a + len) - hi);
        return;
    }
    memset(addr, 0, len);
}
