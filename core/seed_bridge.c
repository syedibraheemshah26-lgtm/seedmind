/* The disk bridge: see seed_bridge.h. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_bridge.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define SM_BRIDGE_ARRAYS 4
#define SM_BRIDGE_SEGS 32

typedef struct {
    uint8_t *addr;
    size_t len;
    off_t off;
} bridge_seg;

struct sm_bridge {
    int fd;
    char path[512];
    size_t n;
    size_t live;
    size_t emb;
    size_t end;
    size_t page;
    size_t arr_bytes;
    uint8_t *arr[SM_BRIDGE_ARRAYS];
    size_t live_cov[SM_BRIDGE_ARRAYS]; /* page-rounded live bytes per array */
    size_t dense_lo;
    size_t dense_hi;
    int has_dense;
    int single; /* dense mapping covers the whole array up to dense_hi */
    off_t file_end;
    bridge_seg seg[SM_BRIDGE_SEGS];
    int nseg;
};

static const char *bridge_dir(void) {
    const char *d = getenv("SEEDMIND_BRIDGE_DIR");
    if (d && *d) return d;
    d = getenv("TMPDIR");
    if (d && *d) return d;
    return "/tmp";
}

static size_t bridge_page_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 4096u;
}

static size_t up_page(size_t x, size_t page) {
    return (x + page - 1u) & ~(size_t)(page - 1u);
}

static size_t down_page(size_t x, size_t page) { return x & ~(size_t)(page - 1u); }

static off_t bridge_map(sm_bridge *b, uint8_t *addr, size_t len) {
    void *m;
    off_t off;
    if (!len) return 0;
    off = b->file_end;
    if (ftruncate(b->fd, off + (off_t)len) != 0) return -1;
    m = mmap(addr, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, b->fd, off);
    if (m == MAP_FAILED) return -1;
    if (b->nseg < SM_BRIDGE_SEGS) {
        b->seg[b->nseg].addr = addr;
        b->seg[b->nseg].len = len;
        b->seg[b->nseg].off = off;
        b->nseg++;
    }
    b->file_end = off + (off_t)len;
    return off;
}

static int bridge_layout(sm_bridge *b) {
    size_t page = b->page;
    size_t live_pages = up_page(b->live * sizeof(float), page);
    size_t dlo, dhi;
    int a;
    b->has_dense = b->end > b->emb;
    b->dense_lo = 0;
    b->dense_hi = 0;
    if (b->has_dense) {
        b->dense_lo = down_page(b->emb * sizeof(float), page);
        b->dense_hi = up_page(b->end * sizeof(float), page);
        if (b->dense_hi > up_page(b->arr_bytes, page)) b->dense_hi = up_page(b->arr_bytes, page);
        if (b->dense_lo >= b->dense_hi) b->has_dense = 0;
    }
    dlo = b->dense_lo;
    dhi = b->dense_hi;
    /* When the live rows reach into the dense block's first page, map one
     * contiguous extent instead of overlapping two mappings. */
    b->single = b->has_dense && live_pages > dlo;
    for (a = 0; a < SM_BRIDGE_ARRAYS; a++) {
        if (b->single) {
            if (bridge_map(b, b->arr[a], dhi) < 0) return -1;
            b->live_cov[a] = dhi;
        } else {
            if (b->has_dense && bridge_map(b, b->arr[a] + dlo, dhi - dlo) < 0) return -1;
            if (live_pages && bridge_map(b, b->arr[a], live_pages) < 0) return -1;
            b->live_cov[a] = live_pages;
        }
    }
    return 0;
}

sm_bridge *sm_bridge_open(size_t n, size_t live, size_t emb, size_t end) {
    sm_bridge *b;
    char path[512];
    int fd, i;
    if (n < 1u) n = 1u;
    if (end > n) end = n;
    if (emb > end) emb = end;
    if (live > emb) live = emb;
    b = (sm_bridge *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    snprintf(path, sizeof(path), "%s/seedmind-bridge-XXXXXX", bridge_dir());
    fd = mkstemp(path);
    if (fd < 0) {
        free(b);
        return NULL;
    }
    /* Keep the name while the bridge lives: some filesystems (9p/drvfs) do
     * not let an unlinked file grow with ftruncate. It is removed on close. */
    snprintf(b->path, sizeof(b->path), "%s", path);
    b->fd = fd;
    b->n = n;
    b->live = live;
    b->emb = emb;
    b->end = end;
    b->page = bridge_page_size();
    b->arr_bytes = n * sizeof(float);
    for (i = 0; i < SM_BRIDGE_ARRAYS; i++) {
        /* The reservation is anonymous, lazy zero memory. The file-backed
         * extents are mapped over the trained ranges below. */
        void *base = mmap(NULL, b->arr_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) {
            sm_bridge_close(b);
            return NULL;
        }
        b->arr[i] = (uint8_t *)base;
    }
    if (bridge_layout(b) != 0) {
        sm_bridge_close(b);
        return NULL;
    }
    return b;
}

void *sm_bridge_array(const sm_bridge *b, int i) {
    if (!b || i < 0 || i >= SM_BRIDGE_ARRAYS) return NULL;
    return b->arr[i];
}

size_t sm_bridge_live(const sm_bridge *b) { return b ? b->live : 0u; }
size_t sm_bridge_emb(const sm_bridge *b) { return b ? b->emb : 0u; }
size_t sm_bridge_end(const sm_bridge *b) { return b ? b->end : 0u; }

int sm_bridge_grow(sm_bridge *b, size_t new_live) {
    size_t page, desired, map_to, old_cov, i;
    if (!b) return 1;
    if (new_live > b->end) new_live = b->end;
    if (new_live <= b->live) {
        b->live = new_live;
        return 0;
    }
    if (b->single) {
        b->live = new_live;
        return 0;
    }
    page = b->page;
    desired = up_page(new_live * sizeof(float), page);
    /* Above dense_lo the dense mapping already backs the page (its leading
     * bytes were zero padding); only the gap below it needs new mappings. */
    map_to = desired;
    if (b->has_dense && map_to > b->dense_lo) map_to = b->dense_lo;
    for (i = 0; i < SM_BRIDGE_ARRAYS; i++) {
        old_cov = b->live_cov[i];
        if (map_to > old_cov) {
            if (bridge_map(b, b->arr[i] + old_cov, map_to - old_cov) < 0) return 1;
        }
        if (desired > b->live_cov[i]) b->live_cov[i] = desired;
    }
    b->live = new_live;
    return 0;
}

size_t sm_bridge_logical_bytes(const sm_bridge *b) {
    return b ? (size_t)b->file_end : 0u;
}

int sm_bridge_sync(sm_bridge *b) {
    int i, rc = 0;
    if (!b) return -1;
    for (i = 0; i < b->nseg; i++)
        if (msync(b->seg[i].addr, b->seg[i].len, MS_SYNC) != 0) rc = -1;
    return rc;
}

int sm_bridge_park(sm_bridge *b) {
    int i, rc = 0;
    if (!b) return -1;
    /* Sync first: a dirty shared page must reach the file before its RAM
     * copy is dropped, or the data would be lost. */
    if (sm_bridge_sync(b) != 0) rc = -1;
    for (i = 0; i < b->nseg; i++)
        if (madvise(b->seg[i].addr, b->seg[i].len, MADV_DONTNEED) != 0) rc = -1;
    return rc;
}

uint64_t sm_bridge_disk_bytes(const sm_bridge *b) {
    struct stat st;
    if (!b || b->fd < 0) return 0;
    if (fstat(b->fd, &st) != 0) return 0;
    return (uint64_t)st.st_blocks * 512ull;
}

uint64_t sm_bridge_resident_bytes(const sm_bridge *b) {
    unsigned char *vec;
    uint64_t total = 0;
    int i;
    if (!b || !b->page) return 0;
    for (i = 0; i < b->nseg; i++) {
        size_t pages = b->seg[i].len / b->page, j;
        if (!pages) continue;
        vec = (unsigned char *)malloc(pages);
        if (!vec) continue;
        if (mincore(b->seg[i].addr, b->seg[i].len, vec) == 0) {
            for (j = 0; j < pages; j++)
                if (vec[j] & 1u) total += b->page;
        }
        free(vec);
    }
    return total;
}

void sm_bridge_close(sm_bridge *b) {
    int i;
    if (!b) return;
    (void)sm_bridge_sync(b);
    for (i = 0; i < SM_BRIDGE_ARRAYS; i++)
        if (b->arr[i]) munmap(b->arr[i], b->arr_bytes);
    if (b->fd >= 0) close(b->fd);
    if (b->path[0]) unlink(b->path);
    free(b);
}
