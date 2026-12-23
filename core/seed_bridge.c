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
#include <unistd.h>

struct sm_bridge {
    int fd;
    uint8_t *base;
    size_t len;
    uint64_t opened;
};

static const char *bridge_dir(void) {
    const char *d = getenv("SEEDMIND_BRIDGE_DIR");
    if (d && *d) return d;
    d = getenv("TMPDIR");
    if (d && *d) return d;
    return "/tmp";
}

sm_bridge *sm_bridge_open(size_t bytes) {
    sm_bridge *b;
    char path[512];
    int fd;
    void *base;
    if (bytes < 4096u) bytes = 4096u;
    b = (sm_bridge *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    snprintf(path, sizeof(path), "%s/seedmind-bridge-XXXXXX", bridge_dir());
    fd = mkstemp(path);
    if (fd < 0) {
        free(b);
        return NULL;
    }
    /* The name is removed at once: the data lives as long as the handle and
     * disappears with the process, so a crash never leaves a scratch file. */
    unlink(path);
    if (ftruncate(fd, (off_t)bytes) != 0) {
        close(fd);
        free(b);
        return NULL;
    }
    base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        free(b);
        return NULL;
    }
    b->fd = fd;
    b->base = (uint8_t *)base;
    b->len = bytes;
    return b;
}

void *sm_bridge_base(const sm_bridge *b) { return b ? b->base : NULL; }

size_t sm_bridge_bytes(const sm_bridge *b) { return b ? b->len : 0u; }

int sm_bridge_sync(sm_bridge *b) {
    if (!b || !b->base) return -1;
    return msync(b->base, b->len, MS_SYNC) == 0 ? 0 : -1;
}

int sm_bridge_park(sm_bridge *b) {
    if (!b || !b->base) return -1;
    /* Sync first: a dirty shared page must reach the file before its RAM
     * copy is dropped, or the data would be lost. */
    if (msync(b->base, b->len, MS_SYNC) != 0) return -1;
    if (madvise(b->base, b->len, MADV_DONTNEED) != 0) return -1;
    return 0;
}

uint64_t sm_bridge_disk_bytes(const sm_bridge *b) {
    struct stat st;
    if (!b || b->fd < 0) return 0;
    if (fstat(b->fd, &st) != 0) return 0;
    return (uint64_t)st.st_blocks * 512ull;
}

void sm_bridge_close(sm_bridge *b) {
    if (!b) return;
    if (b->base) {
        (void)msync(b->base, b->len, MS_SYNC);
        munmap(b->base, b->len);
    }
    if (b->fd >= 0) close(b->fd);
    free(b);
}
