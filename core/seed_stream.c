/* Ontogenetic stream: the whole brain is one memory-mapped arena, so growth
 * is just writing further into the map and the resident set stays flat. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_core.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef char sm_arena_fits[(sizeof(sm_brain) <= SM_ARENA_MAX) ? 1 : -1];

static void sm_brain_zero(sm_brain *b) {
    memset(b, 0, sizeof(*b));
}

int sm_brain_open(sm_brain **out, const char *path, uint64_t seed, int create) {
    int fd;
    struct stat st;
    void *base;
    sm_brain *b;
    int fresh = 0;

    *out = NULL;
    fd = open(path, create ? (O_RDWR | O_CREAT) : O_RDWR, 0644);
    if (fd < 0) return -1;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }
    if ((uint64_t)st.st_size < (uint64_t)sizeof(sm_brain)) {
        if (ftruncate(fd, (off_t)sizeof(sm_brain)) != 0) {
            close(fd);
            return -1;
        }
        fresh = st.st_size == 0;
    }
    base = mmap(NULL, sizeof(sm_brain), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    b = (sm_brain *)base;
    if (fresh) {
        /* ftruncate guarantees a zero-filled arena: no need to touch every
         * page, which keeps startup RSS in the kilobytes. */
        sm_brain_setup(b, seed);
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_meta), MS_SYNC);
    } else if (b->meta.magic != SM_MAGIC || b->meta.version != SM_VERSION) {
        sm_brain_zero(b);
        sm_brain_setup(b, seed);
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_meta), MS_SYNC);
    } else {
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
    }
    *out = b;
    return 0;
}

void sm_brain_sync(sm_brain *b) {
    if (!b) return;
    b->meta.magic = SM_MAGIC;
    b->meta.version = SM_VERSION;
    if (b->mapped && b->map_base) msync(b->map_base, b->map_len, MS_SYNC);
}

void sm_brain_close(sm_brain *b) {
    if (!b) return;
    sm_brain_sync(b);
    if (b->mapped && b->map_base) munmap(b->map_base, b->map_len);
}

/* Estimate of live (touched) arena bytes, not the whole reserved mapping. */
size_t sm_brain_footprint(const sm_brain *b) {
    size_t bytes = sizeof(sm_meta);
    bytes += (size_t)b->meta.lex_count * sizeof(sm_lexeme);
    bytes += (size_t)b->meta.n_neurons * sizeof(sm_neuron);
    bytes += (size_t)b->meta.n_synapses * sizeof(sm_synapse);
    bytes += (size_t)b->meta.rule_count * sizeof(sm_rule);
    bytes += (size_t)(b->meta.episode_count < SM_MAX_EPISODES ? b->meta.episode_count : SM_MAX_EPISODES) *
             sizeof(sm_episode);
    bytes += sizeof(sm_branch) * SM_BRANCHES + sizeof(sm_value) * SM_VALUES;
    return bytes;
}
