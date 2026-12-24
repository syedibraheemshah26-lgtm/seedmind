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

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef char sm_arena_fits[(sizeof(sm_brain) <= SM_ARENA_MAX) ? 1 : -1];

static void sm_brain_zero(sm_brain *b) {
    memset(b, 0, sizeof(*b));
}

/* The eye's grid sits inside the arena, so growing it means moving everything
 * behind it up by the two arrays that grew, and zero-filling the cells the old
 * eye never had. The few values it did hold stay at the head of the finer
 * grid, where the same room lands the next time it is seen. Nothing else in
 * the arena moves: lexicon, rules, values, parameters and the cortex survive
 * a lift untouched.
 *
 * v19 kept 16 region cells, v20 kept 192, v21 keeps 256x192. Each lift is one
 * memmove of the tail, so a seed is never thrown away to widen its eye. */
#define SM_V19_CELLS 16u
#define SM_V20_CELLS 192u
/* v22 appended the live retina at the very end of the arena, so a v21 brain
 * keeps every offset: the lift is "extend the file and accept". */
#define SM_V21_SIZE (offsetof(sm_brain, retina))
#define SM_EYE_GROWTH_V20 (2u * ((size_t)SM_V20_CELLS - SM_V19_CELLS) * sizeof(float))
#define SM_EYE_GROWTH_V21 (2u * ((size_t)SM_SEEN_MAX - SM_V20_CELLS) * sizeof(float))

static int sm_brain_lift_eye(sm_brain *b, size_t old_cells) {
    size_t off = offsetof(sm_brain, seen) + offsetof(sm_seen, cell);
    size_t old_tail = off + 2u * old_cells * sizeof(float);
    size_t new_tail = off + 2u * (size_t)SM_SEEN_MAX * sizeof(float);
    size_t bytes = sizeof(sm_brain) - new_tail;
    float *cell = (float *)malloc(old_cells * sizeof(float));
    float *edge = (float *)malloc(old_cells * sizeof(float));

    if (!cell || !edge || old_tail >= new_tail) {
        free(cell);
        free(edge);
        return -1;
    }
    memcpy(cell, (char *)b + off, old_cells * sizeof(float));
    memcpy(edge, (char *)b + off + old_cells * sizeof(float), old_cells * sizeof(float));
    memmove((char *)b + new_tail, (char *)b + old_tail, bytes);
    memset((char *)b + off, 0, new_tail - off);
    memcpy((char *)b + off, cell, old_cells * sizeof(float));
    memcpy((char *)b + off + (size_t)SM_SEEN_MAX * sizeof(float), edge,
           old_cells * sizeof(float));
    free(cell);
    free(edge);
    b->meta.version = SM_VERSION;
    return 0;
}

int sm_sidecar_mode(void) {
    const char *v = getenv("SEEDMIND_CORE_SIDECAR");
    return v && *v && strcmp(v, "0") != 0;
}

int sm_brain_open(sm_brain **out, const char *path, uint64_t seed, int create) {
    int fd;
    struct stat st;
    void *base;
    sm_brain *b;
    int fresh = 0;
    int side = sm_sidecar_mode();
    uint64_t was = 0;

    *out = NULL;
    if (side) fd = open(path, O_RDONLY, 0644);
    else fd = open(path, create ? (O_RDWR | O_CREAT) : O_RDWR, 0644);
    if (fd < 0) return -1;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }
    was = (uint64_t)st.st_size;
    if (side) {
        /* A sidecar only reads a current seed: it must never migrate, extend
         * or sync the files the live core is holding. */
        if (was != (uint64_t)sizeof(sm_brain)) {
            close(fd);
            return -1;
        }
        base = mmap(NULL, sizeof(sm_brain), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) return -1;
        b = (sm_brain *)base;
        memset(&b->retina, 0, sizeof(b->retina));
        if (b->meta.magic != SM_MAGIC || b->meta.version != SM_VERSION) {
            munmap(base, sizeof(sm_brain));
            return -1;
        }
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        *out = b;
        return 0;
    }
    if (was < (uint64_t)sizeof(sm_brain)) {
        /* A shorter arena is an older layout: extend it and let the loader
         * lift what it can read rather than throw the seed's mind away. */
        if (ftruncate(fd, (off_t)sizeof(sm_brain)) != 0) {
            close(fd);
            return -1;
        }
        fresh = was == 0;
    }
    base = mmap(NULL, sizeof(sm_brain), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    b = (sm_brain *)base;
    /* A mapped arena carries whatever the last process left in the retina
     * fields: pointers are runtime only and must never be trusted from disk. */
    memset(&b->retina, 0, sizeof(b->retina));
    if (fresh) {
        /* ftruncate guarantees a zero-filled arena: no need to touch every
         * page, which keeps startup RSS in the kilobytes. */
        sm_brain_setup(b, seed);
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_meta), MS_SYNC);
    } else if (b->meta.magic == SM_MAGIC && b->meta.version == 21u) {
        /* Already this layout. */
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
    } else if (b->meta.magic == SM_MAGIC && b->meta.version == 20u &&
               (was + SM_EYE_GROWTH_V21 == (uint64_t)sizeof(sm_brain) ||
                was == (uint64_t)sizeof(sm_brain)) &&
               sm_brain_lift_eye(b, SM_V20_CELLS) == 0) {
        /* The 192-cell eye becomes a 256x192 one; the mind is untouched. */
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_brain), MS_SYNC);
    } else if (b->meta.magic == SM_MAGIC && b->meta.version == 19u &&
               (was + SM_EYE_GROWTH_V20 + SM_EYE_GROWTH_V21 == (uint64_t)sizeof(sm_brain) ||
                was == (uint64_t)sizeof(sm_brain)) &&
               sm_brain_lift_eye(b, SM_V19_CELLS) == 0) {
        /* Lifted in place: the lexicon, the rules, the value basins and the
         * parameters all survive, and the finer eye starts half-blind. */
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_brain), MS_SYNC);
    } else if (b->meta.magic == SM_MAGIC && b->meta.version == 21u &&
               was <= (uint64_t)SM_V21_SIZE) {
        /* The eye moved out of the arena and nothing before it moved: the
         * mind, the lexicon, the rules and every parameter survive as they
         * are, and the retina is simply allocated on the first look. */
        b->meta.version = SM_VERSION;
        b->mapped = 1;
        b->map_base = base;
        b->map_len = sizeof(sm_brain);
        snprintf(b->path, sizeof(b->path), "%s", path);
        msync(base, sizeof(sm_brain), MS_SYNC);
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

/* Idle: write the arena back and let the kernel drop its pages from RAM.
 * The mind stays in the file and faults back in on the next touch. */
void sm_brain_park(sm_brain *b) {
    const char *v = getenv("SEEDMIND_PARK");
    if (!b || !b->mapped || !b->map_base) return;
    if (sm_sidecar_mode()) return;
    if (v && *v && !strcmp(v, "0")) return;
    msync(b->map_base, b->map_len, MS_SYNC);
    madvise(b->map_base, b->map_len, MADV_DONTNEED);
}

void sm_brain_sync(sm_brain *b) {
    if (!b || sm_sidecar_mode()) return;
    b->meta.magic = SM_MAGIC;
    b->meta.version = SM_VERSION;
    if (b->mapped && b->map_base) msync(b->map_base, b->map_len, MS_SYNC);
}

void sm_brain_close(sm_brain *b) {
    if (!b) return;
    sm_brain_sync(b);
    sm_retina_free(b);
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
