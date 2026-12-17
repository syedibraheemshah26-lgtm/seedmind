/* Cortex memory organ: sparse mmap, hashed neuron clusters, sleep pruning. */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_cortex.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CX_MAGIC 0x534d4358u /* "SMCX" */
#define CX_VERSION 4u
#define CX_HEADER_BYTES 4096u
#define CX_CLUSTER_OFF CX_HEADER_BYTES
#define CX_CLUSTER_BYTES (SM_CX_CLUSTERS * sizeof(sm_cx_cluster))
#define CX_SKILL_OFF ((CX_CLUSTER_OFF + CX_CLUSTER_BYTES + 7u) & ~(size_t)7u)
#define CX_SKILL_BYTES (SM_SKILL_SLOTS * sizeof(sm_skill_seq))
#define CX_DORMANT_OFF ((CX_SKILL_OFF + CX_SKILL_BYTES + 4095u) & ~(size_t)4095u)
#define CX_DORMANT_BYTES (SM_CX_DORMANT * sizeof(sm_dormant_node))
#define CX_NODE_OFF ((CX_DORMANT_OFF + CX_DORMANT_BYTES + 4095u) & ~(size_t)4095u)

typedef struct {
    uint64_t hash;
    uint32_t node_count;
    float strength;
    sm_point centroid;
    char label[24];
    uint8_t alive;
    uint8_t pad[3];
} sm_cx_cluster;

typedef struct {
    uint64_t hash;
    uint32_t lex;
    uint16_t cluster;
    uint8_t kind;
    uint8_t used;
    float w;
    char text[40];
} sm_cx_node;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t awake;
    uint32_t cluster_count;
    uint32_t node_count;
    uint32_t next_node;
    uint64_t cap_bytes;
    uint64_t max_bytes;
    uint64_t seed;
    uint64_t learned;
    uint64_t pruned;
    uint64_t cluster_evictions;
    uint64_t sleeps;
    uint64_t tick;
    uint64_t hash_seed;
    uint64_t dormant_count;
    uint64_t dormant_archived;   /* every belief ever set down */
    uint64_t dormant_surfaced;   /* times one has come back up */
} sm_cx_header;

struct sm_cortex {
    int fd;
    void *base;
    size_t map_len;
    uint64_t cap_bytes;
    uint64_t max_bytes;
    sm_cx_header *h;
    sm_cx_cluster *clusters;
    sm_skill_seq *skills;
    sm_dormant_node *dormant;
    sm_cx_node *nodes;
    uint64_t node_cap;
    char path[512];
};

/* Domain seeds: single labels used to specialise clusters, never sentences. */
static const char *const CX_DOMAINS[] = {"language", "values", "code", "logic", "facts", "systems"};
#define CX_NDOMAINS ((int)(sizeof(CX_DOMAINS) / sizeof(CX_DOMAINS[0])))

static const char *const CX_CODE_WORDS[] = {"def", "class", "return", "function", "compile",
                                            "algorithm", "loop", "array", "buffer", "pointer",
                                            "struct", "import", "while", "int", "void", "code"};
static const char *const CX_LOGIC_WORDS[] = {"because", "therefore", "proof", "implies", "logic",
                                             "valid", "argument", "premise", "conclusion", "reason"};
static const char *const CX_FACT_WORDS[] = {"measured", "evidence", "fact", "observed",
                                            "experiment", "result", "data", "study", "record"};
static const char *const CX_SYSTEM_WORDS[] = {"system", "network", "process", "memory", "thread",
                                              "server", "kernel", "cache", "storage", "stream"};
/* The world cluster is where seeing lands: scenes, shapes, contours, the
 * layout of a desktop. Without these words every frame would fall through to
 * the language cluster and the world organ would never fill. */
static const char *const CX_WORLD_WORDS[] = {"sight",  "scene",  "shape",   "shapes", "contour",
                                             "depth",  "region", "regions", "layout", "grid",
                                             "visual", "frame",  "frames",  "motion", "edge",
                                             "light",  "surface", "horizon"};

static int cx_word_in(const char *w, const char *const *set, size_t n) {
    size_t i;
    for (i = 0; i < n; i++)
        if (!strcmp(w, set[i])) return 1;
    return 0;
}

static const char *cx_classify(const char *text) {
    char w[64];
    size_t k = 0;
    int code = 0, logic = 0, fact = 0, system = 0, values = 0, world = 0;
    const char *p = text;
    for (;;) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '_') {
            if (k + 1 < sizeof(w)) w[k++] = (char)tolower(c);
        } else {
            w[k] = '\0';
            if (k >= 3) {
                if (cx_word_in(w, CX_CODE_WORDS, sizeof(CX_CODE_WORDS) / sizeof(CX_CODE_WORDS[0])))
                    code++;
                if (cx_word_in(w, CX_LOGIC_WORDS,
                               sizeof(CX_LOGIC_WORDS) / sizeof(CX_LOGIC_WORDS[0])))
                    logic++;
                if (cx_word_in(w, CX_FACT_WORDS, sizeof(CX_FACT_WORDS) / sizeof(CX_FACT_WORDS[0])))
                    fact++;
                if (cx_word_in(w, CX_SYSTEM_WORDS,
                               sizeof(CX_SYSTEM_WORDS) / sizeof(CX_SYSTEM_WORDS[0])))
                    system++;
                if (cx_word_in(w, CX_WORLD_WORDS,
                               sizeof(CX_WORLD_WORDS) / sizeof(CX_WORLD_WORDS[0])))
                    world++;
                if (!strcmp(w, "care") || !strcmp(w, "kind") || !strcmp(w, "honest") ||
                    !strcmp(w, "harm") || !strcmp(w, "empathy") || !strcmp(w, "curiosity") ||
                    !strcmp(w, "trust") || !strcmp(w, "gentle"))
                    values++;
            }
            k = 0;
            if (!c) break;
        }
        p++;
    }
    if (world >= code && world >= logic && world >= fact && world >= system &&
        world >= values && world > 0)
        return "world";
    if (code >= logic && code >= fact && code >= system && code >= values && code > 0) return "code";
    if (logic >= fact && logic >= system && logic >= values && logic > 0) return "logic";
    if (fact >= system && fact >= values && fact > 0) return "facts";
    if (system >= values && system > 0) return "systems";
    if (values > 0) return "values";
    return "language";
}

static uint64_t cx_mix(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

static void cx_bind(sm_cortex *cx) {
    cx->h = (sm_cx_header *)cx->base;
    cx->clusters = (sm_cx_cluster *)((char *)cx->base + CX_CLUSTER_OFF);
    cx->skills = (sm_skill_seq *)((char *)cx->base + CX_SKILL_OFF);
    cx->dormant = (sm_dormant_node *)((char *)cx->base + CX_DORMANT_OFF);
    cx->nodes = (sm_cx_node *)((char *)cx->base + CX_NODE_OFF);
    cx->node_cap =
        cx->cap_bytes > CX_NODE_OFF ? (cx->cap_bytes - CX_NODE_OFF) / sizeof(sm_cx_node) : 0;
}

static int cx_map(sm_cortex *cx, uint64_t bytes) {
    void *base;
    if (ftruncate(cx->fd, (off_t)bytes) != 0) return -1;
    base = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, cx->fd, 0);
    if (base == MAP_FAILED) return -1;
    if (cx->base) munmap(cx->base, cx->map_len);
    cx->base = base;
    cx->map_len = (size_t)bytes;
    cx->cap_bytes = bytes;
    cx_bind(cx);
    return 0;
}

/* Grow without losing entries: map the larger view at a fresh address while
 * the old view is still mapped, rehash across, then drop the old view. */
static int cx_grow(sm_cortex *cx, uint64_t want) {
    sm_cx_node *old_nodes;
    void *old_base;
    size_t old_len;
    uint64_t old_cap, i;

    if (want <= cx->cap_bytes) return 0;
    if (want > cx->max_bytes) want = cx->max_bytes;
    if (want <= cx->cap_bytes) return 0;
    if (ftruncate(cx->fd, (off_t)want) != 0) return -1;
    {
        void *nb = mmap(NULL, (size_t)want, PROT_READ | PROT_WRITE, MAP_SHARED, cx->fd, 0);
        if (nb == MAP_FAILED) return -1;
        old_nodes = cx->nodes;
        old_cap = cx->node_cap;
        old_base = cx->base;
        old_len = cx->map_len;
        cx->base = nb;
        cx->map_len = (size_t)want;
        cx->cap_bytes = want;
        cx_bind(cx);
        cx->h->cap_bytes = want;
    }
    for (i = 0; i < old_cap; i++) {
        sm_cx_node e;
        uint64_t home, slot;
        if (!old_nodes[i].used) continue;
        e = old_nodes[i];
        home = cx_mix(e.hash ^ ((uint64_t)e.cluster * 0x9e3779b97f4a7c15ull)) % cx->node_cap;
        slot = home;
        while (cx->nodes[slot].used && slot + 1 < cx->node_cap) slot++;
        cx->nodes[slot] = e;
    }
    munmap(old_base, old_len);
    return 0;
}

static void cx_init(sm_cortex *cx, uint64_t seed) {
    memset(cx->h, 0, CX_HEADER_BYTES);
    memset(cx->clusters, 0, CX_CLUSTER_BYTES);
    memset(cx->skills, 0, CX_SKILL_BYTES);
    memset(cx->dormant, 0, CX_DORMANT_BYTES);
    cx->h->magic = CX_MAGIC;
    cx->h->version = CX_VERSION;
    cx->h->seed = seed;
    cx->h->hash_seed = cx_mix(seed ^ 0x9e3779b97f4a7c15ull);
    cx->h->cap_bytes = cx->cap_bytes;
    cx->h->max_bytes = cx->max_bytes;
}

sm_cortex *sm_cortex_open(const char *path, uint64_t seed, uint64_t max_bytes, int create) {
    sm_cortex *cx;
    struct stat st;
    int fresh = 0;

    if (!create && stat(path, &st) != 0) return NULL;
    if (max_bytes < SM_CX_MIN_BUDGET) max_bytes = SM_CX_MIN_BUDGET;
    cx = (sm_cortex *)calloc(1, sizeof(*cx));
    if (!cx) return NULL;
    cx->fd = open(path, create ? (O_RDWR | O_CREAT) : O_RDWR, 0644);
    if (cx->fd < 0) {
        free(cx);
        return NULL;
    }
    if (fstat(cx->fd, &st) != 0) {
        close(cx->fd);
        free(cx);
        return NULL;
    }
    cx->max_bytes = max_bytes;
    snprintf(cx->path, sizeof(cx->path), "%s", path);
    if ((uint64_t)st.st_size < CX_NODE_OFF + 4096ull * sizeof(sm_cx_node)) {
        uint64_t initial = SM_CX_MIN_BYTES;
        if (initial > max_bytes) initial = max_bytes;
        if (cx_map(cx, initial) != 0) {
            close(cx->fd);
            free(cx);
            return NULL;
        }
        fresh = 1;
    } else {
        if (cx_map(cx, (uint64_t)st.st_size) != 0) {
            close(cx->fd);
            free(cx);
            return NULL;
        }
        if (cx->h->magic != CX_MAGIC || cx->h->version != CX_VERSION) fresh = 1;
    }
    if (fresh) {
        cx_init(cx, seed);
    } else {
        cx->h->max_bytes = max_bytes;
    }
    return cx;
}

void sm_cortex_close(sm_cortex *cx) {
    if (!cx) return;
    if (cx->base) {
        msync(cx->base, cx->map_len, MS_SYNC);
        munmap(cx->base, cx->map_len);
    }
    if (cx->fd >= 0) close(cx->fd);
    free(cx);
}

int sm_cortex_save(sm_cortex *cx) {
    if (!cx || !cx->base) return -1;
    msync(cx->base, cx->map_len, MS_SYNC);
    return 0;
}

int sm_cortex_awake(const sm_cortex *cx) { return cx && cx->h && cx->h->awake ? 1 : 0; }

static int cx_cluster_slot(const sm_cortex *cx, uint64_t hash) {
    uint64_t home = cx_mix(hash ^ cx->h->hash_seed) % SM_CX_CLUSTERS;
    uint64_t i;
    for (i = 0; i < SM_CX_CLUSTERS; i++) {
        uint64_t s = (home + i) % SM_CX_CLUSTERS;
        if (!cx->clusters[s].alive || cx->clusters[s].hash == hash) return (int)s;
    }
    return -1;
}

/* The table is a hardware bound: when every slot is taken the weakest cluster
 * (fewest nodes, then lowest strength) is folded away to make room. */
static int cx_cluster_evict(sm_cortex *cx) {
    uint64_t i, best = 0;
    for (i = 1; i < SM_CX_CLUSTERS; i++) {
        if (cx->clusters[i].node_count < cx->clusters[best].node_count ||
            (cx->clusters[i].node_count == cx->clusters[best].node_count &&
             cx->clusters[i].strength < cx->clusters[best].strength))
            best = i;
    }
    memset(&cx->clusters[best], 0, sizeof(cx->clusters[best]));
    cx->h->cluster_evictions++;
    return (int)best;
}

static int cx_cluster_get(sm_cortex *cx, const char *label, int create) {
    uint64_t hash = sm_hash64(label, strlen(label));
    int slot = cx_cluster_slot(cx, hash);
    sm_cx_cluster *c;
    if (slot < 0 && create) slot = cx_cluster_evict(cx);
    if (slot < 0) return -1;
    c = &cx->clusters[slot];
    if (c->alive) return slot;
    if (!create) return -1;
    memset(c, 0, sizeof(*c));
    c->alive = 1;
    c->hash = hash;
    c->strength = 0.15f;
    snprintf(c->label, sizeof(c->label), "%s", label);
    sm_point_from_hash(hash, &c->centroid);
    cx->h->cluster_count++;
    return slot;
}

int sm_cortex_activate(sm_cortex *cx) {
    int i;
    if (!cx) return -1;
    if (cx->h->awake) return 0;
    cx->h->awake = 1;
    for (i = 0; i < CX_NDOMAINS; i++) cx_cluster_get(cx, CX_DOMAINS[i], 1);
    return 0;
}

static int cx_node_insert(sm_cortex *cx, int cluster, uint32_t lex, uint64_t hash,
                          const char *text) {
    uint64_t home, slot, i;
    sm_cx_node *n;
    if (cx->node_cap == 0) return -1;
    if ((double)cx->h->node_count > 0.85 * (double)cx->node_cap) {
        if (cx_grow(cx, cx->cap_bytes * 2) != 0) return -1;
    }
    home = cx_mix(hash ^ ((uint64_t)cluster * 0x9e3779b97f4a7c15ull)) % cx->node_cap;
    for (i = 0; i < cx->node_cap; i++) {
        slot = (home + i) % cx->node_cap;
        n = &cx->nodes[slot];
        if (!n->used) {
            n->used = 1;
            n->hash = hash;
            n->lex = lex;
            n->cluster = (uint16_t)cluster;
            n->kind = 0;
            n->w = 0.55f;
            snprintf(n->text, sizeof(n->text), "%s", text);
            cx->h->next_node++;
            cx->h->node_count++;
            return (int)slot;
        }
        if (n->hash == hash && n->cluster == (uint16_t)cluster) {
            n->w += 0.05f;
            if (n->w > 1.5f) n->w = 1.5f;
            if (lex) n->lex = lex;
            return (int)slot;
        }
    }
    return -1;
}

int sm_cortex_learn(sm_cortex *cx, const char *text, const int *ids, int n) {
    char w[64];
    size_t k = 0;
    const char *p;
    int cluster;
    uint32_t learned = 0;
    if (!cx || !cx->h->awake) return 0;
    if (!text) text = "";
    cluster = cx_cluster_get(cx, cx_classify(text), 1);
    if (cluster < 0) return 0;
    p = text;
    for (;;) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '_') {
            if (k + 1 < sizeof(w)) w[k++] = (char)tolower(c);
        } else {
            w[k] = '\0';
            if (k >= 3) {
                uint64_t h = sm_hash64(w, k);
                if (cx_node_insert(cx, cluster, 0, h, w) >= 0) learned++;
            }
            k = 0;
            if (!c) break;
        }
        p++;
    }
    if (ids) {
        int i;
        for (i = 0; i < n; i++) {
            char tag[32];
            if (ids[i] <= 0) continue;
            snprintf(tag, sizeof(tag), "lex:%d", ids[i]);
            if (cx_node_insert(cx, cluster, (uint32_t)ids[i], sm_hash64(tag, strlen(tag)), tag) >=
                0)
                learned++;
        }
    }
    cx->h->learned += learned;
    cx->h->tick++;
    if (learned) {
        sm_cx_cluster *c = &cx->clusters[cluster];
        c->strength += 0.004f * (float)learned;
        if (c->strength > 1.5f) c->strength = 1.5f;
        c->node_count += learned;
    }
    return (int)learned;
}

/* Hot pinning: with a larger RAM budget the cortex's live clusters are pulled
 * into resident memory up front, so cluster growth and lookup run at memory
 * speed instead of stalling on page faults. Returns the bytes advised. */
uint64_t sm_cortex_pin(sm_cortex *cx, uint64_t bytes) {
    uint64_t live, want;
    long page;
    if (!cx || !cx->base) return 0;
    page = sysconf(_SC_PAGESIZE);
    if (page <= 0) page = 4096;
    /* The node table is written front to back, so the live part is the header,
     * the clusters and the nodes up to next_node. Pinning past that would pull
     * empty pages into RAM for nothing. */
    live = (uint64_t)CX_NODE_OFF + ((uint64_t)cx->h->next_node + 1) * sizeof(sm_cx_node);
    if (live > cx->map_len) live = cx->map_len;
    want = bytes && bytes < live ? bytes : live;
    want = (want + (uint64_t)page - 1) & ~((uint64_t)page - 1);
    if (want > cx->map_len) want = cx->map_len;
    if (madvise(cx->base, (size_t)want, MADV_WILLNEED) != 0) return 0;
    return want;
}

int sm_cortex_sleep(sm_cortex *cx) {
    uint64_t i;
    uint32_t counts[SM_CX_CLUSTERS];
    uint32_t pruned = 0;
    int c;
    if (!cx || !cx->h->awake) return 0;
    memset(counts, 0, sizeof(counts));
    for (i = 0; i < cx->node_cap; i++) {
        sm_cx_node *n = &cx->nodes[i];
        if (!n->used) continue;
        n->w *= 0.982f;
        if (n->w < 0.05f) {
            n->used = 0;
            pruned++;
            cx->h->node_count--;
            continue;
        }
        if (n->cluster < SM_CX_CLUSTERS) counts[n->cluster]++;
    }
    for (c = 0; c < SM_CX_CLUSTERS; c++) {
        sm_cx_cluster *cl = &cx->clusters[c];
        if (!cl->alive) continue;
        cl->node_count = counts[c];
        cl->strength *= 0.985f;
    }
    cx->h->pruned += pruned;
    cx->h->sleeps++;
    return (int)pruned;
}

int sm_cortex_set_max(sm_cortex *cx, uint64_t max_bytes) {
    if (!cx) return -1;
    if (max_bytes < SM_CX_MIN_BUDGET) max_bytes = SM_CX_MIN_BUDGET;
    cx->max_bytes = max_bytes;
    cx->h->max_bytes = max_bytes;
    if (max_bytes <= cx->cap_bytes) return 0;
    if ((double)cx->h->node_count > 0.5 * (double)cx->node_cap) {
        uint64_t want = cx->cap_bytes * 2;
        if (want > max_bytes) want = max_bytes;
        return cx_grow(cx, want);
    }
    return 0;
}

int sm_cortex_cluster_count(const sm_cortex *cx) {
    if (!cx || !cx->h) return 0;
    return (int)cx->h->cluster_count;
}

int sm_cortex_node_count(const sm_cortex *cx) {
    if (!cx || !cx->h) return 0;
    return (int)cx->h->node_count;
}

int sm_cortex_pick(const sm_cortex *cx, uint32_t salt, char *label, size_t cap, uint32_t *ids,
                   int max_ids) {
    uint64_t i, start;
    int got = 0;
    if (label && cap) label[0] = '\0';
    if (!cx || !cx->h->awake || cx->h->cluster_count == 0) return 0;
    start = cx_mix(cx->h->hash_seed ^ ((uint64_t)salt * 0x9e3779b97f4a7c15ull)) % SM_CX_CLUSTERS;
    for (i = 0; i < SM_CX_CLUSTERS; i++) {
        uint64_t s = (start + i) % SM_CX_CLUSTERS;
        const sm_cx_cluster *c = &cx->clusters[s];
        uint64_t j, off;
        if (!c->alive || c->node_count == 0) continue;
        if (label && cap) snprintf(label, cap, "%s", c->label);
        off = cx_mix(cx->h->hash_seed ^ ((uint64_t)salt * 0x2545f4914f6cdd1dull)) % cx->node_cap;
        for (j = 0; j < cx->node_cap && got < max_ids; j++) {
            const sm_cx_node *n = &cx->nodes[(off + j) % cx->node_cap];
            if (!n->used || n->cluster != (uint16_t)s || n->lex == 0) continue;
            if (ids) ids[got] = n->lex;
            got++;
        }
        return got;
    }
    return 0;
}

/* What a digest needs to know about this organ, without parsing its stats. */
void sm_cortex_debt_counts(const sm_cortex *cx, uint32_t *nodes, uint64_t *learned,
                           uint64_t *pruned) {
    if (nodes) *nodes = (cx && cx->h) ? cx->h->node_count : 0;
    if (learned) *learned = (cx && cx->h) ? cx->h->learned : 0;
    if (pruned) *pruned = (cx && cx->h) ? cx->h->pruned : 0;
}

/* The seven trunks, in the order they are specialised. A trunk is a cluster
 * whose label is one of these; everything else is a specialised child. */
static const char *const CX_TRUNKS[CX_NDOMAINS + 1] = {"language", "values", "code",
                                                       "logic",    "facts",  "systems",
                                                       "world"};
#define CX_NTRUNKS ((int)(sizeof(CX_TRUNKS) / sizeof(CX_TRUNKS[0])))

/* Branches: neighbourhoods inside a trunk. Each concept node carries the
 * lexeme it names, and that lexeme has a place in the Poincare ball, so the
 * trunk is divided into eight angular sectors and four radial bands and any
 * bucket holding two or more concepts is a branch that grew there. Nothing is
 * stored: a branch appears when memories consolidate into it, which is what
 * makes the count a read-out of structure rather than a counter. */
int sm_cortex_branches(const sm_cortex *cx, const sm_brain *b, int *per_trunk, int n) {
    uint64_t trunk_hash[CX_NTRUNKS];
    int trunk_slot[CX_NTRUNKS];
    uint8_t count[CX_NTRUNKS][32];
    uint64_t i;
    int t, total = 0;

    if (!cx || !cx->h || !b) return 0;
    for (t = 0; t < CX_NTRUNKS; t++) {
        trunk_hash[t] = sm_hash64(CX_TRUNKS[t], strlen(CX_TRUNKS[t]));
        trunk_slot[t] = -1;
    }
    for (i = 0; i < SM_CX_CLUSTERS; i++) {
        if (!cx->clusters[i].alive) continue;
        for (t = 0; t < CX_NTRUNKS; t++)
            if (cx->clusters[i].hash == trunk_hash[t]) trunk_slot[t] = (int)i;
    }
    memset(count, 0, sizeof(count));
    for (i = 0; i < cx->node_cap; i++) {
        const sm_cx_node *nd = &cx->nodes[i];
        const sm_point *p;
        float ang, r;
        int slot = -1, sec, band;
        if (!nd->used || nd->lex == 0 || nd->lex >= b->meta.lex_count) continue;
        for (t = 0; t < CX_NTRUNKS; t++)
            if (trunk_slot[t] == (int)nd->cluster) { slot = t; break; }
        if (slot < 0) continue;
        p = &b->lex[nd->lex].pos;
        ang = atan2f(p->p[1], p->p[0]);
        r = sqrtf(p->p[0] * p->p[0] + p->p[1] * p->p[1] + p->p[2] * p->p[2]);
        sec = (int)((ang + 3.14159265f) / 6.28318531f * 8.0f);
        band = (int)(r * 4.0f);
        if (sec < 0) sec = 0;
        if (sec > 7) sec = 7;
        if (band < 0) band = 0;
        if (band > 3) band = 3;
        if (count[slot][sec * 4 + band] < 255) count[slot][sec * 4 + band]++;
    }
    for (t = 0; t < CX_NTRUNKS; t++) {
        int branches = 0, k;
        for (k = 0; k < 32; k++)
            if (count[t][k] >= 2) branches++;
        if (per_trunk && t < n) per_trunk[t] = branches;
        total += branches;
    }
    return total;
}

void sm_cortex_stats(const sm_cortex *cx, const sm_brain *b, char *out, size_t cap) {
    int per[CX_NTRUNKS];
    int branches = 0, t;
    if (!cx || !cx->h) {
        snprintf(out, cap,
                 "{\"awake\":false,\"clusters\":0,\"nodes\":0,\"cap_bytes\":0,"
                 "\"max_bytes\":0,\"disk_bytes\":0,\"learned\":0,\"pruned\":0,"
                 "\"sleeps\":0,\"path\":\"\",\"trunks\":%d,\"branches\":0,"
                 "\"branch_map\":[]}",
                 CX_NTRUNKS);
        return;
    }
    for (t = 0; t < CX_NTRUNKS; t++) per[t] = 0;
    if (b) branches = sm_cortex_branches(cx, b, per, CX_NTRUNKS);
    snprintf(out, cap,
             "{\"awake\":%s,\"clusters\":%u,\"nodes\":%u,\"cap_bytes\":%llu,"
             "\"max_bytes\":%llu,\"disk_bytes\":%llu,\"learned\":%llu,\"pruned\":%llu,"
             "\"sleeps\":%llu,\"path\":\"%s\",\"trunks\":%d,\"branches\":%d,"
             "\"branch_map\":[%d,%d,%d,%d,%d,%d,%d]}",
             cx->h->awake ? "true" : "false", cx->h->cluster_count, cx->h->node_count,
             (unsigned long long)cx->cap_bytes, (unsigned long long)cx->max_bytes,
             (unsigned long long)cx->cap_bytes, (unsigned long long)cx->h->learned,
             (unsigned long long)cx->h->pruned, (unsigned long long)cx->h->sleeps, cx->path,
             CX_NTRUNKS, branches, per[0], per[1], per[2], per[3], per[4], per[5], per[6]);
}

/* ------------------------------------------------------------ basal ganglia
 * The procedural store. A skill is only written when walking it actually
 * lowered free energy, and a skill that keeps working is reinforced in place
 * instead of being re-learned, which is what makes a habit a habit. */

static uint64_t skill_key(const uint32_t *steps, int n) {
    uint64_t h = 1469598103934665603ull;
    int i;
    for (i = 0; i < n && i < SM_SKILL_STEPS; i++) {
        h ^= (uint64_t)steps[i] + 0x9e3779b97f4a7c15ull;
        h *= 1099511628211ull;
        h ^= h >> 29;
    }
    return h;
}

int sm_cortex_skill_observe(sm_cortex *cx, const uint32_t *steps, int n, float delta_fe) {
    int i, slot = -1, weakest = 0;
    float weakest_reinf = 1e9f;
    uint64_t key;
    if (!cx || !cx->h || !cx->h->awake || !steps) return 0;
    if (n < 3 || n > SM_SKILL_STEPS) return 0;
    if (delta_fe >= -0.01f) return 0; /* it did not reduce free energy */
    key = skill_key(steps, n);
    for (i = 0; i < SM_SKILL_SLOTS; i++) {
        sm_skill_seq *sk = &cx->skills[i];
        if (sk->alive && sk->hash == key) {
            sk->reinf += -delta_fe;
            if (-delta_fe > sk->best) sk->best = -delta_fe;
            if (sk->uses < 60000) sk->uses++;
            return 1;
        }
        if (!sk->alive) {
            if (slot < 0) slot = i;
            continue;
        }
        if (sk->reinf < weakest_reinf) {
            weakest_reinf = sk->reinf;
            weakest = i;
        }
    }
    /* Full: a new habit may still displace the weakest one, but only if it
     * taught more in one walk than the stored one has taught in all of its. */
    if (slot < 0) {
        if (-delta_fe <= weakest_reinf) return 0;
        slot = weakest;
    }
    {
        sm_skill_seq *sk = &cx->skills[slot];
        memset(sk, 0, sizeof(*sk));
        sk->alive = 1;
        sk->n = (uint8_t)n;
        sk->uses = 1;
        sk->reinf = -delta_fe;
        sk->best = -delta_fe;
        sk->hash = key;
        for (i = 0; i < n; i++) sk->step[i] = steps[i];
    }
    cx->h->learned++;
    return 1;
}

int sm_cortex_skill_best(sm_cortex *cx, uint32_t seed, uint32_t *out, int max) {
    int i, best = -1, k, n = 0;
    float best_score = 0.0f;
    if (!cx || !cx->h || !cx->h->awake) return 0;
    for (i = 0; i < SM_SKILL_SLOTS; i++) {
        const sm_skill_seq *sk = &cx->skills[i];
        float score;
        if (!sk->alive || sk->n < 2) continue;
        for (k = 0; k < (int)sk->n; k++)
            if (sk->step[k] == seed) break;
        if (k >= (int)sk->n) continue;
        score = sk->reinf / (1.0f + (float)k);
        if (best < 0 || score > best_score) {
            best = i;
            best_score = score;
        }
    }
    if (best < 0) return 0;
    for (k = 0; k < (int)cx->skills[best].n && n < max; k++)
        if (out) out[n++] = cx->skills[best].step[k];
    return n;
}

int sm_cortex_skill_count(const sm_cortex *cx) {
    int i, n = 0;
    if (!cx || !cx->h) return 0;
    for (i = 0; i < SM_SKILL_SLOTS; i++)
        if (cx->skills[i].alive) n++;
    return n;
}

void sm_cortex_skill_stats(const sm_cortex *cx, char *out, size_t cap) {
    int i, n = 0, best = -1;
    float reinf = 0.0f, best_reinf = 0.0f;
    if (!cx || !cx->h || !out) {
        if (out && cap) snprintf(out, cap, "{\"skills\":0,\"reinf\":0}");
        return;
    }
    for (i = 0; i < SM_SKILL_SLOTS; i++) {
        const sm_skill_seq *sk = &cx->skills[i];
        if (!sk->alive) continue;
        n++;
        reinf += sk->reinf;
        if (sk->reinf > best_reinf) {
            best_reinf = sk->reinf;
            best = i;
        }
    }
    snprintf(out, cap,
             "{\"skills\":%d,\"reinf\":%.3f,\"best\":%.3f,\"steps\":%d,\"uses\":%u}",
             n, (double)(n ? reinf / (float)n : 0.0), (double)best_reinf,
             best >= 0 ? (int)cx->skills[best].n : 0,
             best >= 0 ? (unsigned)cx->skills[best].uses : 0u);
}

/* ------------------------------------------------------- the deep stratum
 * What the seed has stopped believing is not destroyed. Each entry keeps the
 * pair it joined, the stage that formed it, the tick it was set down on, what
 * believing it cost, and the coordinates it occupied - so a later thought can
 * land near it, and a deep dig can find it with no trigger at all. */
int sm_cortex_dormant_store(sm_cortex *cx, const sm_dormant_node *n) {
    int i, slot = -1;
    if (!cx || !cx->dormant || !n) return -1;
    for (i = 0; i < SM_CX_DORMANT; i++) {
        sm_dormant_node *d = &cx->dormant[i];
        if (!d->alive) {
            if (slot < 0) slot = i;
            continue;
        }
        if (d->cause == n->cause && d->effect == n->effect) {
            if (d->depth < n->depth) d->depth = n->depth;
            if (d->clarity < n->clarity) d->clarity = n->clarity;
            d->prediction_error = 0.5f * (d->prediction_error + n->prediction_error);
            d->tick = n->tick;
            return i;
        }
    }
    if (slot < 0) {
        /* The stratum is finite and never grows: the oldest entry makes room
         * for the newest, which is what a memory of a finite life does. */
        slot = (int)(cx->h->dormant_archived % SM_CX_DORMANT);
    } else {
        cx->h->dormant_count++;
    }
    cx->dormant[slot] = *n;
    cx->dormant[slot].alive = 1;
    cx->h->dormant_archived++;
    return slot;
}

int sm_cortex_dormant_probe(sm_cortex *cx, const sm_point *p, float radius,
                            sm_dormant_node *out) {
    int i, best = -1;
    float bd = 1e9f;
    if (!cx || !cx->dormant || !p) return -1;
    if (!cx->h->dormant_count) return -1;
    for (i = 0; i < SM_CX_DORMANT; i++) {
        const sm_dormant_node *d = &cx->dormant[i];
        float dist;
        if (!d->alive) continue;
        /* A deeper memory is easier to reach: it lies closer to the surface
         * of what the seed can still feel. */
        dist = sm_dist(p, &d->pos) * (1.0f - 0.30f * d->depth);
        if (dist < bd) {
            bd = dist;
            best = i;
        }
    }
    if (best < 0 || bd > radius) return -1;
    if (out) *out = cx->dormant[best];
    cx->h->dormant_surfaced++;
    return best;
}

int sm_cortex_dormant_dig(sm_cortex *cx, uint32_t salt, sm_dormant_node *out) {
    uint32_t live, pick, i, seen = 0;
    if (!cx || !cx->dormant || !cx->h->dormant_count) return -1;
    live = (uint32_t)cx->h->dormant_count;
    pick = salt % live;
    for (i = 0; i < SM_CX_DORMANT; i++) {
        if (!cx->dormant[i].alive) continue;
        if (seen++ == pick) {
            if (out) *out = cx->dormant[i];
            cx->h->dormant_surfaced++;
            return (int)i;
        }
    }
    return -1;
}

/* How far the nearest dormant memory lies from a point. Telemetry, and the
 * number the recall threshold is read against. */
float sm_cortex_dormant_distance(const sm_cortex *cx, const sm_point *p) {
    int i;
    float bd = 1e9f;
    if (!cx || !cx->dormant || !p || !cx->h->dormant_count) return -1.0f;
    for (i = 0; i < SM_CX_DORMANT; i++) {
        const sm_dormant_node *d = &cx->dormant[i];
        float dist;
        if (!d->alive) continue;
        dist = sm_dist(p, &d->pos) * (1.0f - 0.30f * d->depth);
        if (dist < bd) bd = dist;
    }
    return bd > 1e8f ? -1.0f : bd;
}

int sm_cortex_dormant_count(const sm_cortex *cx) {
    if (!cx || !cx->h) return 0;
    return (int)cx->h->dormant_count;
}

int sm_cortex_dormant_get(const sm_cortex *cx, int i, sm_dormant_node *out) {
    int seen = 0, k;
    if (!cx || !cx->dormant || i < 0) return -1;
    for (k = 0; k < SM_CX_DORMANT; k++) {
        if (!cx->dormant[k].alive) continue;
        if (seen++ == i) {
            if (out) *out = cx->dormant[k];
            return k;
        }
    }
    return -1;
}

int sm_cortex_dormant_touch(sm_cortex *cx, int slot, float valence) {
    sm_dormant_node *d;
    if (!cx || !cx->dormant || slot < 0 || slot >= SM_CX_DORMANT) return -1;
    d = &cx->dormant[slot];
    if (!d->alive) return -1;
    d->valence = valence;
    d->resurfaces++;
    return 0;
}

void sm_cortex_dormant_stats(const sm_cortex *cx, char *out, size_t cap) {
    if (!out || !cap) return;
    if (!cx || !cx->h) {
        snprintf(out, cap, "{\"count\":0,\"archived\":0,\"surfaced\":0}");
        return;
    }
    snprintf(out, cap,
             "{\"count\":%llu,\"archived\":%llu,\"surfaced\":%llu,\"slots\":%d}",
             (unsigned long long)cx->h->dormant_count,
             (unsigned long long)cx->h->dormant_archived,
             (unsigned long long)cx->h->dormant_surfaced, SM_CX_DORMANT);
}
