/* Cortex memory organ: sparse mmap, hashed neuron clusters, sleep pruning. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_cortex.h"
#include "seed_fold.h"
#include "seed_predict.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CX_MAGIC 0x534d4358u /* "SMCX" */
#define CX_VERSION 5u
#define CX_HEADER_BYTES 4096u

/* The v4 layout, kept only so an older cortex can be lifted into v5 without
 * losing a single word. It is never written again. */
#define CX4_VERSION 4u
#define CX4_CLUSTERS 8192u
#define CX4_CLUSTER_OFF CX_HEADER_BYTES
#define CX4_CLUSTER_BYTES (CX4_CLUSTERS * 176u)
#define CX4_SKILL_OFF ((CX4_CLUSTER_OFF + CX4_CLUSTER_BYTES + 7u) & ~(size_t)7u)
#define CX4_SKILL_BYTES (SM_SKILL_SLOTS * sizeof(sm_skill_seq))
#define CX4_DORMANT_OFF ((CX4_SKILL_OFF + CX4_SKILL_BYTES + 4095u) & ~(size_t)4095u)
#define CX4_DORMANT_BYTES (SM_CX_DORMANT * sizeof(sm_dormant_node))
#define CX4_NODE_OFF ((CX4_DORMANT_OFF + CX4_DORMANT_BYTES + 4095u) & ~(size_t)4095u)

/* Clusters are the organ's index, not its memory: one per node neighbourhood.
 * The table is sized from the granted budget (a 10 GB cortex carries 65536 of
 * them) and never evicts a live cluster to make room - a full table recycles
 * the weakest *empty* one instead, and splitting keeps filling them. */
#define CX_CLUSTER_MIN 8192u
#define CX_CLUSTER_MAX 65536u
/* Splitting is a curve, not a constant: a trunk this full starts dividing, and
 * the threshold itself shrinks as the organ fills, so a small cortex keeps fat
 * neighbourhoods and a million-node one buds every ~64 words. The floor stops
 * the index from being consumed by single-word clusters; the ceiling keeps a
 * young cortex from splitting before it has anything to divide. */
#define CX_SPLIT_MAX 256u
#define CX_SPLIT_MIN 48u
/* A trunk that has spread into many neighbourhoods is a concept tree, and its
 * busiest neighbourhood is a concept of its own: the night promotes it to a
 * top-level anchor. The trunk has to be genuinely big first, or a young organ
 * would fragment itself before it had anything to divide. */
#define CX_SPAWN_SUBTREE 1024u   /* words a trunk must hold before it can split */
#define CX_SPAWN_BRANCHES 8u     /* neighbourhoods it must have grown */
#define CX_SPAWN_WORDS 8u        /* words the busiest one must hold */
#define CX_SPAWN_PER_NIGHT 2
/* A self-evolved anchor that never earned a branch or a word is folded back
 * into its nearest neighbour, or dropped once even its strength has faded. */
#define CX_MERGE_PER_NIGHT 2
#define CX_PRUNE_PER_NIGHT 2
#define CX_STAGNANT 0.10f
#define CX_DEAD 0.05f
#define CX_CELLS 64u          /* per axis; 64 x 64 = 4096 children per trunk */
#define CX_NO_PARENT 0xffffffffu
/* A night visits this many slots before it stops; a recall looks this far
 * from its hashed start before settling for fewer ids. Both keep the organ
 * bounded in time no matter how large the table is. */
#define SM_CX_NODE_SEED (1ull << 17) /* 131072 slots: 8 MB of first table */
#define SM_CX_SHARD 512ull        /* nodes per shard: 32 KB, one page run */
#define SM_CX_SHARD_PROBES 16ull  /* shards a single word may spill into */
#define SM_CX_SLEEP_WINDOW (4ull << 20)
#define SM_CX_PICK_WINDOW 65536ull

typedef struct {
    uint64_t hash;
    uint32_t node_count;
    uint32_t parent;      /* trunk slot, or CX_NO_PARENT for a trunk itself */
    float strength;
    sm_point centroid;
    char label[24];
    uint8_t alive;
    uint8_t pad[3];
} sm_cx_cluster;

typedef struct {
    uint64_t hash;
    uint32_t lex;
    uint32_t cluster;
    uint8_t kind;
    uint8_t used;
    float w;
    char text[40];
    uint8_t pad[2];
} sm_cx_node;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t awake;
    uint32_t cluster_count;   /* live clusters, trunks and children */
    uint32_t node_count;
    uint32_t next_node;
    uint32_t cluster_cap;
    uint32_t live_count;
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
    uint64_t splits;             /* sub-clusters grown by splitting */
    uint64_t sleep_cursor;       /* where the next night starts its sweep */
    uint64_t cluster_off;
    uint64_t live_off;
    uint64_t node_off;
    uint64_t node_cap;           /* slots in the current node region */
    uint64_t node_span;          /* node bytes ever laid out, for the budget */
    /* Appended after the v5 fields, so an older cortex reads as zeros here
     * instead of being reinterpreted: no version bump, no migration. */
    uint64_t spawned;            /* anchors promoted out of a dense wedge */
    uint64_t merged;             /* stagnant anchors folded into a neighbour */
    uint64_t pruned_roots;       /* anchors dropped once they were empty */
    uint64_t reshapes;           /* nights that changed the topology */
    /* The predictive core's region, laid out once between the first node
     * region and the ones that follow it. Appended for the same reason: an
     * older file reads zeros here and is given a region on its next open. */
    uint64_t predict_off;
    uint64_t predict_len;
    /* The folded weights: the self-describing half of the organ. Appended for
     * the same reason as the predictor's region, so an older cortex reads
     * zeros and is given one on its next open. */
    uint64_t fold_off;
    uint64_t fold_len;
    /* The study region: a second SeedNet that reads everything that is not
     * dialogue. Chat and the digest gate train the base region only, so raw
     * reading and what the seed can say live in separate weights. Appended
     * like the fields above: an older cortex reads zeros and is given the
     * region on its next open. */
    uint64_t study_off;
    uint64_t study_len;
} sm_cx_header;

struct sm_cortex {
    int fd;
    void *base;
    size_t map_len;
    uint64_t cap_bytes;
    uint64_t max_bytes;
    sm_cx_header *h;
    sm_cx_cluster *clusters;
    uint32_t *live;
    sm_skill_seq *skills;
    sm_dormant_node *dormant;
    sm_cx_node *nodes;
    uint64_t node_cap;
    sm_predict *predict;
    sm_predict *study;
    sm_fold *fold;
    void *old_base;
    size_t old_len;
    char path[512];
};

/* Domain seeds: single labels used to specialise clusters, never sentences. */
static const char *const CX_DOMAINS[] = {"language", "values", "code", "logic",
                                         "facts",    "systems", "world"};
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

/* The skill and dormant strata sit between the cluster index and the nodes.
 * Every offset is a function of the cluster capacity, which is fixed at
 * creation from the granted budget, so the node base never moves: growing the
 * organ only makes the node table bigger at the same address. */
#define CX_SKILL_BYTES (SM_SKILL_SLOTS * sizeof(sm_skill_seq))
#define CX_DORMANT_BYTES (SM_CX_DORMANT * sizeof(sm_dormant_node))
#define CX_SKILL_OFF(h) (((h)->live_off + (uint64_t)(h)->cluster_cap * 4ull + 7ull) & ~7ull)
#define CX_DORMANT_OFF(h) ((CX_SKILL_OFF(h) + CX_SKILL_BYTES + 4095ull) & ~4095ull)
#define CX_NODE_OFF(h) ((CX_DORMANT_OFF(h) + CX_DORMANT_BYTES + 4095ull) & ~4095ull)

/* The cortex scale probe measures the organ, not the predictor, which has a
 * bench of its own; releasing the predictor keeps the two costs apart. */
void sm_cortex_predict_off(sm_cortex *cx) {
    if (!cx) return;
    if (cx->predict) {
        sm_predict_detach(cx->predict);
        cx->predict = NULL;
    }
    if (cx->study) {
        sm_predict_detach(cx->study);
        cx->study = NULL;
    }
    /* Growth rebinds the organ; clearing the regions keeps them detached. */
    if (cx->h) {
        cx->h->predict_off = 0;
        cx->h->predict_len = 0;
        cx->h->study_off = 0;
        cx->h->study_len = 0;
    }
}

static void cx_bind(sm_cortex *cx) {
    cx->h = (sm_cx_header *)cx->base;
    cx->clusters = (sm_cx_cluster *)((char *)cx->base + cx->h->cluster_off);
    cx->live = (uint32_t *)((char *)cx->base + cx->h->live_off);
    cx->skills = (sm_skill_seq *)((char *)cx->base + CX_SKILL_OFF(cx->h));
    cx->dormant = (sm_dormant_node *)((char *)cx->base + CX_DORMANT_OFF(cx->h));
    cx->nodes = (sm_cx_node *)((char *)cx->base + cx->h->node_off);
    cx->node_cap = cx->h->node_cap;
    if (cx->predict) {
        sm_predict_detach(cx->predict);
        cx->predict = NULL;
    }
    if (cx->study) {
        sm_predict_detach(cx->study);
        cx->study = NULL;
    }
    if (cx->h->predict_off && cx->h->predict_len &&
        cx->h->predict_off + cx->h->predict_len <= cx->map_len)
        cx->predict = sm_predict_attach((char *)cx->base + cx->h->predict_off,
                                        (size_t)cx->h->predict_len);
    if (cx->h->study_off && cx->h->study_len &&
        cx->h->study_off + cx->h->study_len <= cx->map_len) {
        /* A newborn study region starts from the same language prior as the
         * base when no separate study prior is named, so both know English
         * at birth and then diverge with what each is trained on. */
        const char *prior = getenv("SEEDMIND_STUDY_PRIOR");
        if (!prior || !*prior) prior = getenv("SEEDMIND_PREDICT_PRIOR");
        cx->study = sm_predict_attach_with_prior((char *)cx->base + cx->h->study_off,
                                                 (size_t)cx->h->study_len, prior);
    }
    if (cx->h->fold_off && cx->h->fold_len &&
        cx->h->fold_off + cx->h->fold_len <= cx->map_len)
        cx->fold = sm_fold_attach((char *)cx->base + cx->h->fold_off,
                                  (size_t)cx->h->fold_len, cx->h->seed);
}

/* Size the index from the budget: one cluster per 128 KB granted, between
 * 8192 and 65536. The node table takes everything else. */
static void cx_layout(sm_cx_header *h, uint64_t max_bytes) {
    uint64_t cc = max_bytes / (128ull * 1024ull);
    if (cc < CX_CLUSTER_MIN) cc = CX_CLUSTER_MIN;
    if (cc > CX_CLUSTER_MAX) cc = CX_CLUSTER_MAX;
    h->cluster_cap = (uint32_t)cc;
    h->cluster_off = CX_HEADER_BYTES;
    h->live_off = (h->cluster_off + (uint64_t)cc * sizeof(sm_cx_cluster) + 7ull) & ~7ull;
    h->node_off = CX_NODE_OFF(h);
    {
        uint64_t room = max_bytes > h->node_off ? max_bytes - h->node_off : 0;
        uint64_t cap = room / sizeof(sm_cx_node);
        /* Start dense and double: a small cortex writes small, contiguous
         * pages, and the table only grows when the words actually need it. */
        if (cap > SM_CX_NODE_SEED) cap = SM_CX_NODE_SEED;
        h->node_cap = cap;
        h->node_span = cap * sizeof(sm_cx_node);
    }
    /* The predictive core sits between the first node region and every later
     * one, so its address never moves as the organ grows. It is sparse until
     * learned into: a 10 GB cortex pays for the pages it uses, not the grant. */
    h->predict_off = (h->node_off + h->node_span + 4095ull) & ~4095ull;
    h->predict_len = sm_predict_bytes(max_bytes);
    /* The folded table follows the predictor, for the same reason: its
     * address is fixed at layout time so it never moves as words arrive. */
    h->fold_off = (h->predict_off + h->predict_len + 4095ull) & ~4095ull;
    h->fold_len = sm_fold_bytes(max_bytes);
    /* One model reads and speaks. There is no second study region: raw
     * reading trains the same weights that answer, so nothing is learned
     * twice and nothing is withheld from the mouth. */
    h->study_off = 0;
    h->study_len = 0;
    h->node_span = (h->fold_off + h->fold_len) - h->node_off;
}

/* The smallest map that carries the index and a working node table. The
 * cluster table is sized from the budget, so on a big grant this is larger
 * than SM_CX_MIN_BYTES: mapping less would put the nodes outside the map. */
static uint64_t cx_initial_bytes(uint64_t max_bytes) {
    sm_cx_header probe;
    uint64_t want;
    memset(&probe, 0, sizeof(probe));
    cx_layout(&probe, max_bytes);
    want = probe.node_off + probe.node_span + (4ull << 20);
    if (want < SM_CX_MIN_BYTES) want = SM_CX_MIN_BYTES;
    if (want > max_bytes) want = max_bytes;
    return want;
}

static int cx_map(sm_cortex *cx, uint64_t bytes) {
    void *base;
    if (bytes > cx->max_bytes) bytes = cx->max_bytes;
    /* The predictors live inside the map: let go of them while the map is
     * still valid, or their final flush writes into an address that is gone. */
    if (cx->predict) {
        sm_predict_detach(cx->predict);
        cx->predict = NULL;
    }
    if (cx->study) {
        sm_predict_detach(cx->study);
        cx->study = NULL;
    }
    if (!sm_sidecar_mode() && ftruncate(cx->fd, (off_t)bytes) != 0) return -1;
    base = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE,
                sm_sidecar_mode() ? MAP_PRIVATE : MAP_SHARED, cx->fd, 0);
    if (base == MAP_FAILED) return -1;
    if (cx->base) munmap(cx->base, cx->map_len);
    cx->base = base;
    cx->map_len = (size_t)bytes;
    cx->cap_bytes = bytes;
    cx_bind(cx);
    return 0;
}

static void cx_init(sm_cortex *cx, uint64_t seed) {
    memset(cx->h, 0, CX_HEADER_BYTES);
    cx->h->magic = CX_MAGIC;
    cx->h->version = CX_VERSION;
    cx->h->seed = seed;
    cx->h->hash_seed = cx_mix(seed ^ 0x9e3779b97f4a7c15ull);
    cx->h->max_bytes = cx->max_bytes;
    cx_layout(cx->h, cx->max_bytes);
    cx->h->cap_bytes = cx->cap_bytes;
    cx_bind(cx);
}

static int cx_cluster_get(sm_cortex *cx, const char *label, int create, uint32_t parent);
static int cx_node_insert(sm_cortex *cx, int cluster, uint32_t lex, uint64_t hash,
                          const char *text);

/* ------------------------------------------------------------ migration
 * A v4 cortex kept its clusters in a fixed 8192-slot table at a fixed offset.
 * The words, the nodes and the beliefs are what matter, so they are carried
 * across into a v5 organ by hash, never by offset: every live cluster is
 * recreated by label and every used node is reinserted under it. */
/* The v4 header, read through its own shape: v5 added fields in the middle,
 * so the old one is never reinterpreted as the new one. */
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
    uint64_t dormant_archived;
    uint64_t dormant_surfaced;
} cx4_header;

typedef struct {
    uint64_t hash;
    uint32_t node_count;
    float strength;
    sm_point centroid;
    char label[24];
    uint8_t alive;
    uint8_t pad[3];
} cx4_cluster;

typedef struct {
    uint64_t hash;
    uint32_t lex;
    uint16_t cluster;
    uint8_t kind;
    uint8_t used;
    float w;
    char text[40];
} cx4_node;

static int cx_migrate_v4(int oldfd, uint64_t old_len, const char *path, uint64_t seed,
                         uint64_t max_bytes) {
    char tmp[520];
    cx4_cluster *oc;
    cx4_node *on;
    cx4_header *oh;
    sm_cortex nw;
    int slot_map[CX4_CLUSTERS];
    uint64_t i, old_cap;
    int t, rc = -1;

    snprintf(tmp, sizeof(tmp), "%.500s.v5", path);
    if (old_len < CX4_NODE_OFF + sizeof(cx4_node)) return -1;
    {
        void *ob = mmap(NULL, (size_t)old_len, PROT_READ, MAP_SHARED, oldfd, 0);
        if (ob == MAP_FAILED) return -1;
        oh = (cx4_header *)ob;
        oc = (cx4_cluster *)((char *)ob + CX4_CLUSTER_OFF);
        on = (cx4_node *)((char *)ob + CX4_NODE_OFF);
        old_cap = (old_len - CX4_NODE_OFF) / sizeof(cx4_node);

        memset(&nw, 0, sizeof(nw));
        nw.fd = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (nw.fd >= 0) {
            nw.max_bytes = max_bytes;
            snprintf(nw.path, sizeof(nw.path), "%.500s", tmp);
            if (cx_map(&nw, cx_initial_bytes(max_bytes)) == 0) {
                cx_init(&nw, seed ? seed : oh->seed);
                nw.h->awake = oh->awake;
                nw.h->learned = oh->learned;
                nw.h->pruned = oh->pruned;
                nw.h->sleeps = oh->sleeps;
                nw.h->tick = oh->tick;
                nw.h->hash_seed = oh->hash_seed;
                nw.h->dormant_count = oh->dormant_count;
                nw.h->dormant_archived = oh->dormant_archived;
                nw.h->dormant_surfaced = oh->dormant_surfaced;
                for (t = 0; t < (int)CX4_CLUSTERS; t++) slot_map[t] = -1;
                for (i = 0; i < CX4_CLUSTERS; i++) {
                    int s;
                    if (!oc[i].alive || !oc[i].label[0]) continue;
                    s = cx_cluster_get(&nw, oc[i].label, 1, CX_NO_PARENT);
                    if (s < 0) continue;
                    slot_map[i] = s;
                    nw.clusters[s].strength = oc[i].strength;
                    nw.clusters[s].centroid = oc[i].centroid;
                    nw.clusters[s].node_count = 0;
                }
                for (i = 0; i < old_cap; i++) {
                    int s;
                    if (!on[i].used) continue;
                    s = slot_map[on[i].cluster];
                    if (s < 0) continue;
                    if (cx_node_insert(&nw, s, on[i].lex, on[i].hash, on[i].text) >= 0)
                        nw.clusters[s].node_count++;
                }
                /* The deep stratum and the habits come across verbatim. */
                memcpy(nw.dormant, (char *)ob + CX4_DORMANT_OFF, CX4_DORMANT_BYTES);
                memcpy(nw.skills, (char *)ob + CX4_SKILL_OFF, CX4_SKILL_BYTES);
                msync(nw.base, nw.map_len, MS_SYNC);
                rc = 0;
            }
            if (nw.base) munmap(nw.base, nw.map_len);
            close(nw.fd);
        }
        munmap(ob, (size_t)old_len);
    }
    if (rc == 0) {
        if (rename(tmp, path) != 0) {
            unlink(tmp);
            return -1;
        }
    } else {
        unlink(tmp);
    }
    return rc;
}

sm_cortex *sm_cortex_open(const char *path, uint64_t seed, uint64_t max_bytes, int create) {
    sm_cortex *cx;
    struct stat st;
    int fresh = 0;
    int side = sm_sidecar_mode();

    if (!create && stat(path, &st) != 0) return NULL;
    if (max_bytes < SM_CX_MIN_BUDGET) max_bytes = SM_CX_MIN_BUDGET;
    cx = (sm_cortex *)calloc(1, sizeof(*cx));
    if (!cx) return NULL;
    if (side) cx->fd = open(path, O_RDONLY, 0644);
    else cx->fd = open(path, create ? (O_RDWR | O_CREAT) : O_RDWR, 0644);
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
    if ((uint64_t)st.st_size >= CX_HEADER_BYTES) {
        sm_cx_header probe;
        ssize_t got = pread(cx->fd, &probe, sizeof(probe), 0);
        if (got == (ssize_t)sizeof(probe) && probe.magic == CX_MAGIC &&
            probe.version == CX4_VERSION) {
            if (side) {
                close(cx->fd);
                free(cx);
                return NULL;
            }
            if (cx_migrate_v4(cx->fd, (uint64_t)st.st_size, path, seed, max_bytes) != 0) {
                close(cx->fd);
                free(cx);
                return NULL;
            }
            close(cx->fd);
            cx->fd = open(path, O_RDWR, 0644);
            if (cx->fd < 0 || fstat(cx->fd, &st) != 0) {
                if (cx->fd >= 0) close(cx->fd);
                free(cx);
                return NULL;
            }
        }
    }
    {
        uint64_t want;
        int usable = 0;
        if ((uint64_t)st.st_size >= CX_HEADER_BYTES + 4096ull) {
            sm_cx_header probe;
            ssize_t got = pread(cx->fd, &probe, sizeof(probe), 0);
            usable = got == (ssize_t)sizeof(probe) && probe.magic == CX_MAGIC &&
                     probe.version == CX_VERSION;
        }
        if (!usable) {
            if (side) {
                close(cx->fd);
                free(cx);
                return NULL;
            }
            /* A blank or foreign file: start a new organ. The whole grant is
             * mapped at once - sparse, so it costs nothing until written -
             * and the node modulus never changes again. */
            if (ftruncate(cx->fd, 0) != 0) {
                close(cx->fd);
                free(cx);
                return NULL;
            }
            want = cx_initial_bytes(max_bytes);
            fresh = 1;
        } else {
            want = (uint64_t)st.st_size;
        }
        if (cx_map(cx, want) != 0) {
            uint64_t fallback = fresh ? cx_initial_bytes(max_bytes) : (uint64_t)st.st_size;
            if (fallback == want || cx_map(cx, fallback) != 0) {
                close(cx->fd);
                free(cx);
                return NULL;
            }
        }
    }
    if (side) {
        /* Read-only sidecar: the existing header and model are used as they
         * are. No migration, no trimming, no write to the shared files. */
        return cx;
    }
    if (fresh) {
        cx_init(cx, seed);
    } else {
        uint64_t need;
        cx->h->max_bytes = max_bytes;
        /* A file written before the predictive core existed gets its region
         * now, between the first node region and the ones that follow it. */
        if ((!cx->h->predict_off || !cx->h->predict_len) && cx->h->node_off) {
            uint64_t off = (cx->h->node_off + cx->h->node_span + 4095ull) & ~4095ull;
            uint64_t len = sm_predict_bytes(max_bytes);
            if (off + len <= max_bytes) {
                cx->h->predict_off = off;
                cx->h->predict_len = len;
                cx->h->node_span = (off - cx->h->node_off) + len;
                if (off + len > (uint64_t)st.st_size) {
                    uint64_t want2 = off + len + (1ull << 20);
                    if (want2 > max_bytes) want2 = off + len;
                    if (ftruncate(cx->fd, (off_t)want2) == 0 && cx_map(cx, want2) == 0)
                        cx_bind(cx);
                } else {
                    cx_bind(cx);
                }
            }
        }
        /* The folded table is placed the same way: a cortex written before it
         * existed gets the region on its next open, after the predictor. */
        if ((!cx->h->fold_off || !cx->h->fold_len) && cx->h->node_off) {
            uint64_t base = cx->h->predict_off && cx->h->predict_len
                                ? cx->h->predict_off + cx->h->predict_len
                                : cx->h->node_off + cx->h->node_cap * sizeof(sm_cx_node);
            uint64_t off = (base + 4095ull) & ~4095ull;
            uint64_t len = sm_fold_bytes(max_bytes);
            if (off + len <= max_bytes) {
                cx->h->fold_off = off;
                cx->h->fold_len = len;
                if (off + len > cx->h->node_off + cx->h->node_span)
                    cx->h->node_span = (off - cx->h->node_off) + len;
                if (off + len > (uint64_t)st.st_size) {
                    uint64_t want2 = off + len + (1ull << 20);
                    if (want2 > max_bytes) want2 = off + len;
                    if (ftruncate(cx->fd, (off_t)want2) == 0 && cx_map(cx, want2) == 0)
                        cx_bind(cx);
                } else {
                    cx_bind(cx);
                }
            }
        }
        /* The study region is placed after the folded table on the same rule:
         * a cortex from before the split gets one on its next open. It goes
         * after the current node region too, because growth may have laid
         * nodes past the folded table in the meantime. */
        if ((!cx->h->study_off || !cx->h->study_len) && cx->h->node_off) {
            uint64_t end = cx->h->node_off + cx->h->node_cap * sizeof(sm_cx_node);
            uint64_t off, len = sm_predict_study_bytes(max_bytes);
            if (cx->h->predict_off && end < cx->h->predict_off + cx->h->predict_len)
                end = cx->h->predict_off + cx->h->predict_len;
            if (cx->h->fold_off && end < cx->h->fold_off + cx->h->fold_len)
                end = cx->h->fold_off + cx->h->fold_len;
            if (end < cx->h->node_off + cx->h->node_span)
                end = cx->h->node_off + cx->h->node_span;
            off = (end + 4095ull) & ~4095ull;
            if (off + len <= max_bytes) {
                cx->h->study_off = off;
                cx->h->study_len = len;
                if (off + len > cx->h->node_off + cx->h->node_span)
                    cx->h->node_span = (off - cx->h->node_off) + len;
                if (off + len > (uint64_t)st.st_size) {
                    uint64_t want2 = off + len + (1ull << 20);
                    if (want2 > max_bytes) want2 = off + len;
                    if (ftruncate(cx->fd, (off_t)want2) == 0 && cx_map(cx, want2) == 0)
                        cx_bind(cx);
                } else {
                    cx_bind(cx);
                }
            }
        }
        /* A file written by a build that reserved the whole grant is trimmed
         * back to the regions that actually hold its words and its model. */
        need = cx->h->node_off + cx->h->node_cap * sizeof(sm_cx_node);
        if (cx->h->predict_off &&
            need < cx->h->predict_off + cx->h->predict_len)
            need = cx->h->predict_off + cx->h->predict_len;
        if (cx->h->fold_off && need < cx->h->fold_off + cx->h->fold_len)
            need = cx->h->fold_off + cx->h->fold_len;
        if (cx->h->study_off && need < cx->h->study_off + cx->h->study_len)
            need = cx->h->study_off + cx->h->study_len;
        if (need > CX_HEADER_BYTES && need < (uint64_t)st.st_size) {
            if (ftruncate(cx->fd, (off_t)need) == 0 && cx_map(cx, need) == 0)
                cx_bind(cx);
        } else if (cx->h->cap_bytes > cx->map_len) {
            cx->h->cap_bytes = cx->map_len;
        }
    }
    return cx;
}

void sm_cortex_close(sm_cortex *cx) {
    if (!cx) return;
    if (cx->predict) {
        sm_predict_detach(cx->predict);
        cx->predict = NULL;
    }
    if (cx->study) {
        sm_predict_detach(cx->study);
        cx->study = NULL;
    }
    if (cx->base) {
        if (!sm_sidecar_mode()) msync(cx->base, cx->map_len, MS_SYNC);
        munmap(cx->base, cx->map_len);
    }
    if (cx->fd >= 0) close(cx->fd);
    free(cx);
}

int sm_cortex_save(sm_cortex *cx) {
    if (!cx || !cx->base) return -1;
    if (!sm_sidecar_mode()) msync(cx->base, cx->map_len, MS_SYNC);
    return 0;
}

int sm_cortex_awake(const sm_cortex *cx) { return cx && cx->h && cx->h->awake ? 1 : 0; }

static int cx_cluster_slot(const sm_cortex *cx, uint64_t hash) {
    uint64_t cap = cx->h->cluster_cap;
    uint64_t home = cx_mix(hash ^ cx->h->hash_seed) % cap;
    uint64_t i;
    for (i = 0; i < cap; i++) {
        uint64_t s = (home + i) % cap;
        if (!cx->clusters[s].alive || cx->clusters[s].hash == hash) return (int)s;
    }
    return -1;
}

/* When every slot is taken the organ does not drop a live neighbourhood to
 * make room: it recycles the weakest *empty* one, and if there is none it
 * simply declines to index more, which the caller reads as a full index. */
static int cx_cluster_evict(sm_cortex *cx) {
    uint64_t i, best = 0;
    uint64_t cap = cx->h->cluster_cap;
    int found = 0;
    for (i = 0; i < cap; i++) {
        if (cx->clusters[i].alive) continue;
        if (!found || cx->clusters[i].node_count < cx->clusters[best].node_count) best = i;
        found = 1;
    }
    if (!found) return -1;
    memset(&cx->clusters[best], 0, sizeof(cx->clusters[best]));
    cx->h->cluster_evictions++;
    return (int)best;
}

static int cx_cluster_get(sm_cortex *cx, const char *label, int create, uint32_t parent) {
    uint64_t hash = sm_hash64(label, strlen(label));
    int slot = cx_cluster_slot(cx, hash);
    sm_cx_cluster *c;
    if (slot < 0 && create) slot = cx_cluster_evict(cx);
    if (slot < 0) return -1;
    c = &cx->clusters[slot];
    if (c->alive) {
        if (parent != CX_NO_PARENT && c->parent == CX_NO_PARENT) c->parent = parent;
        return slot;
    }
    if (!create) return -1;
    memset(c, 0, sizeof(*c));
    c->alive = 1;
    c->hash = hash;
    c->parent = parent;
    c->strength = 0.15f;
    snprintf(c->label, sizeof(c->label), "%s", label);
    sm_point_from_hash(hash, &c->centroid);
    cx->h->cluster_count++;
    if (cx->h->live_count < cx->h->cluster_cap) cx->live[cx->h->live_count++] = (uint32_t)slot;
    if (parent != CX_NO_PARENT) cx->h->splits++;
    return slot;
}

int sm_cortex_activate(sm_cortex *cx) {
    int i;
    if (!cx) return -1;
    if (cx->h->awake) return 0;
    cx->h->awake = 1;
    for (i = 0; i < CX_NDOMAINS; i++) cx_cluster_get(cx, CX_DOMAINS[i], 1, CX_NO_PARENT);
    return 0;
}

/* How full a trunk may get before it buds. The threshold follows the organ's
 * own density: an empty cortex waits 256 words, a million-node one buds every
 * ~48. When the cluster index is nearly exhausted the threshold is raised
 * again, because a full index cannot hold the neighbourhoods that splitting
 * would create and would evict live ones to make room. */
static uint32_t cx_split_at(const sm_cortex *cx) {
    double nodes = (double)cx->h->node_count;
    double t = (double)CX_SPLIT_MAX * 4096.0 / (4096.0 + nodes);
    uint32_t split_at;
    if (t < (double)CX_SPLIT_MIN) t = (double)CX_SPLIT_MIN;
    split_at = (uint32_t)t;
    if (cx->h->live_count > (cx->h->cluster_cap * 4u) / 5u) split_at *= 4u;
    if (split_at > CX_SPLIT_MAX * 4u) split_at = CX_SPLIT_MAX * 4u;
    return split_at;
}

/* Once a trunk reaches the split threshold it starts dividing: the next word
 * is filed in a child neighbourhood keyed by its own coordinates, so a domain
 * that keeps learning grows thousands of sub-clusters instead of one hot
 * bucket. The child keeps the trunk as its parent, which is how the
 * sub-cluster count is read back per trunk. */
static int cx_cluster_for(sm_cortex *cx, int trunk, const char *text) {
    sm_cx_cluster *t;
    uint64_t h;
    uint32_t cell;
    char label[32];
    int child;
    if (trunk < 0) return -1;
    t = &cx->clusters[trunk];
    if (t->node_count < cx_split_at(cx)) return trunk;
    h = sm_hash64(text, strlen(text));
    cell = (uint32_t)(cx_mix(h ^ 0x51ed270b1u) % (CX_CELLS * CX_CELLS));
    snprintf(label, sizeof(label), "%.12s#%u", t->label, cell);
    child = cx_cluster_get(cx, label, 1, (uint32_t)trunk);
    return child < 0 ? trunk : child;
}

/* Growth lays a new, larger node region after the current one and rehashes
 * into it. Regions never overlap, so nothing is read after it has been
 * overwritten; the old region's blocks are punched back to holes, which is
 * what keeps the disk cost proportional to the words actually held. */
static int cx_grow_nodes(sm_cortex *cx) {
    uint64_t old_off = cx->h->node_off, old_cap = cx->h->node_cap;
    uint64_t new_cap = old_cap ? old_cap * 2 : SM_CX_NODE_SEED;
    uint64_t new_off, want, i;
    sm_cx_node *old_nodes = cx->nodes;

    new_off = (old_off + old_cap * sizeof(sm_cx_node) + 4095ull) & ~4095ull;
    /* The predictor and the folded table are fixed islands: a new node
     * region steps over both instead of being laid on top of them. */
    if (cx->h->predict_off && new_off <= cx->h->predict_off &&
        new_off + new_cap * sizeof(sm_cx_node) > cx->h->predict_off)
        new_off = (cx->h->predict_off + cx->h->predict_len + 4095ull) & ~4095ull;
    if (cx->h->fold_off && new_off <= cx->h->fold_off &&
        new_off + new_cap * sizeof(sm_cx_node) > cx->h->fold_off)
        new_off = (cx->h->fold_off + cx->h->fold_len + 4095ull) & ~4095ull;
    if (cx->h->study_off && new_off <= cx->h->study_off &&
        new_off + new_cap * sizeof(sm_cx_node) > cx->h->study_off)
        new_off = (cx->h->study_off + cx->h->study_len + 4095ull) & ~4095ull;
    if (new_off + new_cap * sizeof(sm_cx_node) > cx->max_bytes) {
        uint64_t room = cx->max_bytes > new_off ? cx->max_bytes - new_off : 0;
        new_cap = room / sizeof(sm_cx_node);
        if (new_cap <= old_cap) return -1;
    }
    want = new_off + new_cap * sizeof(sm_cx_node);
    if (want > cx->max_bytes) return -1;
    {
        /* Map the larger view while the old one stays live: the rehash reads
         * the old region and writes the new one, which never overlap. */
        void *old_base = cx->base;
        size_t old_len = cx->map_len;
        void *nb;
        if (ftruncate(cx->fd, (off_t)want) != 0) return -1;
        nb = mmap(NULL, (size_t)want, PROT_READ | PROT_WRITE, MAP_SHARED, cx->fd, 0);
        if (nb == MAP_FAILED) return -1;
        cx->h->node_off = new_off;
        cx->h->node_cap = new_cap;
        cx->h->node_span += new_cap * sizeof(sm_cx_node);
        cx->h->cap_bytes = want;
        cx->base = nb;
        cx->map_len = (size_t)want;
        cx->cap_bytes = want;
        cx_bind(cx);
        cx->node_cap = new_cap;
        cx->old_base = old_base;
        cx->old_len = old_len;
    }
    for (i = 0; i < old_cap; i++) {
        sm_cx_node e;
        uint64_t shards, shard, k, j;
        if (!old_nodes[i].used) continue;
        e = old_nodes[i];
        shards = new_cap / SM_CX_SHARD;
        shard = cx_mix(e.hash ^ ((uint64_t)e.cluster * 0x9e3779b97f4a7c15ull)) % shards;
        for (k = 0; k < SM_CX_SHARD_PROBES && k < shards; k++) {
            uint64_t base = ((shard + k) % shards) * SM_CX_SHARD;
            int placed = 0;
            for (j = 0; j < SM_CX_SHARD; j++) {
                if (cx->nodes[base + j].used) continue;
                cx->nodes[base + j] = e;
                placed = 1;
                break;
            }
            if (placed) break;
        }
    }
    if (cx->old_base) {
        munmap(cx->old_base, cx->old_len);
        cx->old_base = NULL;
        cx->old_len = 0;
    }
#ifdef __linux__
    if (old_off && old_cap) {
        /* Give the old blocks back: the file keeps its size, the disk does not. */
        (void)fallocate(cx->fd, 0x03 /* PUNCH_HOLE|KEEP_SIZE */, (off_t)old_off,
                        (off_t)(old_cap * sizeof(sm_cx_node)));
    }
#endif
    return 0;
}

/* Nodes are filed in shards: the hash picks one 32 KB shard and the probe
 * stays inside it before moving on. A write therefore lands next to the
 * words it belongs with instead of scattering a fresh page across a 10 GB
 * sparse map, which is the difference between megabytes and gigabytes of
 * page traffic per million words. Returns 1 for a new word, 0 when the word
 * was already there and only its weight grew, -1 when the table is full. */
static int cx_node_insert(sm_cortex *cx, int cluster, uint32_t lex, uint64_t hash,
                          const char *text) {
    uint64_t shards, shard, k, i;
    sm_cx_node *n;
    if (cx->node_cap < SM_CX_SHARD) return -1;
    if ((double)cx->h->node_count > 0.75 * (double)cx->node_cap) {
        if (cx_grow_nodes(cx) != 0) return -1;
    }
    shards = cx->node_cap / SM_CX_SHARD;
    shard = cx_mix(hash ^ ((uint64_t)cluster * 0x9e3779b97f4a7c15ull)) % shards;
    for (k = 0; k < SM_CX_SHARD_PROBES && k < shards; k++) {
        uint64_t base = ((shard + k) % shards) * SM_CX_SHARD;
        for (i = 0; i < SM_CX_SHARD; i++) {
            n = &cx->nodes[base + i];
            if (!n->used) {
                n->used = 1;
                n->hash = hash;
                n->lex = lex;
                n->cluster = (uint32_t)cluster;
                n->kind = 0;
                n->w = 0.55f;
                snprintf(n->text, sizeof(n->text), "%s", text);
                cx->h->next_node++;
                cx->h->node_count++;
                return 1;
            }
            if (n->hash == hash && n->cluster == (uint32_t)cluster) {
                n->w += 0.05f;
                if (n->w > 1.5f) n->w = 1.5f;
                if (lex) n->lex = lex;
                return 0;
            }
        }
    }
    return -1;
}

int sm_cortex_learn(sm_cortex *cx, const char *text, const int *ids, int n) {
    return sm_cortex_learn_as(cx, text, ids, n, NULL, 1);
}

/* `domain` names the trunk the passage is filed under. It is used when the
 * caller knows the shape of the text better than the word list does: a tutor
 * exchange is a dialogue whether or not it happens to use dialogue words.
 * A trunk that does not exist yet is grown on demand, so the map keeps the
 * shape of what the seed actually lives through.
 *
 * `weight` is how much more this passage counts than an ordinary read. A
 * conversation the seed took part in is worth several pages it merely
 * skimmed, which is how a few greetings teach it to greet. */
static int cx_learn_into(sm_cortex *cx, const char *text, const int *ids, int n,
                         const char *domain, sm_predict *target, int weight) {
    char w[64];
    size_t k = 0;
    const char *p;
    int trunk, cluster;
    uint32_t learned = 0, fresh = 0;
    if (!cx || !cx->h->awake) return 0;
    if (!text) text = "";
    trunk = cx_cluster_get(cx, (domain && *domain) ? domain : cx_classify(text),
                           1, CX_NO_PARENT);
    if (trunk < 0) return 0;
    cluster = cx_cluster_for(cx, trunk, text);
    p = text;
    for (;;) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '_') {
            if (k + 1 < sizeof(w)) w[k++] = (char)tolower(c);
        } else {
            w[k] = '\0';
            if (k >= 3) {
                uint64_t h = sm_hash64(w, k);
                int r = cx_node_insert(cx, cluster, 0, h, w);
                if (r >= 0) learned++;
                if (r > 0) fresh++;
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
            int r;
            snprintf(tag, sizeof(tag), "lex:%d", ids[i]);
            r = cx_node_insert(cx, cluster, (uint32_t)ids[i], sm_hash64(tag, strlen(tag)), tag);
            if (r >= 0) learned++;
            if (r > 0) fresh++;
        }
    }
    /* The same passage trains one predictive region: the speaking region for
     * dialogue or a digested concept, the study region for anything merely
     * read. The caller chose `target`; a missing study region falls back to
     * the base so a seed without the second region still learns. */
    if (target) {
        /* No built-in nursery lines and no rehearsed greeting: the seed
         * starts empty and learns only from what it actually meets. */
        sm_predict_learn_weighted(target, text, weight);
    }
    /* The folded weights read the same passage: relations the cues state
     * become meaning-bearing units. Only the units this passage touches are
     * written, so the fold grows in proportion to what was learned. */
    if (cx->fold && text && *text) sm_fold_learn_text(cx->fold, text);
    cx->h->learned += learned;
    cx->h->tick++;
    if (learned) {
        sm_cx_cluster *c = &cx->clusters[cluster];
        c->strength += 0.004f * (float)learned;
        if (c->strength > 1.5f) c->strength = 1.5f;
        /* Only words that were not already here are counted: the count has to
         * fall back to zero when a night releases the last of them, or a
         * cluster that has been emptied would still look occupied. */
        c->node_count += fresh;
    }
    return (int)learned;
}

/* Two knows, one gate:
 *   - dialogue trains the base/speaking region;
 *   - everything read without a conversation trains the study region;
 *   - a digested concept (short line written by the gate) trains the base
 *     region, filed under the "concepts" trunk.
 * Once the seed can talk, ordinary reading is flagged `speak` by the caller:
 * a language organ that speaks has to read too, or it only ever knows the
 * question-and-answer pairs it was drilled on. The reading then goes to the
 * speaking region itself rather than to the silent study mirror, so every
 * second of reading buys speech instead of being paid for twice. */
int sm_cortex_speak_reading = 1;

int sm_cortex_learn_as(sm_cortex *cx, const char *text, const int *ids, int n,
                       const char *domain, int weight) {
    if (!cx || !cx->h || !cx->predict) return 0;
    /* One mind, one mouth: dialogue, reading and lessons all train the same
     * weights that speak. There is no separate study mirror. */
    return cx_learn_into(cx, text, ids, n, domain, cx->predict, weight);
}

int sm_cortex_digest_learn(sm_cortex *cx, const char *text, int weight) {
    if (!cx || !cx->h) return 0;
    return cx_learn_into(cx, text, NULL, 0, "concepts", cx->predict, weight);
}

int sm_cortex_batch_learn(sm_cortex *cx, const char *const *texts,
                          const int *weights, int n, int epochs) {
    int got;
    if (!cx || !cx->h || !cx->predict || !texts || n <= 0) return 0;
    got = sm_predict_batch_learn(cx->predict, texts, weights, n, epochs);
    if (got > 0) cx->h->tick++;
    return got;
}

uint64_t sm_cortex_predict_tokens(const sm_cortex *cx) {
    return (cx && cx->predict) ? sm_predict_tokens(cx->predict) : 0;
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
    live = cx->h->node_off + ((uint64_t)cx->h->next_node + 1) * sizeof(sm_cx_node);
    if (live > cx->map_len) live = cx->map_len;
    want = bytes && bytes < live ? bytes : live;
    want = (want + (uint64_t)page - 1) & ~((uint64_t)page - 1);
    if (want > cx->map_len) want = cx->map_len;
    if (madvise(cx->base, (size_t)want, MADV_WILLNEED) != 0) return 0;
    return want;
}

/* A night sweeps the whole mapped table once: weights fade, nodes that have
 * faded out are released, and the cluster they lived in loses the count. The
 * live index is compacted at the same time, so empty sub-clusters leave the
 * pick rotation without ever costing a full-table scan. */
int sm_cortex_sleep(sm_cortex *cx) {
    uint64_t i, cap, span, start, budget;
    uint32_t pruned = 0, live_n = 0;
    if (!cx || !cx->h->awake) return 0;
    cap = cx->node_cap;
    /* A night sweeps a bounded window and remembers where it stopped, so a
     * multi-GB table is visited in passes instead of being dragged into RAM
     * whole. Every slot is reached within a few nights. */
    span = cap;
    budget = SM_CX_SLEEP_WINDOW;
    if (budget > span) budget = span;
    start = span ? cx->h->sleep_cursor % span : 0;
    for (i = 0; i < budget; i++) {
        uint64_t k = (start + i) % span;
        sm_cx_node *n = &cx->nodes[k];
        if (!n->used) continue;
        n->w *= 0.982f;
        if (n->w < 0.05f) {
            uint32_t c = n->cluster;
            n->used = 0;
            pruned++;
            cx->h->node_count--;
            if (c < cx->h->cluster_cap && cx->clusters[c].alive &&
                cx->clusters[c].node_count)
                cx->clusters[c].node_count--;
            continue;
        }
    }
    cx->h->sleep_cursor = span ? (start + budget) % span : 0;
    for (i = 0; i < cx->h->live_count; i++) {
        uint32_t s = cx->live[i];
        sm_cx_cluster *cl;
        if (s >= cx->h->cluster_cap) continue;
        cl = &cx->clusters[s];
        if (!cl->alive) continue;
        cl->strength *= 0.985f;
        if (cl->node_count == 0 && cl->parent != CX_NO_PARENT) {
            cl->alive = 0;
            cx->h->cluster_count--;
            continue;
        }
        cx->live[live_n++] = s;
    }
    cx->h->live_count = live_n;
    /* The night also tends the folded weights: the ones that keep earning
     * their place harden, the ones that never did are set down. */
    if (cx->fold) {
        uint32_t hardened = 0;
        pruned += (uint32_t)sm_fold_prune(cx->fold, cx->h->sleeps, 3, &hardened);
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
    if (!cx || !cx->h->awake || cx->h->live_count == 0) return 0;
    start = cx_mix(cx->h->hash_seed ^ ((uint64_t)salt * 0x9e3779b97f4a7c15ull)) % cx->h->live_count;
    for (i = 0; i < cx->h->live_count; i++) {
        uint32_t s = cx->live[(start + i) % cx->h->live_count];
        const sm_cx_cluster *c;
        uint64_t j, off;
        if (s >= cx->h->cluster_cap) continue;
        c = &cx->clusters[s];
        if (!c->alive || c->node_count == 0) continue;
        if (label && cap) snprintf(label, cap, "%s", c->label);
        {
            uint64_t shards = cx->node_cap / SM_CX_SHARD;
            if (shards == 0) return 0;
            off = (cx_mix(cx->h->hash_seed ^ ((uint64_t)salt * 0x2545f4914f6cdd1dull)) % shards) *
                  SM_CX_SHARD;
        }
        for (j = 0; j < SM_CX_PICK_WINDOW && j < SM_CX_SHARD && got < max_ids; j++) {
            const sm_cx_node *n = &cx->nodes[off + j];
            if (!n->used || n->cluster != s || n->lex == 0) continue;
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

/* The innate anchors, in the order they are specialised. A seed is born with
 * these seven and never loses them; everything else it promotes itself. */
static const char *const CX_TRUNKS[CX_NDOMAINS] = {"language", "values", "code", "logic",
                                                   "facts",    "systems", "world"};
#define CX_NTRUNKS ((int)(sizeof(CX_TRUNKS) / sizeof(CX_TRUNKS[0])))

/* ------------------------------------------------------------- topology
 * An anchor is a cluster with no parent, so the organ's shape is whatever the
 * seed has grown rather than a fixed roster: dense wedges are promoted into
 * anchors of their own, anchors that never earned a word are folded back into
 * their nearest neighbour or dropped, and any night can change the map. */

static int cx_is_innate(const char *label) {
    int i;
    for (i = 0; i < CX_NTRUNKS; i++)
        if (!strcmp(label, CX_TRUNKS[i])) return 1;
    return 0;
}

static double cx_dist2(const sm_point *a, const sm_point *b) {
    double d = 0.0;
    int i;
    for (i = 0; i < SM_DIM; i++) {
        double x = (double)a->p[i] - (double)b->p[i];
        d += x * x;
    }
    return d;
}

/* The word a wedge is really about: the most frequent of its own tokens. The
 * scan is a bounded window, so naming a new anchor never becomes a full-table
 * pass over a multi-GB organ. */
/* The vocabularies a grown anchor can recognise itself in. A wedge is named
 * after the domain whose words it actually holds, so the map says what a
 * concept tree is about instead of what its busiest word happens to be. */
static const struct {
    const char *name;
    const char *words[10];
} CX_DOMAIN_LEX[] = {
    {"dialogue", {"say", "said", "speak", "ask", "answer", "reply", "talk", "tell", "listen",
                  "word"}},
    {"mathematics", {"number", "sum", "proof", "theorem", "prime", "equation", "integral",
                     "matrix", "vector", "zero"}},
    {"algorithms", {"sort", "search", "tree", "graph", "hash", "queue", "stack", "complexity",
                    "loop", "array"}},
    {"systems", {"kernel", "memory", "process", "thread", "socket", "disk", "driver", "cpu",
                 "cache", "buffer"}},
    {"literature", {"story", "poem", "novel", "character", "narrative", "verse", "author",
                    "book", "chapter", "prose"}},
    {"meta-cognition", {"think", "belief", "reason", "doubt", "know", "learn", "mind", "idea",
                        "question", "reflect"}},
};
#define CX_NDOMAIN_LEX ((int)(sizeof(CX_DOMAIN_LEX) / sizeof(CX_DOMAIN_LEX[0])))

static int cx_domain_hit(const char *w) {
    int d, k;
    for (d = 0; d < CX_NDOMAIN_LEX; d++)
        for (k = 0; k < 10; k++)
            if (!strcmp(w, CX_DOMAIN_LEX[d].words[k])) return d;
    return -1;
}

static void cx_child_name(const sm_cortex *cx, uint32_t slot, char *out, size_t cap) {
    struct {
        char w[24];
        int n;
    } top[6];
    uint64_t start, i, seen = 0, sampled = 0;
    int k, best = -1;
    int dom[CX_NDOMAIN_LEX] = {0};
    memset(top, 0, sizeof(top));
    if (cx->node_cap == 0) {
        snprintf(out, cap, "trunk%u", slot);
        return;
    }
    start = cx_mix(cx->h->hash_seed ^ ((uint64_t)slot * 0x9e3779b97f4a7c15ull)) % cx->node_cap;
    for (i = 0; i < cx->node_cap && seen < SM_CX_PICK_WINDOW; i++, seen++) {
        const sm_cx_node *n = &cx->nodes[(start + i) % cx->node_cap];
        if (!n->used || n->cluster != slot || n->lex != 0) continue;
        if (strlen(n->text) < 4 || !strncmp(n->text, "lex:", 4)) continue;
        sampled++;
        {
            int d = cx_domain_hit(n->text);
            if (d >= 0) dom[d]++;
        }
        for (k = 0; k < 6; k++) {
            if (top[k].n && !strcmp(top[k].w, n->text)) {
                top[k].n++;
                break;
            }
            if (!top[k].n) {
                snprintf(top[k].w, sizeof(top[k].w), "%s", n->text);
                top[k].n = 1;
                break;
            }
        }
    }
    for (k = 0; k < 6; k++)
        if (top[k].n && (best < 0 || top[k].n > top[best].n)) best = k;
    /* A wedge that speaks one domain's vocabulary is named for that domain:
     * a concept tree of algorithms should not be called after whichever word
     * happened to be filed most often in it. The domain must be a real share
     * of the wedge, not three lucky words. */
    {
        int d, bestd = -1;
        for (d = 0; d < CX_NDOMAIN_LEX; d++) {
            if (dom[d] < 8) continue;
            if (sampled >= 16 && (uint64_t)dom[d] * 6 < sampled) continue;
            if (bestd < 0 || dom[d] > dom[bestd]) bestd = d;
        }
        if (bestd >= 0) {
            snprintf(out, cap, "%s", CX_DOMAIN_LEX[bestd].name);
            return;
        }
    }
    if (best < 0) {
        snprintf(out, cap, "trunk%u", slot);
        return;
    }
    {
        size_t j = 0;
        for (k = 0; top[best].w[k] && j + 1 < cap && j < 23; k++) {
            unsigned char c = (unsigned char)top[best].w[k];
            if (isalnum(c) || c == '_') out[j++] = (char)tolower(c);
        }
        out[j] = '\0';
    }
    if (out[0] == '\0') snprintf(out, cap, "trunk%u", slot);
}

/* Two wedges that grew from the same vocabulary would coin the same name; the
 * second one is numbered rather than merged, so the map stays readable. */
static void cx_unique_name(const sm_cortex *cx, char *name, size_t cap) {
    char base[24];
    int n;
    snprintf(base, sizeof(base), "%s", name);
    for (n = 2; n < 100; n++) {
        uint64_t i;
        int clash = 0;
        for (i = 0; i < cx->h->live_count; i++) {
            uint32_t s = cx->live[i];
            if (s >= cx->h->cluster_cap || !cx->clusters[s].alive) continue;
            if (cx->clusters[s].parent != CX_NO_PARENT) continue;
            if (!strcmp(cx->clusters[s].label, name)) {
                clash = 1;
                break;
            }
        }
        if (!clash) return;
        snprintf(name, cap, "%.19s%d", base, n);
    }
}

int sm_cortex_trunks(const sm_cortex *cx, sm_cx_trunk *out, int max) {
    int32_t *own;
    uint32_t cap, i;
    int n = 0, pass;
    if (!cx || !cx->h || !out || max <= 0) return 0;
    cap = cx->h->cluster_cap;
    own = (int32_t *)malloc((size_t)cap * sizeof(*own));
    if (!own) return 0;
    for (i = 0; i < cap; i++) own[i] = -1;
    for (i = 0; i < cx->h->live_count && n < max; i++) {
        uint32_t s = cx->live[i];
        if (s >= cap || !cx->clusters[s].alive) continue;
        if (cx->clusters[s].parent != CX_NO_PARENT) continue;
        memset(&out[n], 0, sizeof(out[n]));
        snprintf(out[n].label, sizeof(out[n].label), "%s", cx->clusters[s].label);
        out[n].slot = s;
        out[n].nodes = cx->clusters[s].node_count;
        out[n].words = cx->clusters[s].node_count;
        out[n].strength = cx->clusters[s].strength;
        out[n].alive = 1;
        own[s] = n;
        n++;
    }
    /* A child belongs to its parent's anchor. The tree is shallow and never
     * cyclic, so a few relaxation passes resolve every branch. */
    for (pass = 0; pass < 8; pass++) {
        int changed = 0;
        for (i = 0; i < cx->h->live_count; i++) {
            uint32_t s = cx->live[i], p;
            if (s >= cap || !cx->clusters[s].alive) continue;
            p = cx->clusters[s].parent;
            if (p == CX_NO_PARENT || p >= cap) continue;
            if (own[s] == -1 && own[p] != -1) {
                own[s] = own[p];
                changed = 1;
            }
        }
        if (!changed) break;
    }
    for (i = 0; i < cx->h->live_count; i++) {
        uint32_t s = cx->live[i], p;
        int r;
        if (s >= cap || !cx->clusters[s].alive) continue;
        p = cx->clusters[s].parent;
        if (p == CX_NO_PARENT || p >= cap) continue;
        r = own[s];
        if (r < 0) continue;
        out[r].subtree++;
        out[r].words += cx->clusters[s].node_count;
        if (p == out[r].slot) out[r].branches++;
    }
    free(own);
    return n;
}

int sm_cortex_evolve(sm_cortex *cx, sm_cx_evolve *out) {
    sm_cx_trunk roots[SM_CX_MAX_TRUNKS];
    sm_cx_evolve local;
    int nr, i, spawned = 0, merged = 0, pruned = 0;
    if (!out) out = &local;
    memset(out, 0, sizeof(*out));
    if (!cx || !cx->h || !cx->h->awake) return 0;
    out->split_at = (int)cx_split_at(cx);
    nr = sm_cortex_trunks(cx, roots, SM_CX_MAX_TRUNKS);

    /* 1. Promote: a wedge dense enough to be a concept tree of its own becomes
     * a top-level anchor, named from the words the seed actually filed in it. */
    for (i = 0; i < nr && spawned < CX_SPAWN_PER_NIGHT; i++) {
        uint32_t tslot = roots[i].slot, best = 0xffffffffu, bestn = 0;
        uint64_t j;
        char name[24];
        if (roots[i].branches < CX_SPAWN_BRANCHES) continue;
        if (roots[i].subtree < CX_SPAWN_SUBTREE) continue;
        if (nr + spawned >= SM_CX_MAX_TRUNKS) break;
        for (j = 0; j < cx->h->live_count; j++) {
            uint32_t s = cx->live[j];
            if (s >= cx->h->cluster_cap || !cx->clusters[s].alive) continue;
            if (cx->clusters[s].parent != tslot) continue;
            if (cx->clusters[s].node_count > bestn) {
                bestn = cx->clusters[s].node_count;
                best = s;
            }
        }
        /* A neighbourhood earns its own anchor once it holds a real group of
         * words: one document's worth of vocabulary is already a concept, and
         * a slice thinner than that is noise the night should not name. */
        if (best == 0xffffffffu || bestn < CX_SPAWN_WORDS) continue;
        cx_child_name(cx, best, name, sizeof(name));
        cx_unique_name(cx, name, sizeof(name));
        cx->clusters[best].parent = CX_NO_PARENT;
        snprintf(cx->clusters[best].label, sizeof(cx->clusters[best].label), "%s", name);
        cx->h->spawned++;
        spawned++;
    }

    /* 2. Merge: a self-evolved anchor that never earned a branch or a word is
     * folded into its nearest neighbour instead of lingering as dead weight. */
    nr = sm_cortex_trunks(cx, roots, SM_CX_MAX_TRUNKS);
    for (i = 0; i < nr && merged < CX_MERGE_PER_NIGHT; i++) {
        int j, near = -1;
        double bd = 1e30;
        if (nr - merged <= 4) break;
        if (cx_is_innate(roots[i].label)) continue;
        if (roots[i].branches != 0 || roots[i].nodes >= 24) continue;
        if (roots[i].strength >= CX_STAGNANT) continue;
        for (j = 0; j < nr; j++) {
            double d;
            if (j == i) continue;
            d = cx_dist2(&cx->clusters[roots[i].slot].centroid,
                         &cx->clusters[roots[j].slot].centroid);
            if (d < bd) {
                bd = d;
                near = j;
            }
        }
        if (near < 0) continue;
        cx->clusters[roots[i].slot].parent = roots[near].slot;
        cx->h->merged++;
        merged++;
    }

    /* 3. Prune: an empty evolved anchor whose strength has faded is released.
     * The seven innate anchors are kept: they are the seed's birthright. */
    nr = sm_cortex_trunks(cx, roots, SM_CX_MAX_TRUNKS);
    for (i = 0; i < nr && pruned < CX_PRUNE_PER_NIGHT; i++) {
        sm_cx_cluster *c = &cx->clusters[roots[i].slot];
        if (cx_is_innate(c->label)) continue;
        if (c->node_count != 0 || roots[i].subtree != 0) continue;
        if (c->strength >= CX_DEAD) continue;
        c->alive = 0;
        if (cx->h->cluster_count) cx->h->cluster_count--;
        cx->h->pruned_roots++;
        pruned++;
    }

    out->spawned = spawned;
    out->merged = merged;
    out->pruned = pruned;
    if (spawned || merged || pruned) cx->h->reshapes++;
    return spawned + merged + pruned;
}

/* Branches: every sub-cluster the anchors have grown, read off the tree the
 * organ actually holds. `per_trunk` keeps the innate seven in their fixed
 * order for callers that still ask by name. */
int sm_cortex_branches(const sm_cortex *cx, const sm_brain *b, int *per_trunk, int n) {
    sm_cx_trunk roots[SM_CX_MAX_TRUNKS];
    int nr, i, t, total = 0;

    (void)b;
    if (!cx || !cx->h) return 0;
    for (t = 0; t < CX_NTRUNKS; t++)
        if (per_trunk && t < n) per_trunk[t] = 0;
    nr = sm_cortex_trunks(cx, roots, SM_CX_MAX_TRUNKS);
    for (i = 0; i < nr; i++) {
        total += (int)roots[i].subtree;
        for (t = 0; t < CX_NTRUNKS; t++)
            if (per_trunk && t < n && !strcmp(roots[i].label, CX_TRUNKS[t]))
                per_trunk[t] = (int)roots[i].subtree;
    }
    return total;
}

/* Real allocation, not the sparse file's nominal size: what the organ
 * actually costs the disk. */
static uint64_t cx_disk_bytes(const sm_cortex *cx) {
    struct stat st;
    if (!cx || cx->fd < 0) return 0;
    if (fstat(cx->fd, &st) != 0) return 0;
    return (uint64_t)st.st_blocks * 512ull;
}

/* ---- the predictive core's public face ---------------------------------- */
int sm_cortex_predict_ready(const sm_cortex *cx) {
    return cx && cx->predict && sm_predict_ready(cx->predict);
}

double sm_cortex_predict_loss(const sm_cortex *cx) {
    return cx && cx->predict ? sm_predict_loss(cx->predict) : 0.0;
}

void sm_cortex_predict_prior(sm_cortex *cx, int reps) {
    if (cx && cx->predict) sm_predict_prior(cx->predict, reps);
}

int sm_cortex_predict_grow_next(sm_cortex *cx) {
    return cx && cx->predict ? sm_predict_grow_next(cx->predict) : 0;
}

int sm_cortex_predict_codec_learn(sm_cortex *cx, const char *text, int want) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_codec_learn(cx->predict, text, want);
}

void sm_cortex_predict_freeze_lexicon(sm_cortex *cx) {
    if (cx && cx->predict) sm_predict_freeze_lexicon(cx->predict);
}

int sm_cortex_predict_checkpoint_save(sm_cortex *cx, const char *path) {
    return cx && cx->predict ? sm_predict_checkpoint_save(cx->predict, path) : -1;
}

int sm_cortex_predict_checkpoint_load(sm_cortex *cx, const char *path) {
    return cx && cx->predict ? sm_predict_checkpoint_load(cx->predict, path) : -1;
}

double sm_cortex_predict_eval(sm_cortex *cx, const char *text) {
    return cx && cx->predict ? sm_predict_eval(cx->predict, text) : 0.0;
}

int sm_cortex_predict_eval_ex(sm_cortex *cx, const char *text, double *loss) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_eval_ex(cx->predict, text, loss);
}

int sm_cortex_predict_eval_full(sm_cortex *cx, const char *text, double *loss, double *worst) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_eval_full(cx->predict, text, loss, worst);
}

int sm_cortex_predict_eval_start(sm_cortex *cx, const char *text, double *loss, double *worst) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_eval_start(cx->predict, text, loss, worst);
}

int sm_cortex_predict_eval_stats(sm_cortex *cx, const char *text, double *loss,
                                 double *worst, double *bpc) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_eval_stats(cx->predict, text, loss, worst, bpc);
}

int sm_cortex_predict_eval_report(sm_cortex *cx, const char *text, double *loss,
                                  double *worst, double *bpc, double *acc) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_eval_report(cx->predict, text, loss, worst, bpc, acc);
}

int sm_cortex_predict_support(sm_cortex *cx, const char *text, double *known, double *pairs) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_support(cx->predict, text, known, pairs);
}

int sm_cortex_predict_grounding(sm_cortex *cx, const char *text, double *known,
                                double *pairs, double *phrases) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_grounding(cx->predict, text, known, pairs, phrases);
}

double sm_cortex_predict_recent_loss(const sm_cortex *cx) {
    return (cx && cx->predict) ? sm_predict_recent_loss(cx->predict) : 0.0;
}

double sm_cortex_predict_eval_acc(sm_cortex *cx, const char *text) {
    return cx && cx->predict ? sm_predict_eval_acc(cx->predict, text) : 0.0;
}

size_t sm_cortex_predict_code(sm_cortex *cx, const char *prefix, char *out, size_t cap) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_code(cx->predict, prefix, out, cap);
}

size_t sm_cortex_predict_say(sm_cortex *cx, const char *prompt, const char *bias, char *out,
                             size_t cap, int sentences, float temperature) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_say(cx->predict, prompt, bias, out, cap, sentences, temperature);
}

size_t sm_cortex_predict_start(sm_cortex *cx, char *out, size_t cap, float temperature) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_start(cx->predict, out, cap, temperature);
}

size_t sm_cortex_predict_raw(sm_cortex *cx, const char *prompt, char *out, size_t cap,
                             int max_tokens, float temperature) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_raw(cx->predict, prompt, out, cap, max_tokens, temperature);
}

size_t sm_cortex_predict_answer(sm_cortex *cx, const char *question, const char *facts,
                                char *out, size_t cap, int sentences, float temperature) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_answer(cx->predict, question, facts, out, cap, sentences, temperature);
}

float sm_cortex_predict_confidence(sm_cortex *cx, const char *prompt) {
    if (!cx || !cx->predict) return 0.0f;
    return sm_predict_confidence(cx->predict, prompt);
}

/* The folded weights think and speak first: a relation they learned about
 * the question is unfolded into its sentence. Returns 0 when the fold holds
 * no confident thought about it, so the speaking core answers instead. */
size_t sm_cortex_fold_answer(const sm_cortex *cx, const char *said, char *out, size_t cap) {
    if (!cx || !cx->fold || !out || cap < 16) return 0;
    return sm_fold_answer(cx->fold, said, out, cap) ? strlen(out) : 0;
}

void sm_cortex_park(sm_cortex *cx) {
    const char *v = getenv("SEEDMIND_PARK");
    uint64_t head = 4096ull, end;
    if (!cx || !cx->base || !cx->h || !cx->map_len) return;
    if (sm_sidecar_mode()) return;
    if (v && *v && !strcmp(v, "0")) return;
    if (cx->predict) sm_predict_park(cx->predict);
    if (cx->study) sm_predict_park(cx->study);
    /* Drop the memory store from RAM: the nodes stay in the file and fault
     * back in on the next look. The folded core (small) stays resident. */
    msync(cx->base, cx->map_len, MS_SYNC);
    end = (cx->h->fold_off && cx->h->fold_off > head) ? cx->h->fold_off : cx->map_len;
    if (end > cx->map_len) end = cx->map_len;
    if (end > head) madvise((char *)cx->base + head, (size_t)(end - head), MADV_DONTNEED);
    if (cx->h->fold_off && cx->h->fold_len) {
        uint64_t after = (cx->h->fold_off + cx->h->fold_len + 4095ull) & ~4095ull;
        if (after < cx->map_len)
            madvise((char *)cx->base + after, (size_t)(cx->map_len - after), MADV_DONTNEED);
    }
}

size_t sm_cortex_predict_recall(sm_cortex *cx, const char *query, char *out, size_t cap) {
    if (!cx || !cx->predict) return 0;
    return sm_predict_recall(cx->predict, query, out, cap);
}

void sm_cortex_predict_stats(const sm_cortex *cx, char *out, size_t cap) {
    sm_predict_stats(cx ? cx->predict : NULL, out, cap);
}

/* The night consolidates both neural regions: the speaking region on what it
 * was told and digested, the study region on what it merely read. */
int sm_cortex_predict_sleep(sm_cortex *cx, int steps) {
    int a = 0;
    if (!cx) return 0;
    if (cx->predict) a = sm_predict_sleep(cx->predict, steps);
    if (cx->study) a += sm_predict_sleep(cx->study, steps);
    return a;
}

uint64_t sm_cortex_predict_params(const sm_cortex *cx) {
    return cx && cx->predict ? sm_predict_params(cx->predict) : 0;
}

/* ---- the study region's public face: stats and sleep only. There is no
 * say/eval/recall wrapper here on purpose: the speaking path cannot reach
 * the raw-reading weights. ---------------------------------------------- */
int sm_cortex_study_ready(const sm_cortex *cx) {
    return cx && cx->study && sm_predict_ready(cx->study);
}

double sm_cortex_study_loss(const sm_cortex *cx) {
    return cx && cx->study ? sm_predict_loss(cx->study) : 0.0;
}

void sm_cortex_study_stats(const sm_cortex *cx, char *out, size_t cap) {
    sm_predict_stats(cx ? cx->study : NULL, out, cap);
}

int sm_cortex_study_sleep(sm_cortex *cx, int steps) {
    if (!cx || !cx->study) return 0;
    return sm_predict_sleep(cx->study, steps);
}

uint64_t sm_cortex_study_params(const sm_cortex *cx) {
    return cx && cx->study ? sm_predict_params(cx->study) : 0;
}

/* The honest size of the organ: both neural regions' trained weights plus the
 * synaptic nodes the map is actually holding. Not a clock, not a projection. */
uint64_t sm_cortex_params(const sm_cortex *cx) {
    if (!cx || !cx->h) return 0;
    return (uint64_t)cx->h->node_count + sm_cortex_predict_params(cx) +
           sm_cortex_study_params(cx);
}

void sm_cortex_stats(const sm_cortex *cx, const sm_brain *b, char *out, size_t cap) {
    /* Read-only view; parking happens on the explicit status command. */
    sm_cx_trunk roots[SM_CX_MAX_TRUNKS];
    int per[CX_NTRUNKS];
    int branches = 0, t, nr = 0, i, off;
    if (!cx || !cx->h) {
        snprintf(out, cap,
                 "{\"awake\":false,\"version\":%u,\"clusters\":0,\"nodes\":0,\"cap_bytes\":0,"
                 "\"max_bytes\":0,\"disk_bytes\":0,\"learned\":0,\"pruned\":0,"
                 "\"sleeps\":0,\"path\":\"\",\"trunks\":%d,\"branches\":0,"
                 "\"splits\":0,\"cluster_cap\":0,\"node_cap\":0,\"node_cap_max\":0,"
                 "\"split_at\":0,\"spawned\":0,\"merged\":0,\"pruned_roots\":0,"
                 "\"reshapes\":0,\"branch_map\":[],\"trunk_map\":[]}",
                 CX_VERSION, CX_NTRUNKS);
        return;
    }
    for (t = 0; t < CX_NTRUNKS; t++) per[t] = 0;
    branches = sm_cortex_branches(cx, b, per, CX_NTRUNKS);
    nr = sm_cortex_trunks(cx, roots, SM_CX_MAX_TRUNKS);
    off = snprintf(out, cap,
                   "{\"awake\":%s,\"version\":%u,\"clusters\":%u,\"nodes\":%u,"
                   "\"cap_bytes\":%llu,\"max_bytes\":%llu,\"disk_bytes\":%llu,"
                   "\"learned\":%llu,\"pruned\":%llu,\"sleeps\":%llu,\"path\":\"%s\","
                   "\"trunks\":%d,\"branches\":%d,\"splits\":%llu,\"cluster_cap\":%u,"
                   "\"node_cap\":%llu,\"node_cap_max\":%llu,\"split_at\":%u,"
                   "\"spawned\":%llu,\"merged\":%llu,\"pruned_roots\":%llu,"
                   "\"reshapes\":%llu,\"branch_map\":[%d,%d,%d,%d,%d,%d,%d],"
                   "\"trunk_map\":[",
                   cx->h->awake ? "true" : "false", CX_VERSION, cx->h->cluster_count,
                   cx->h->node_count, (unsigned long long)cx->cap_bytes,
                   (unsigned long long)cx->max_bytes, (unsigned long long)cx_disk_bytes(cx),
                   (unsigned long long)cx->h->learned, (unsigned long long)cx->h->pruned,
                   (unsigned long long)cx->h->sleeps, cx->path, nr, branches,
                   (unsigned long long)cx->h->splits, cx->h->cluster_cap,
                   (unsigned long long)cx->h->node_cap,
                   (unsigned long long)(cx->max_bytes >
                                                cx->h->node_off + cx->h->predict_len
                                            ? (cx->max_bytes - cx->h->node_off -
                                               cx->h->predict_len) /
                                                  sizeof(sm_cx_node)
                                            : 0),
                   cx_split_at(cx), (unsigned long long)cx->h->spawned,
                   (unsigned long long)cx->h->merged,
                   (unsigned long long)cx->h->pruned_roots,
                   (unsigned long long)cx->h->reshapes, per[0], per[1], per[2], per[3],
                   per[4], per[5], per[6]);
    /* The live map the dashboard draws: every anchor the seed holds right now,
     * including the ones it promoted or folded away on its own last night.
     * The list is cut to what the buffer can hold with its closing brace, so a
     * small caller never receives truncated JSON. */
    {
        int room = (int)((cap > (size_t)off + 8) ? (cap - (size_t)off - 8) : 0) / 96;
        if (nr > room) nr = room;
    }
    for (i = 0; i < nr && off > 0 && (size_t)off < cap; i++) {
        int n = snprintf(out + off, cap - (size_t)off,
                         "%s{\"label\":\"%.20s\",\"nodes\":%u,\"branches\":%u,"
                         "\"subtree\":%u,\"words\":%u,\"strength\":%.3f,\"innate\":%s}",
                         i ? "," : "", roots[i].label, roots[i].nodes, roots[i].branches,
                         roots[i].subtree, roots[i].words, (double)roots[i].strength,
                         cx_is_innate(roots[i].label) ? "true" : "false");
        if (n < 0) break;
        off += n;
    }
    if (off > 0 && (size_t)off < cap) {
        char px[1024], fd[512], route[128], st[1024];
        char labels[2][24];
        uint32_t slots[2];
        int nr2 = 0;
        sm_predict_stats(cx->predict, px, sizeof(px));
        sm_predict_stats(cx->study, st, sizeof(st));
        sm_fold_stats(cx->fold, fd, sizeof(fd));
        route[0] = '\0';
        if (b && sm_cortex_route_top2(cx, (const sm_point *)b->pattern, labels, slots) > 0) {
            nr2 = 2;
            snprintf(route, sizeof(route), "[\"%s\",\"%s\"]", labels[0], labels[1]);
        }
        if (!nr2) snprintf(route, sizeof(route), "[]");
        snprintf(out + off, cap - (size_t)off,
                 "],\"predict\":%s,\"study\":%s,\"fold\":%s,\"route\":%s}", px, st, fd,
                 route);
    }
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

/* --------------------------------------------------------------- folded view
 * The organ's self-describing half: the table the seed can read directly
 * instead of pushing a signal through layers to find out what it knows. */
sm_fold *sm_cortex_fold(sm_cortex *cx) { return cx ? cx->fold : NULL; }

/* Top-2 trunk routing: the two anchors a thought lands nearest are the two
 * the decoder is allowed to draw on, so a reply about caches is grounded in
 * the systems trunk instead of whatever was read last. */
int sm_cortex_route_top2(const sm_cortex *cx, const sm_point *p, char labels[2][24],
                         uint32_t *slots) {
    uint32_t i, best[2] = {0, 0};
    float d[2] = {1e9f, 1e9f};
    int n = 0;
    if (!cx || !cx->h || !p) return 0;
    for (i = 0; i < cx->h->cluster_cap; i++) {
        const sm_cx_cluster *c = &cx->clusters[i];
        float dist;
        if (!c->alive || c->parent != CX_NO_PARENT) continue;
        dist = sm_dist(&c->centroid, p);
        if (dist < d[0]) {
            d[1] = d[0];
            best[1] = best[0];
            d[0] = dist;
            best[0] = i;
        } else if (dist < d[1]) {
            d[1] = dist;
            best[1] = i;
        }
        n++;
    }
    if (!n) return 0;
    if (labels && slots) {
        int k, out = 0;
        for (k = 0; k < 2 && k < n; k++) {
            const sm_cx_cluster *c = &cx->clusters[best[k]];
            snprintf(labels[out], 24, "%s", c->label);
            slots[out] = best[k];
            out++;
        }
        return out;
    }
    return n < 2 ? n : 2;
}
