/* SeedNet: the seed's real neural core.
 *
 * Not a bucket of counts. A compact, cache-friendly transformer - causal
 * self-attention with rotary positions, RMSNorm, SwiGLU blocks and residual
 * streams - trained by backpropagation on a byte-pair vocabulary it grows for
 * itself. The model starts small (64 wide, two layers, ~0.4M weights) so the
 * first steps are cheap on a phone, and it is widened and deepened during
 * sleep by Net2Net expansion, which preserves what it has already learned
 * instead of reinitialising it.
 *
 * Everything lives in the cortex map: the header, the BPE merges, the weights
 * and their Adam moments. Only the transient training workspace is heap, and
 * it is sized by the model, not by the corpus. `params` counts the weights
 * that are actually trained - never a wall-clock tick.
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_predict.h"
#include "seed_bridge.h"
#include "seed_sparse.h"

#include <ctype.h>
#include <math.h>
#include <sys/mman.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef SM_OPENMP
#include <omp.h>
#endif

#define PX_MAGIC 0x534e4554u /* "SNET" */
#define PX_VERSION 3u
#define PX_V2_MAGIC 0x534d5058u /* "SMPX", the bucket model this replaces */
/* Weights persist as bfloat16 and the Adam moments are not persisted at all:
 * the live copies stay float32 in RAM, so precision is never traded for size,
 * while the file keeps 2 bytes per weight instead of 12. */
#define PX_FLAG_HALF 2u
#define PX_FLAG_PRIORS 16u /* built-in dialogue and code priors were fed */
#define PX_FLAG_PRIOR_FEED 32u /* a prior feed is in progress; do not re-enter */
#define PX_FLAG_START 64u /* the learned start token was trained */
/* A reserved symbol that means "begin a spoken turn". Byte 1 never appears in
 * the readable text the model learns, so the slot cannot collide with a word.
 * The model learns what follows it from greeting openings it has actually read. */
#define PX_START 1u
#define PX_ALIGN 64u

#define PX_BASE 256u          /* byte fallback symbols */
#define PX_MERGE_MIN 2048u    /* merges at birth */
#define PX_MERGE_MAX 8192u    /* merges the vocabulary may grow to */
#define PX_MERGE_ROUNDS 48    /* merge passes per passage (bounded work) */
#define PX_TOKENS 2048u       /* token buffer; the window itself grows with width */
#define PX_CTX SM_PX_CTX      /* tokens of context the attention reads */
#define PX_REPLAY_BYTES (4096u * PX_REPLAY_SLOT) /* sleep replay ring */
#define PX_REPLAY_SLOT 768u   /* bytes per replay entry */
/* 2.5e-3 overshoots: on a 50 KB / 3-epoch bench it ended at 3.15 nats held-out
 * against 2.99 at 1.0e-3, and 1.25e-3 won on the 50 KB, 100 KB and 200 KB
 * slices (2.985 / 2.795 / 3.012), so the default sits at that measured
 * minimum. SM_PX_LR overrides it per run (the predict-bench workflow sweeps). */
#define PX_LR 1.25e-3f
#define PX_LR_SLEEP 1.2e-3f
#define PX_BETA1 0.9f
#define PX_BETA2 0.99f
#define PX_EPS 1e-8f
#define PX_WD 0.01f
#define PX_CLIP 1.0f
#define PX_LOSS_ALPHA 0.02
#define PX_ONLINE_STEPS 1
#define PX_SLEEP_STEPS 48

/* One learned byte-pair merge: ids `a` and `b` become 256+index. */
typedef struct {
    uint16_t a, b;
} px_merge;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;    /* width of the residual stream */
    uint32_t layers; /* transformer blocks */
    uint32_t heads;  /* attention heads (divides dim) */
    uint32_t hid;    /* SwiGLU hidden width */
    uint32_t vocab_alloc; /* embedding rows reserved */
    uint32_t merge_cap;   /* merge slots reserved */
    uint32_t merges;      /* merges actually learned */
    uint32_t idx_cap;     /* merge hash slots (power of two) */
    uint32_t ctx;         /* context window, tokens */
    uint32_t wcap;        /* weight slots in the region */
    uint32_t wactive;     /* weights that are real: the honest count */
    uint32_t replay_cap;
    uint32_t replay_len;
    uint32_t replay_head;
    uint32_t grow_count;
    uint32_t opt;         /* Adam moments present in the region */
    uint32_t flags;
    uint64_t tokens;
    uint64_t passages;
    uint64_t updates;     /* gradient steps taken */
    uint64_t steps;       /* steps of the current configuration */
    uint64_t loss_n;
    uint64_t rng;
    double loss_sum;
    double loss_hold;
    uint64_t bytes_used;
    float lr;
    uint32_t kv_heads; /* key/value heads: GQA shares each across a group */
    uint32_t kv_dim;   /* kv_heads * head width */
} px_header;

/* Transient activations for one training step. Heap, sized by the model. */
typedef struct {
    float *x;      /* (L+1) x T x d */
    float *xn;     /* T x d */
    float *q, *k, *v, *att, *o;
    float *xa, *xn2, *mout;
    float *z1, *z2, *c; /* T x hid */
    float *logits;      /* T x V */
    float *p;           /* h x T x T */
    float *dx, *dx2, *dxa, *tmp;
    float *dq, *dk, *dv, *datt, *dout;
    float *dz1, *dz2, *dc, *dmout;
    float *dxn, *dxn2;
    float *dlogits; /* T x V */
    float *dp;      /* h x T x T */
    size_t floats;
} px_ws;

struct sm_predict {
    void *base;
    size_t len;
    px_header *h;
    px_merge *mg;
    uint32_t *idx;
    float *w;       /* live float32 copy (heap when the region is bf16) */
    float *m;
    float *v;
    uint16_t *hw;   /* bf16 weights inside the region */
    size_t w_cap;   /* floats allocated for w/m/v */
    uint8_t *replay;
    float *grad;
    size_t grad_len;
    sm_bridge *bridge; /* disk-backed w, m, v, grad when the bridge is on */
    px_ws ws;
};

/* ------------------------------------------------------------- utilities */
static uint64_t px_rand(sm_predict *px) {
    uint64_t x = px->h->rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    px->h->rng = x ? x : 0x9e3779b97f4a7c15ull;
    return px->h->rng;
}

static float px_unit(sm_predict *px) {
    return (float)((px_rand(px) >> 11) * (1.0 / 9007199254740992.0));
}

/* Box-Muller: a normal draw for weight initialisation and Net2Net noise. */
static float px_normal(sm_predict *px) {
    float u1 = px_unit(px), u2 = px_unit(px);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static uint32_t px_align_up(uint64_t v) { return (uint32_t)((v + PX_ALIGN - 1) & ~(uint64_t)(PX_ALIGN - 1)); }

/* Generation deadline: 0 means no limit (the default for measurements). */
static double px_deadline = 0.0;

static double px_now_s(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void sm_predict_set_deadline(double seconds) {
    px_deadline = seconds > 0.0 ? px_now_s() + seconds : 0.0;
}

static int px_past_deadline(void) {
    return px_deadline > 0.0 && px_now_s() >= px_deadline;
}

static uint32_t px_hid_for(uint32_t dim) {
    /* SwiGLU's 8/3 width, widened by half a step: the key/value projections
     * are shared between query heads, so the parameters that buys back go to
     * the feed-forward path, where a small model spends them best. */
    uint32_t hid = (uint32_t)((10ull * dim + 2ull) / 3ull);
    hid = (hid + 63u) & ~63u;
    if (hid < 64u) hid = 64u;
    return hid;
}

/* Head width is held constant, so widening the stream adds heads instead of
 * reshuffling the ones already learned: that is what lets Net2Net expansion
 * preserve the attention it copies. */
static uint32_t px_heads_for(uint32_t dim) {
    uint32_t heads = dim / 16u;
    return heads ? heads : 1u;
}

/* Grouped-query attention: every query head still has its own view, but a
 * group of four shares one key/value head. That is what keeps the cache and
 * the key/value projections small enough for the weights to stay in the map
 * while the query side stays wide. */
static uint32_t px_kv_heads_for(uint32_t heads) {
    /* Two query heads share one key/value head. Sharing four of them is
     * cheaper still, but at 64 dimensions the shared subspace gets too narrow
     * to tell keys apart and held-out error pays for it, so the group stays at
     * two. */
    uint32_t kv = heads / 2u;
    return kv ? kv : 1u;
}

/* The symbols the lexicon has actually coined: 256 bytes plus its merges. */
static uint32_t px_vocab_used(const px_header *h) { return PX_BASE + h->merges; }

/* Weights of a configuration: V*d + L*(4d^2 + 3*d*hid) + (2L+1)*d. */
/* A shape guard, not a parameter ceiling. The old prior/checkpoint reader
 * refused anything over width 1024 or depth 16, so a model that grew past the
 * old envelope could not be saved or moved. A checkpoint is now limited only
 * by the region its machine grants; this guard rejects values that would
 * overflow the byte arithmetic. */
static int px_shape_sane(uint32_t dim, uint32_t layers) {
    return dim >= 8u && dim <= 65536u && layers >= 1u && layers <= 4096u;
}

static uint64_t px_params_for(uint32_t dim, uint32_t layers, uint32_t vocab) {
    uint32_t hid = px_hid_for(dim);
    uint32_t heads = px_heads_for(dim);
    uint32_t kvd = px_kv_heads_for(heads) * (dim / heads);
    uint64_t p = (uint64_t)vocab * dim;
    p += (uint64_t)layers * (2ull * dim * dim + 2ull * kvd * dim + 3ull * dim * hid);
    p += (uint64_t)(2u * layers + 1u) * dim;
    return p;
}

/* The weight ranges the model actually trains: the live symbol rows at the
 * front and the dense blocks at the back. The reserved rows between them are
 * layout, not weights, and are never read, written or stored. */
static void px_trained_ranges(const px_header *h, size_t *live, size_t *emb, size_t *end) {
    *live = (size_t)px_vocab_used(h) * h->dim;
    *emb = (size_t)h->vocab_alloc * h->dim;
    *end = h->wcap;
    if (*live > *end) *live = *end;
    if (*emb > *end) *emb = *end;
}

static uint32_t px_idx_cap(uint32_t merges) {
    uint32_t cap = 64;
    while (cap < merges * 2u + 8u) cap <<= 1;
    return cap;
}

/* Context grows with the stream, one 32-token step per 96 dimensions of width,
 * so a wider model can hold a longer thought. Growth waits a few widenings
 * because a longer window is new ground: the model must have room to learn it
 * without losing what the shorter window already taught. */
static uint32_t px_ctx_for(uint32_t dim) {
    uint32_t steps = dim >= 64u ? (dim - 64u) / 96u : 0u;
    uint32_t c = PX_CTX + 32u * steps;
    if (c < PX_CTX) c = PX_CTX;
    if (c > PX_TOKENS) c = PX_TOKENS;
    return c;
}

/* One reply's generation budget follows the model's own window instead of a
 * fixed number: a wider mind can hold a longer thought, and the decoder still
 * stops at the first sentence end. */
static int px_gen_budget(const sm_predict *px) {
    if (px && px->h && px->h->ctx > 8) return (int)px->h->ctx;
    return 96;
}

/* Bytes a model of this shape needs: weights, Adam moments and replay. */
static uint64_t px_bytes_for(uint32_t dim, uint32_t layers, uint32_t vocab) {
    uint64_t p = px_params_for(dim, layers, vocab);
    uint32_t merges = PX_MERGE_MAX;
    return p * 12ull + (uint64_t)merges * sizeof(px_merge) +
           (uint64_t)px_idx_cap(merges) * sizeof(uint32_t) + PX_REPLAY_BYTES + 4096ull;
}

/* Lay the region out from the header's own numbers. Everything is aligned. */
static int px_layout(sm_predict *px) {
    px_header *h = px->h;
    char *base = (char *)px->base;
    uint64_t off = px_align_up(sizeof(px_header));
    uint64_t need;
    if (h->dim < 8 || h->layers < 1) return -1;
    h->ctx = px_ctx_for(h->dim);
    if (h->merge_cap < PX_MERGE_MIN) h->merge_cap = PX_MERGE_MIN;
    if (h->merges > h->merge_cap) h->merges = h->merge_cap;
    h->hid = px_hid_for(h->dim);
    h->heads = px_heads_for(h->dim);
    h->kv_heads = px_kv_heads_for(h->heads);
    h->kv_dim = h->kv_heads * (h->dim / h->heads);
    h->vocab_alloc = PX_BASE + h->merge_cap;
    h->idx_cap = px_idx_cap(h->merge_cap);
    h->wcap = (uint32_t)px_params_for(h->dim, h->layers, h->vocab_alloc);
    h->wactive = (uint32_t)px_params_for(h->dim, h->layers, PX_BASE + h->merges);
    if (h->ctx < 4) h->ctx = PX_CTX;
    if (h->ctx > PX_TOKENS) h->ctx = PX_TOKENS;

    px->mg = (px_merge *)(base + off);
    off += px_align_up((uint64_t)h->merge_cap * sizeof(px_merge));
    px->idx = (uint32_t *)(base + off);
    off += px_align_up((uint64_t)h->idx_cap * sizeof(uint32_t));
    off += PX_ALIGN; /* keep the weights on their own cache line */
    if (h->flags & PX_FLAG_HALF) {
        /* The region keeps the weights at half width; the float32 copy lives
         * in RAM and is written back after every batch of steps. */
        px->hw = (uint16_t *)(base + off);
        off += px_align_up((uint64_t)h->wcap * sizeof(uint16_t));
        px->w = NULL;
        px->m = NULL;
        px->v = NULL;
    } else {
        px->hw = NULL;
        px->w = (float *)(base + off);
        off += px_align_up((uint64_t)h->wcap * sizeof(float));
        px->m = (float *)(base + off);
        off += px_align_up((uint64_t)h->wcap * sizeof(float));
        px->v = (float *)(base + off);
        off += px_align_up((uint64_t)h->wcap * sizeof(float));
    }
    px->replay = (uint8_t *)(base + off);
    h->replay_cap = PX_REPLAY_BYTES;
    off += px_align_up(h->replay_cap);
    need = off;
    if (need > px->len) return -1;
    h->bytes_used = need;
    if (h->replay_head >= h->replay_cap) h->replay_head = 0;
    if (h->replay_len > h->replay_cap) h->replay_len = h->replay_cap;
    return 0;
}

/* ---------------------------------------------------------- half precision */
/* Round to nearest even, which is what bfloat16 conversion is defined as: the
 * bias keeps a tie going to the even mantissa instead of always up. */
static uint16_t px_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float px_bf16_to_float(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Free the live working buffers without touching the cortex region. */
static void px_free_working(sm_predict *px) {
    if (px->bridge) {
        sm_bridge_close(px->bridge);
        px->bridge = NULL;
    } else {
        free(px->w);
        free(px->m);
        free(px->v);
        free(px->grad);
    }
    px->w = px->m = px->v = NULL;
    px->grad = NULL;
    px->w_cap = 0;
    px->grad_len = 0;
}

/* Give the untrained bf16 rows back to the filesystem. The reserved rows
 * between the live symbols and the dense block are layout, not weights; an
 * old seed that had those pages allocated gets them released on open. */
static void px_release_untrained(sm_predict *px) {
    px_header *h;
    size_t live, emb, total;
    if (!px || !px->h || !px->hw) return;
    h = px->h;
    live = (size_t)px_vocab_used(h) * h->dim;
    emb = (size_t)h->vocab_alloc * h->dim;
    total = h->wcap;
    if (emb > total) emb = total;
    if (live >= emb) return;
    sm_pages_release((char *)px->hw + live * sizeof(uint16_t),
                     (emb - live) * sizeof(uint16_t));
}

/* Build the live working set, on the disk bridge when one can be opened. The
 * bridge files only the trained extents; the gap stays lazy anonymous zero
 * memory. A region that holds float32 weights needs no mirror. */
static int px_w_alloc(sm_predict *px, int load) {
    px_header *h = px->h;
    size_t n = h->wcap ? h->wcap : 1u;
    size_t live, emb, end;
    if (!(h->flags & PX_FLAG_HALF)) return 0;
    if (px->w_cap != n || !px->w || !px->m || !px->v) {
        int use_bridge = 1;
        const char *bv = getenv("SEEDMIND_BRIDGE");
        if (bv && *bv && !strcmp(bv, "0")) use_bridge = 0;
        px_free_working(px);
        live = (size_t)px_vocab_used(h) * h->dim;
        emb = (size_t)h->vocab_alloc * h->dim;
        end = h->wcap;
        if (use_bridge) px->bridge = sm_bridge_open(n, live, emb, end);
        if (px->bridge) {
            px->w = (float *)sm_bridge_array(px->bridge, 0);
            px->m = (float *)sm_bridge_array(px->bridge, 1);
            px->v = (float *)sm_bridge_array(px->bridge, 2);
            px->grad = (float *)sm_bridge_array(px->bridge, 3);
            px->grad_len = end;
            px->w_cap = n;
        } else {
            px->w = (float *)calloc(n, sizeof(float));
            px->m = (float *)calloc(n, sizeof(float));
            px->v = (float *)calloc(n, sizeof(float));
            px->w_cap = (px->w && px->m && px->v) ? n : 0;
            if (!px->w_cap) return -1;
        }
    }
    if (load && px->hw) {
        /* Only the weights the model actually uses come back from disk: the
         * live embedding rows and the dense blocks. The reserved rows for
         * symbols the lexicon never coined stay zero and are never read. */
        uint32_t i, live_rows = px_vocab_used(h) * h->dim;
        uint32_t emb_rows = h->vocab_alloc * h->dim;
        for (i = 0; i < live_rows && i < h->wcap; i++) px->w[i] = px_bf16_to_float(px->hw[i]);
        for (i = emb_rows; i < h->wcap; i++) px->w[i] = px_bf16_to_float(px->hw[i]);
    }
    return 0;
}

/* Widen the bridge's live extents after the lexicon coined new symbols. The
 * new rows may sit in pages that were still anonymous, so they are flushed to
 * the half copy first, then the new pages are mapped from the file and the
 * rows are read back into the file-backed live extent. */
static int px_bridge_fit(sm_predict *px, size_t old_live) {
    px_header *h;
    size_t live, emb, end, i, n;
    if (!px || !px->h || !px->bridge) return 0;
    h = px->h;
    live = (size_t)px_vocab_used(h) * h->dim;
    emb = (size_t)h->vocab_alloc * h->dim;
    end = h->wcap;
    n = end ? end : 1u;
    if (live > end) live = end;
    if (live <= old_live) return 0;
    sm_predict_flush(px);
    if (sm_bridge_grow(px->bridge, live) == 0) {
        for (i = old_live; i < live; i++) {
            px->w[i] = px_bf16_to_float(px->hw[i]);
            px->m[i] = 0.0f;
            px->v[i] = 0.0f;
            px->grad[i] = 0.0f;
        }
        return 0;
    }
    /* The dense block is too close to overlap the live extents of a fresh
     * file: reopen with the wider live extent and reload the trained rows. */
    sm_bridge_close(px->bridge);
    px->bridge = NULL;
    px->w = px->m = px->v = px->grad = NULL;
    px->w_cap = 0;
    px->grad_len = 0;
    px->bridge = sm_bridge_open(n, live, emb, end);
    if (px->bridge) {
        px->w = (float *)sm_bridge_array(px->bridge, 0);
        px->m = (float *)sm_bridge_array(px->bridge, 1);
        px->v = (float *)sm_bridge_array(px->bridge, 2);
        px->grad = (float *)sm_bridge_array(px->bridge, 3);
        px->grad_len = end;
        px->w_cap = n;
    } else {
        px->w = (float *)calloc(n, sizeof(float));
        px->m = (float *)calloc(n, sizeof(float));
        px->v = (float *)calloc(n, sizeof(float));
        px->grad = (float *)calloc(n, sizeof(float));
        if (!px->w || !px->m || !px->v || !px->grad) return -1;
        px->w_cap = n;
        px->grad_len = end ? end : 1u;
    }
    if (px->hw) {
        for (i = 0; i < live; i++) px->w[i] = px_bf16_to_float(px->hw[i]);
        for (i = emb; i < end; i++) px->w[i] = px_bf16_to_float(px->hw[i]);
    }
    return 0;
}

/* Write the live weights back at half width. Called after a batch of steps and
 * whenever the handle lets go of the region, so the file is never far behind
 * the mind. Only trained entries are written: the live symbol rows and the
 * dense blocks. Untrained reserved rows are never touched, so their pages
 * stay holes in the file and cost no disk. */
void sm_predict_flush(sm_predict *px) {
    uint32_t i, live, emb;
    if (!px || !px->h || !px->hw || !px->w) return;
    live = px_vocab_used(px->h) * px->h->dim;
    emb = px->h->vocab_alloc * px->h->dim;
    for (i = 0; i < live && i < px->h->wcap; i++) px->hw[i] = px_bf16(px->w[i]);
    for (i = emb; i < px->h->wcap; i++) px->hw[i] = px_bf16(px->w[i]);
}

int sm_predict_half(const sm_predict *px) {
    return (px && px->h && (px->h->flags & PX_FLAG_HALF)) ? 1 : 0;
}

/* The weights a model really stores: the live symbol rows plus the dense
 * blocks. Reserved rows the lexicon never coined are not stored. */
uint64_t sm_predict_disk_bytes(const sm_predict *px) {
    if (!px || !px->h) return 0;
    if (px->h->flags & PX_FLAG_HALF) {
        uint64_t live = (uint64_t)px_vocab_used(px->h) * px->h->dim;
        uint64_t emb = (uint64_t)px->h->vocab_alloc * px->h->dim;
        uint64_t n = live + (px->h->wcap > emb ? px->h->wcap - emb : 0);
        if (n > px->h->wcap) n = px->h->wcap;
        return n * sizeof(uint16_t);
    }
    return (uint64_t)px->h->wcap * 3ull * sizeof(float);
}

/* The float32 working set the model actually uses: w, m, v and grad over
 * the trained ranges only. */
uint64_t sm_predict_ram_bytes(const sm_predict *px) {
    size_t live, emb, end;
    uint64_t n;
    if (!px || !px->h) return 0;
    if (!(px->h->flags & PX_FLAG_HALF)) return (uint64_t)px->h->wcap * 3ull * sizeof(float);
    px_trained_ranges(px->h, &live, &emb, &end);
    n = (uint64_t)live + (uint64_t)(end - emb);
    return n * 4ull * sizeof(float);
}

/* Give the float32 working set back to disk. The bf16 copy is flushed to the
 * region first; then the bridge pages are dropped from RAM (the data stays in
 * the bridge file) and the region's weight pages are dropped too (they stay
 * in the cortex file). The next step faults them back in from disk. */
void sm_predict_park(sm_predict *px) {
    const char *v = getenv("SEEDMIND_PARK");
    const char *side = getenv("SEEDMIND_CORE_SIDECAR");
    if (!px || !px->h) return;
    if (side && *side && strcmp(side, "0") != 0) return;
    if (v && *v && !strcmp(v, "0")) return;
    sm_predict_flush(px);
    if (px->bridge) sm_bridge_park(px->bridge);
    if (px->hw && px->h->wcap) {
        uint64_t off = (uint64_t)((char *)px->hw - (char *)px->base);
        size_t len = (size_t)px->h->wcap * sizeof(uint16_t);
        if (off + len <= px->len) {
            msync((char *)px->base + off, len, MS_SYNC);
            madvise((char *)px->base + off, len, MADV_DONTNEED);
        }
    }
}

/* ------------------------------------------------------------ the lexicon */
static uint32_t px_pair_key(uint32_t a, uint32_t b) { return (a << 16) | (b & 0xffffu); }

/* The table stores the merge number, not the pair, so a probe has to compare
 * the key it was given against the pair that number stands for. Comparing the
 * stored word to the key directly is how a lexicon can grow for a lifetime and
 * never once be used to read: every lookup missed and the model stayed on
 * bytes. */
static int px_idx_find(const sm_predict *px, uint32_t key) {
    uint32_t mask = px->h->idx_cap - 1u;
    uint32_t i = key & mask, probes;
    for (probes = 0; probes < 32u; probes++) {
        uint32_t slot = px->idx[i], no;
        if (!slot) return -1;
        no = slot & 0x7fffffffu;
        if (no < px->h->merges && px_pair_key(px->mg[no].a, px->mg[no].b) == key)
            return (int)i;
        i = (i + 1u) & mask;
    }
    return -1;
}

/* The merged id of a pair, or 0 when the pair has not been coined. */
static uint32_t px_merge_id(const sm_predict *px, uint32_t a, uint32_t b) {
    int at = px_idx_find(px, px_pair_key(a, b));
    if (at < 0) return 0;
    return PX_BASE + (px->idx[at] & 0x7fffffffu);
}

/* The table holds the merge's index in `mg`, zero-based, exactly as the
 * symbol id it stands for: PX_BASE + index. */
static int px_idx_put(sm_predict *px, uint32_t key, uint32_t merge_no) {
    uint32_t mask = px->h->idx_cap - 1u;
    uint32_t i = key & mask, probes;
    for (probes = 0; probes < 64u; probes++) {
        uint32_t slot = px->idx[i];
        if (!slot || (slot ^ 0x80000000u) == key) {
            px->idx[i] = merge_no | 0x80000000u;
            return 0;
        }
        i = (i + 1u) & mask;
    }
    return -1;
}

static void px_idx_rebuild(sm_predict *px) {
    uint32_t i;
    if (!px->idx) return;
    memset(px->idx, 0, (size_t)px->h->idx_cap * sizeof(uint32_t));
    for (i = 0; i < px->h->merges; i++)
        px_idx_put(px, px_pair_key(px->mg[i].a, px->mg[i].b), i);
}

/* Byte-pair encoding: repeatedly merge the best pair the lexicon knows. The
 * number of passes is bounded, so a long passage costs the same as a short
 * one and a growing lexicon never makes reading slower than it was. */
#define PX_BOUNDARY 0xFFFEu /* marks a word edge while learning merges */

static int px_chunk_len(const char *s) {
    unsigned char c = (unsigned char)*s;
    int k = 1;
    if (!(isalnum(c) || c == '_')) return 1;
    while (s[k] && (isalnum((unsigned char)s[k]) || s[k] == '_')) k++;
    return k;
}

/* Merge only inside one chunk, so a word's encoding does not depend on the
 * punctuation or space that follows it. Without that, "hey" encodes as
 * [he, y] while "hey." encodes as [he, y.], and a prompt that ends the word
 * leaves the model one token short of the context it learned. */
static int px_merge_range(sm_predict *px, uint16_t *out, int start, int n) {
    int round, i, w;
    for (round = 0; round < PX_MERGE_ROUNDS; round++) {
        uint32_t best = 0xffffffffu;
        int merged = 0;
        for (i = start; i + 1 < n; i++) {
            uint32_t id = px_merge_id(px, out[i], out[i + 1]);
            if (id && id < best) best = id;
        }
        if (best == 0xffffffffu) break;
        w = start;
        for (i = start; i < n;) {
            if (i + 1 < n) {
                uint32_t id = px_merge_id(px, out[i], out[i + 1]);
                if (id == best) {
                    out[w++] = (uint16_t)best;
                    i += 2;
                    merged = 1;
                    continue;
                }
            }
            out[w++] = out[i++];
        }
        n = w;
        if (!merged) break;
    }
    return n;
}

static int px_bpe_encode_marked(sm_predict *px, const char *text, uint16_t *out, int cap,
                                int mark) {
    int n = 0;
    const char *s = text;
    while (s && *s && n < cap) {
        int len = px_chunk_len(s), i, start = n;
        for (i = 0; i < len && n < cap; i++) out[n++] = (unsigned char)s[i];
        n = px_merge_range(px, out, start, n);
        s += len;
        if (mark && *s && n < cap) out[n++] = PX_BOUNDARY;
    }
    return n;
}

static int px_bpe_encode(sm_predict *px, const char *text, uint16_t *out, int cap) {
    return px_bpe_encode_marked(px, text, out, cap, 0);
}

/* Encode the whole text into a freshly allocated id array. Merges only ever
 * join bytes inside one word chunk, so concatenating the per-chunk encodings
 * is exactly what px_bpe_encode would give if its buffer were large enough.
 * The caller frees the result. */
static uint16_t *px_encode_all(sm_predict *px, const char *text, int *out_n) {
    size_t len = text ? strlen(text) : 0, k;
    uint16_t *out;
    int n = 0;
    *out_n = 0;
    out = (uint16_t *)malloc((len + 1) * sizeof(uint16_t));
    if (!out) return NULL;
    for (k = 0; k < len;) {
        int clen = px_chunk_len(text + k), i, start = n;
        for (i = 0; i < clen; i++) out[n++] = (unsigned char)text[k + (size_t)i];
        n = px_merge_range(px, out, start, n);
        k += (size_t)clen;
    }
    *out_n = n;
    return out;
}

/* An id back to bytes. Ids below 256 are themselves; a merge expands into the
 * two ids it was made of, recursively. */
static int px_expand(const sm_predict *px, uint32_t id, char *out, size_t cap, int depth) {
    size_t used = 0;
    if (depth > 32) return 0;
    if (id < PX_BASE) {
        if (cap > 1) {
            out[0] = (char)id;
            out[1] = '\0';
            return 1;
        }
        return 0;
    }
    id -= PX_BASE;
    if (id >= px->h->merges) return 0;
    used += (size_t)px_expand(px, px->mg[id].a, out, cap, depth + 1);
    if (used + 1 < cap)
        used += (size_t)px_expand(px, px->mg[id].b, out + used, cap - used, depth + 1);
    return (int)used;
}

static void px_bpe_decode(const sm_predict *px, const uint16_t *ids, int n, char *out, size_t cap) {
    size_t used = 0;
    int i;
    if (!cap) return;
    out[0] = '\0';
    for (i = 0; i < n; i++) {
        char buf[64];
        int got = px_expand(px, ids[i], buf, sizeof(buf), 0);
        if (got <= 0) continue;
        if (used + (size_t)got + 1 > cap) break;
        memcpy(out + used, buf, (size_t)got);
        used += (size_t)got;
        out[used] = '\0';
    }
}

/* ---------------------------------------------------------------- shapes */
static size_t px_lbs(const px_header *h) {
    return 2ull * h->dim * h->dim + 2ull * h->kv_dim * h->dim + 3ull * h->dim * h->hid;
}

/* Where layer `l`'s four projections begin, and where the gains begin. */
static size_t px_layer_off(const px_header *h, uint32_t l) {
    return (size_t)h->vocab_alloc * h->dim + (size_t)l * px_lbs(h);
}
static size_t px_gain_off(const px_header *h, uint32_t l) {
    return (size_t)h->vocab_alloc * h->dim + (size_t)h->layers * px_lbs(h) +
           (size_t)l * 2u * h->dim;
}
static size_t px_gf_off(const px_header *h) {
    return (size_t)h->vocab_alloc * h->dim + (size_t)h->layers * px_lbs(h) +
           (size_t)h->layers * 2u * h->dim;
}

/* ------------------------------------------------------------------ maths */
/* C[t][n] = A[t][k] * W[n][k]^T. W is stored row-major by output row, which
 * keeps each output neuron's weights contiguous - the layout that matters on
 * a phone's cache. */
static void px_mm(float *restrict C, const float *restrict A, const float *restrict W,
                  int T, int n, int k) {
    int t, o, i;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (T * n * k > 200000)
#endif
    for (o = 0; o < n; o++) {
        const float *w = W + (size_t)o * k;
        t = 0;
        /* Four tokens share each weight row: the row is read once and the
         * inner dot product is a clean SIMD reduction. This is the same
         * arithmetic as one token at a time, only several times faster. */
        for (; t + 3 < T; t += 4) {
            const float *a0 = A + (size_t)t * k;
            const float *a1 = a0 + k, *a2 = a1 + k, *a3 = a2 + k;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#ifdef SM_OPENMP
#pragma omp simd reduction(+:s0,s1,s2,s3)
#endif
            for (i = 0; i < k; i++) {
                s0 += a0[i] * w[i];
                s1 += a1[i] * w[i];
                s2 += a2[i] * w[i];
                s3 += a3[i] * w[i];
            }
            C[(size_t)t * n + o] = s0;
            C[(size_t)(t + 1) * n + o] = s1;
            C[(size_t)(t + 2) * n + o] = s2;
            C[(size_t)(t + 3) * n + o] = s3;
        }
        for (; t < T; t++) {
            const float *a = A + (size_t)t * k;
            float s = 0.0f;
#ifdef SM_OPENMP
#pragma omp simd reduction(+:s)
#endif
            for (i = 0; i < k; i++) s += a[i] * w[i];
            C[(size_t)t * n + o] = s;
        }
    }
}

/* dW[o][k] += dC[t][o]^T * A[t][k] */
static void px_mm_at(float *restrict dW, const float *restrict dC,
                     const float *restrict A, int T, int n, int k) {
    int o, t, i;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (T * n * k > 200000)
#endif
    for (o = 0; o < n; o++) {
        float *w = dW + (size_t)o * k;
        for (t = 0; t < T; t++) {
            float g = dC[(size_t)t * n + o];
            const float *a = A + (size_t)t * k;
            if (g == 0.0f) continue;
#ifdef SM_OPENMP
#pragma omp simd
#endif
            for (i = 0; i < k; i++) w[i] += g * a[i];
        }
    }
}

/* dA[t][k] = dC[t][n] * W[n][k] */
static void px_mm_bt(float *restrict dA, const float *restrict dC,
                     const float *restrict W, int T, int n, int k) {
    int t, i, o;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (T * n * k > 200000)
#endif
    for (t = 0; t < T; t++) {
        const float *dc = dC + (size_t)t * n;
        float *da = dA + (size_t)t * k;
        for (i = 0; i < k; i++) da[i] = 0.0f;
        for (o = 0; o < n; o++) {
            float g = dc[o];
            const float *w = W + (size_t)o * k;
            if (g == 0.0f) continue;
#ifdef SM_OPENMP
#pragma omp simd
#endif
            for (i = 0; i < k; i++) da[i] += g * w[i];
        }
    }
}

static float px_silu(float z) { return z / (1.0f + expf(-z)); }
static float px_silu_grad(float z) {
    float s = 1.0f / (1.0f + expf(-z));
    return s * (1.0f + z * (1.0f - s));
}

/* RMSNorm: y = g * x / rms(x). The gain is what lets a normed stream keep a
 * learnable scale; the residual stream itself is never scaled. */
static float px_rmsnorm(const float *x, const float *g, float *y, int n) {
    double ss = 0.0;
    float r;
    int i;
    for (i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    r = 1.0f / sqrtf((float)(ss / n) + 1e-6f);
    for (i = 0; i < n; i++) y[i] = x[i] * r * g[i];
    return r;
}

static void px_rmsnorm_bwd(const float *x, const float *g, const float *dy, float *dx,
                           float *dg, int n) {
    double ss = 0.0, dot = 0.0;
    float r, c;
    int i;
    for (i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    r = 1.0f / sqrtf((float)(ss / n) + 1e-6f);
    for (i = 0; i < n; i++) dot += (double)g[i] * (double)dy[i] * (double)x[i];
    c = (float)(dot / n) * r * r * r;
    for (i = 0; i < n; i++) {
        dg[i] += dy[i] * x[i] * r;
        dx[i] = g[i] * dy[i] * r - c * x[i];
    }
}

/* Rotary positions, applied inside a head: the pair (2k, 2k+1) turns by
 * pos * 10000^(-2k/hd). `dir` of -1 undoes the turn on the backward pass. */
static void px_rope(float *v, int T, int heads, int hd, int dir) {
    int t, h, k;
    /* Frequencies and angles depend on (t, k) only, so they are computed once
     * and shared by every head: the old per-head loop paid for thousands of
     * powf/cosf/sinf calls in every forward and backward replay. */
    for (k = 0; k + 1 < hd; k += 2) {
        float freq = powf(10000.0f, -(float)k / (float)hd);
        for (t = 0; t < T; t++) {
            float ang = (float)t * freq * (float)dir;
            float c = cosf(ang), s = sinf(ang);
            for (h = 0; h < heads; h++) {
                float *row = v + ((size_t)t * heads + h) * hd;
                float a = row[k], b = row[k + 1];
                row[k] = a * c - b * s;
                row[k + 1] = a * s + b * c;
            }
        }
    }
}

/* One block's forward pass. Activations land in the workspace; the residual
 * stream is read from `xin` and returned through `xout`. */
static void px_block_forward(sm_predict *px, px_ws *ws, const float *xin, uint32_t l, int T,
                             float *xout) {
    px_header *h = px->h;
    const int d = (int)h->dim, hid = (int)h->hid, heads = (int)h->heads, hd = d / heads;
    const int kvh = (int)h->kv_heads, kvd = (int)h->kv_dim, group = heads / kvh;
    const size_t lo = px_layer_off(h, l), go = px_gain_off(h, l);
    const float *w = px->w;
    const float *Wq = w + lo, *Wk = Wq + (size_t)d * d, *Wv = Wk + (size_t)kvd * d;
    const float *Wo = Wv + (size_t)kvd * d;
    const float *W1 = Wo + (size_t)d * d, *W3 = W1 + (size_t)d * hid;
    const float *W2 = W3 + (size_t)d * hid;
    const float *g1 = w + go, *g2 = g1 + d;
    int t, hh, j, i;
    const float scale = 1.0f / sqrtf((float)hd);

    for (t = 0; t < T; t++)
        px_rmsnorm(xin + (size_t)t * d, g1, ws->xn + (size_t)t * d, d);
    px_mm(ws->q, ws->xn, Wq, T, d, d);
    px_mm(ws->k, ws->xn, Wk, T, kvd, d);
    px_mm(ws->v, ws->xn, Wv, T, kvd, d);
    px_rope(ws->q, T, heads, hd, 1);
    px_rope(ws->k, T, kvh, hd, 1);
    memset(ws->p, 0, (size_t)heads * T * T * sizeof(float));
    for (hh = 0; hh < heads; hh++) {
        const int kh = hh / group;
        for (t = 0; t < T; t++) {
            const float *qt = ws->q + ((size_t)t * heads + hh) * hd;
            float *row = ws->p + ((size_t)hh * T + t) * T;
            float mx = -1e30f, sum = 0.0f;
            for (j = 0; j <= t; j++) {
                const float *kj = ws->k + ((size_t)j * kvh + kh) * hd;
                float s = 0.0f;
                for (i = 0; i < hd; i++) s += qt[i] * kj[i];
                row[j] = s * scale;
                if (row[j] > mx) mx = row[j];
            }
            for (j = 0; j <= t; j++) {
                row[j] = expf(row[j] - mx);
                sum += row[j];
            }
            if (sum <= 0.0f) sum = 1.0f;
            for (j = 0; j <= t; j++) row[j] /= sum;
            {
                float *out = ws->att + ((size_t)t * heads + hh) * hd;
                for (i = 0; i < hd; i++) out[i] = 0.0f;
                for (j = 0; j <= t; j++) {
                    const float *vj = ws->v + ((size_t)j * kvh + kh) * hd;
                    float pw = row[j];
                    for (i = 0; i < hd; i++) out[i] += pw * vj[i];
                }
            }
        }
    }
    px_mm(ws->o, ws->att, Wo, T, d, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++)
            ws->xa[(size_t)t * d + i] = xin[(size_t)t * d + i] + ws->o[(size_t)t * d + i];
    for (t = 0; t < T; t++)
        px_rmsnorm(ws->xa + (size_t)t * d, g2, ws->xn2 + (size_t)t * d, d);
    px_mm(ws->z1, ws->xn2, W1, T, hid, d);
    px_mm(ws->z2, ws->xn2, W3, T, hid, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < hid; i++) {
            size_t at = (size_t)t * hid + i;
            ws->c[at] = px_silu(ws->z1[at]) * ws->z2[at];
        }
    px_mm(ws->mout, ws->c, W2, T, d, hid);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++)
            xout[(size_t)t * d + i] =
                ws->xa[(size_t)t * d + i] + ws->mout[(size_t)t * d + i];
}

/* Forward over a whole sequence, leaving the residual stream of every layer in
 * `ws->x` and the logits in `ws->logits`. `want_loss` adds the mean
 * next-token loss in nats; evaluation has to read the same logits for its
 * own loss, worst token and top-1, so it skips this first pass instead of
 * paying for two softmax passes over every token. */
static double px_forward_mode(sm_predict *px, px_ws *ws, const uint16_t *ids, int T,
                              int want_loss) {
    px_header *h = px->h;
    const int d = (int)h->dim, V = (int)h->vocab_alloc;
    float *gf = px->w + px_gf_off(h);
    int t, v, l;
    double loss = 0.0;

    for (t = 0; t < T; t++) {
        uint32_t id = ids[t] < h->vocab_alloc ? ids[t] : 0u;
        memcpy(ws->x + (size_t)t * d, px->w + (size_t)id * d, (size_t)d * sizeof(float));
    }
    for (l = 0; l < (int)h->layers; l++)
        px_block_forward(px, ws, ws->x + (size_t)l * T * d, (uint32_t)l, T,
                         ws->x + (size_t)(l + 1) * T * d);
    {
        const float *top = ws->x + (size_t)h->layers * T * d;
        for (t = 0; t < T; t++)
            px_rmsnorm(top + (size_t)t * d, gf, ws->xn + (size_t)t * d, d);
    }
    {
        const int used = (int)(PX_BASE + h->merges);
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (T * used * d > 60000)
#endif
        for (t = 0; t < T; t++) {
            const float *xn = ws->xn + (size_t)t * d;
            float *lg = ws->logits + (size_t)t * V;
            for (v = 0; v < used; v++) {
                const float *e = px->w + (size_t)v * d;
                float s = 0.0f;
                int i;
#ifdef SM_OPENMP
#pragma omp simd reduction(+:s)
#endif
                for (i = 0; i < d; i++) s += xn[i] * e[i];
                lg[v] = s;
            }
            /* Only the symbols the lexicon has coined are candidates; the
             * rest of the row is never read. */
        }
    }
    if (!want_loss) return 0.0;
    {
        const int used = (int)px_vocab_used(h);
        for (t = 0; t + 1 < T; t++) {
            const float *lg = ws->logits + (size_t)t * V;
            float mx = -1e30f, sum = 0.0f, pr;
            int target = ids[t + 1];
            for (v = 0; v < used; v++)
            if (lg[v] > mx) mx = lg[v];
            for (v = 0; v < used; v++) sum += expf(lg[v] - mx);
            pr = expf(lg[target] - mx) / (sum > 0.0f ? sum : 1.0f);
            if (pr < 1e-9f) pr = 1e-9f;
            loss -= log((double)pr);
        }
    }
    return (T > 1) ? loss / (double)(T - 1) : 0.0;
}

static double px_forward(sm_predict *px, px_ws *ws, const uint16_t *ids, int T) {
    return px_forward_mode(px, ws, ids, T, 1);
}

/* ------------------------------------------------- incremental decoding */
/* Generation used to re-run the whole context window for every token and
 * recompute the logits of every position, which cost seconds per reply once
 * the speaking region reached 730k weights. Attention is causal, so the keys
 * and values of earlier tokens never change: cache them once and each new
 * token costs one row of the network instead of the whole window. The maths
 * is identical (same RoPE positions, same sliding window of `ctx` tokens);
 * only the repeated work is shared. */
typedef struct {
    float *k, *v, *scratch, *lg;
    int cap, pos, kvd, d, hid;
} px_dec;

static int px_dec_start(sm_predict *px, px_dec *dc, int cap) {
    px_header *h = px->h;
    size_t n;
    memset(dc, 0, sizeof(*dc));
    dc->cap = cap;
    dc->kvd = (int)h->kv_dim;
    dc->d = (int)h->dim;
    dc->hid = (int)h->hid;
    n = (size_t)h->layers * cap * h->kv_dim;
    dc->k = (float *)calloc(n, sizeof(float));
    dc->v = (float *)calloc(n, sizeof(float));
    dc->scratch = (float *)calloc((size_t)(8 * dc->d + 3 * dc->hid), sizeof(float));
    dc->lg = (float *)calloc((size_t)h->vocab_alloc, sizeof(float));
    if (!dc->k || !dc->v || !dc->scratch || !dc->lg) {
        free(dc->k); free(dc->v); free(dc->scratch); free(dc->lg);
        return 0;
    }
    return 1;
}

static void px_dec_free(px_dec *dc) {
    free(dc->k); free(dc->v); free(dc->scratch); free(dc->lg);
    memset(dc, 0, sizeof(*dc));
}

static void px_rope_at(float *v, int pos, int heads, int hd) {
    int h, k;
    for (k = 0; k + 1 < hd; k += 2) {
        float freq = powf(10000.0f, -(float)k / (float)hd);
        float ang = (float)pos * freq, c = cosf(ang), s2 = sinf(ang);
        for (h = 0; h < heads; h++) {
            float *row = v + (size_t)h * hd;
            float a = row[k], b = row[k + 1];
            row[k] = a * c - b * s2;
            row[k + 1] = a * s2 + b * c;
        }
    }
}

static void px_mv(float *out, const float *a, const float *W, int n, int k) {
    int o, i;
    for (o = 0; o < n; o++) {
        const float *w = W + (size_t)o * k;
        float s = 0.0f;
#ifdef SM_OPENMP
#pragma omp simd reduction(+:s)
#endif
        for (i = 0; i < k; i++) s += a[i] * w[i];
        out[o] = s;
    }
}

/* Feed one token at position dc->pos; returns the logits for the next one. */
static float *px_dec_step(sm_predict *px, px_dec *dc, uint16_t id) {
    px_header *h = px->h;
    const int d = dc->d, hid = dc->hid, heads = (int)h->heads, hd = d / heads;
    const int kvh = (int)h->kv_heads, kvd = dc->kvd, group = heads / kvh;
    const int V = (int)h->vocab_alloc, ctx = (int)h->ctx, used = (int)px_vocab_used(h);
    const int pos = dc->pos;
    const float *w = px->w, *gf = w + px_gf_off(h);
    float *x = dc->scratch, *xn = x + d, *q = xn + d, *att = q + d, *o = att + d;
    float *xa = o + d, *xn2 = xa + d, *mout = xn2 + d;
    float *z1 = mout + d, *z2 = z1 + hid, *c = z2 + hid;
    const float scale = 1.0f / sqrtf((float)hd);
    int l, hh, j, j0, i, v;
    if (pos >= dc->cap) return dc->lg;
    if (id >= h->vocab_alloc) id = 0;
    memcpy(x, w + (size_t)id * d, (size_t)d * sizeof(float));
    for (l = 0; l < (int)h->layers; l++) {
        const size_t lo = px_layer_off(h, (uint32_t)l), go = px_gain_off(h, (uint32_t)l);
        const float *Wq = w + lo, *Wk = Wq + (size_t)d * d, *Wv = Wk + (size_t)kvd * d;
        const float *Wo = Wv + (size_t)kvd * d, *W1 = Wo + (size_t)d * d;
        const float *W3 = W1 + (size_t)d * hid, *W2 = W3 + (size_t)d * hid;
        const float *g1 = w + go, *g2 = g1 + d;
        float *kc = dc->k + (size_t)l * dc->cap * kvd;
        float *vc = dc->v + (size_t)l * dc->cap * kvd;
        float *krow = kc + (size_t)pos * kvd, *vrow = vc + (size_t)pos * kvd;
        px_rmsnorm(x, g1, xn, d);
        px_mv(q, xn, Wq, d, d);
        px_mv(krow, xn, Wk, kvd, d);
        px_mv(vrow, xn, Wv, kvd, d);
        px_rope_at(q, pos, heads, hd);
        px_rope_at(krow, pos, kvh, hd);
        /* The model attended to at most `ctx` tokens; positions past that
         * slide out of the window exactly as they did before. */
        j0 = pos - ctx + 1;
        if (j0 < 0) j0 = 0;
        for (hh = 0; hh < heads; hh++) {
            const int kh = hh / group;
            const float *qh = q + (size_t)hh * hd;
            float *out = att + (size_t)hh * hd;
            float pr[PX_TOKENS];
            float mx = -1e30f, sum = 0.0f;
            for (j = j0; j <= pos; j++) {
                const float *kj = kc + (size_t)j * kvd + (size_t)kh * hd;
                float s = 0.0f;
                for (i = 0; i < hd; i++) s += qh[i] * kj[i];
                pr[j - j0] = s * scale;
                if (pr[j - j0] > mx) mx = pr[j - j0];
            }
            for (j = j0; j <= pos; j++) {
                pr[j - j0] = expf(pr[j - j0] - mx);
                sum += pr[j - j0];
            }
            if (sum <= 0.0f) sum = 1.0f;
            for (i = 0; i < hd; i++) out[i] = 0.0f;
            for (j = j0; j <= pos; j++) {
                const float *vj = vc + (size_t)j * kvd + (size_t)kh * hd;
                const float pw = pr[j - j0] / sum;
                for (i = 0; i < hd; i++) out[i] += pw * vj[i];
            }
        }
        px_mv(o, att, Wo, d, d);
        for (i = 0; i < d; i++) xa[i] = x[i] + o[i];
        px_rmsnorm(xa, g2, xn2, d);
        px_mv(z1, xn2, W1, hid, d);
        px_mv(z2, xn2, W3, hid, d);
        for (i = 0; i < hid; i++) c[i] = px_silu(z1[i]) * z2[i];
        px_mv(mout, c, W2, d, hid);
        for (i = 0; i < d; i++) x[i] = xa[i] + mout[i];
    }
    px_rmsnorm(x, gf, xn, d);
    for (v = 0; v < used; v++) {
        const float *e = w + (size_t)v * d;
        float s = 0.0f;
#ifdef SM_OPENMP
#pragma omp simd reduction(+:s)
#endif
        for (i = 0; i < d; i++) s += xn[i] * e[i];
        dc->lg[v] = s;
    }
    (void)V;
    dc->pos = pos + 1;
    return dc->lg;
}

/* ------------------------------------------------------------- backprop */
/* One block's backward pass, given the gradient of its output. Recomputed
 * activations make this memory-light: the tape holds only the residual
 * streams, and each block is replayed as it is differentiated. */
static void px_block_backward(sm_predict *px, px_ws *ws, const float *xin, uint32_t l, int T,
                              const float *dout) {
    px_header *h = px->h;
    const int d = (int)h->dim, hid = (int)h->hid, heads = (int)h->heads, hd = d / heads;
    const int kvh = (int)h->kv_heads, kvd = (int)h->kv_dim, group = heads / kvh;
    const size_t lo = px_layer_off(h, l), go = px_gain_off(h, l);
    float *grad = px->grad;
    float *Wq = px->w + lo, *Wk = Wq + (size_t)d * d, *Wv = Wk + (size_t)kvd * d;
    float *Wo = Wv + (size_t)kvd * d, *W1 = Wo + (size_t)d * d;
    float *W3 = W1 + (size_t)d * hid, *W2 = W3 + (size_t)d * hid;
    float *g1 = px->w + go, *g2 = g1 + d;
    float *dWq = grad + lo, *dWk = dWq + (size_t)d * d, *dWv = dWk + (size_t)kvd * d;
    float *dWo = dWv + (size_t)kvd * d, *dW1 = dWo + (size_t)d * d;
    float *dW3 = dW1 + (size_t)d * hid, *dW2 = dW3 + (size_t)d * hid;
    float *dg1 = grad + go, *dg2 = dg1 + d;
    int t, hh, j, i;
    const float scale = 1.0f / sqrtf((float)hd);

    /* The block's own activations, exactly as the forward pass left them. */
    px_block_forward(px, ws, xin, l, T, ws->tmp);

    /* ---- MLP: xout = xa + (silu(xn2 W1) * (xn2 W3)) W2 ---- */
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dmout[(size_t)t * d + i] = dout[(size_t)t * d + i];
    px_mm_at(dW2, ws->dmout, ws->c, T, d, hid);
    px_mm_bt(ws->dc, ws->dmout, W2, T, d, hid);
    for (t = 0; t < T; t++)
        for (i = 0; i < hid; i++) {
            size_t at = (size_t)t * hid + i;
            ws->dz1[at] = ws->dc[at] * ws->z2[at] * px_silu_grad(ws->z1[at]);
            ws->dz2[at] = ws->dc[at] * px_silu(ws->z1[at]);
        }
    px_mm_at(dW1, ws->dz1, ws->xn2, T, hid, d);
    px_mm_at(dW3, ws->dz2, ws->xn2, T, hid, d);
    px_mm_bt(ws->dxn2, ws->dz1, W1, T, hid, d);
    px_mm_bt(ws->tmp, ws->dz2, W3, T, hid, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dxn2[(size_t)t * d + i] += ws->tmp[(size_t)t * d + i];
    for (t = 0; t < T; t++)
        px_rmsnorm_bwd(ws->xa + (size_t)t * d, g2, ws->dxn2 + (size_t)t * d,
                       ws->dxa + (size_t)t * d, dg2, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++)
            ws->dxa[(size_t)t * d + i] += dout[(size_t)t * d + i];

    /* ---- attention: xa = xin + (softmax(q k^T / sqrt(hd)) v) Wo ---- */
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dout[(size_t)t * d + i] = ws->dxa[(size_t)t * d + i];
    px_mm_at(dWo, ws->dout, ws->att, T, d, d);
    px_mm_bt(ws->datt, ws->dout, Wo, T, d, d);
    memset(ws->dp, 0, (size_t)heads * T * T * sizeof(float));
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dq[(size_t)t * d + i] = 0.0f;
    for (t = 0; t < T; t++)
        for (i = 0; i < kvd; i++) {
            ws->dk[(size_t)t * kvd + i] = 0.0f;
            ws->dv[(size_t)t * kvd + i] = 0.0f;
        }
    for (hh = 0; hh < heads; hh++) {
        const int kh = hh / group;
        for (t = 0; t < T; t++) {
            const float *datt = ws->datt + ((size_t)t * heads + hh) * hd;
            float *row = ws->p + ((size_t)hh * T + t) * T;
            float *drow = ws->dp + ((size_t)hh * T + t) * T;
            float dot = 0.0f;
            for (j = 0; j <= t; j++) {
                const float *vj = ws->v + ((size_t)j * kvh + kh) * hd;
                float s = 0.0f;
                for (i = 0; i < hd; i++) s += datt[i] * vj[i];
                drow[j] = s;
                dot += s * row[j];
            }
            for (j = 0; j <= t; j++) drow[j] = row[j] * (drow[j] - dot);
            {
                float *dq = ws->dq + ((size_t)t * heads + hh) * hd;
                for (j = 0; j <= t; j++) {
                    const float *kj = ws->k + ((size_t)j * kvh + kh) * hd;
                    float ds = drow[j] * scale;
                    float *dvj = ws->dv + ((size_t)j * kvh + kh) * hd;
                    const float *vj = ws->v + ((size_t)j * kvh + kh) * hd;
                    (void)vj;
                    for (i = 0; i < hd; i++) {
                        dq[i] += ds * kj[i];
                        dvj[i] += row[j] * datt[i];
                    }
                }
                for (j = 0; j <= t; j++) {
                    const float *qt = ws->q + ((size_t)t * heads + hh) * hd;
                    float *dkj = ws->dk + ((size_t)j * kvh + kh) * hd;
                    float ds = drow[j] * scale;
                    for (i = 0; i < hd; i++) dkj[i] += ds * qt[i];
                }
            }
        }
    }
    px_rope(ws->dq, T, heads, hd, -1);
    px_rope(ws->dk, T, kvh, hd, -1);
    px_mm_at(dWq, ws->dq, ws->xn, T, d, d);
    px_mm_at(dWk, ws->dk, ws->xn, T, kvd, d);
    px_mm_at(dWv, ws->dv, ws->xn, T, kvd, d);
    px_mm_bt(ws->dxn, ws->dq, Wq, T, d, d);
    px_mm_bt(ws->tmp, ws->dk, Wk, T, kvd, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dxn[(size_t)t * d + i] += ws->tmp[(size_t)t * d + i];
    px_mm_bt(ws->tmp, ws->dv, Wv, T, kvd, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++) ws->dxn[(size_t)t * d + i] += ws->tmp[(size_t)t * d + i];
    for (t = 0; t < T; t++)
        px_rmsnorm_bwd(xin + (size_t)t * d, g1, ws->dxn + (size_t)t * d,
                       ws->dx2 + (size_t)t * d, dg1, d);
    for (t = 0; t < T; t++)
        for (i = 0; i < d; i++)
            ws->dx2[(size_t)t * d + i] += ws->dxa[(size_t)t * d + i];
}

/* The whole sequence: cross-entropy at every position, gradients into
 * `px->grad`. Returns the mean loss. */
static double px_backward(sm_predict *px, px_ws *ws, const uint16_t *ids, int T, int reset,
                          float gscale) {
    px_header *h = px->h;
    const int d = (int)h->dim, V = (int)h->vocab_alloc;
    float *gf = px->w + px_gf_off(h), *dgf = px->grad + px_gf_off(h);
    float *dE = px->grad;
    int t, v, l, i;
    double loss = px_forward(px, ws, ids, T);

    if (reset) {
        size_t live, emb, end;
        px_trained_ranges(h, &live, &emb, &end);
        memset(px->grad, 0, live * sizeof(float));
        if (emb < end) memset(px->grad + emb, 0, (end - emb) * sizeof(float));
    }
    {
        const int used = (int)(PX_BASE + h->merges);
        const int tt = T - 1;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (tt * used > 8000)
#endif
        for (t = 0; t < tt; t++) {
            const float *lg = ws->logits + (size_t)t * V;
            float *dl = ws->dlogits + (size_t)t * V;
            float mx = -1e30f, sum = 0.0f;
            int target = ids[t + 1];
            for (v = 0; v < used; v++)
                if (lg[v] > mx) mx = lg[v];
            for (v = 0; v < used; v++) sum += expf(lg[v] - mx);
            if (sum <= 0.0f) sum = 1.0f;
            for (v = 0; v < used; v++) dl[v] = expf(lg[v] - mx) / sum;
            dl[target] -= 1.0f;
            for (v = 0; v < used; v++) dl[v] *= gscale / (float)(T - 1);
        }
    }
    /* dE and the gradient of the final norm's input. The two halves are split
     * over tokens (dxn, read-only weights) and over vocabulary rows (dE, one
     * row per symbol) so both can run in parallel without racing. */
    memset(ws->dx, 0, (size_t)T * d * sizeof(float));
    {
        const int used = (int)(PX_BASE + h->merges);
        const int tt = T - 1;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (tt * used * d > 60000)
#endif
        for (t = 0; t < tt; t++) {
            const float *dl = ws->dlogits + (size_t)t * V;
            float *dxn = ws->tmp + (size_t)t * d;
            for (i = 0; i < d; i++) dxn[i] = 0.0f;
            for (v = 0; v < used; v++) {
                float g = dl[v];
                const float *e0 = px->w + (size_t)v * d;
                if (g == 0.0f) continue;
                for (i = 0; i < d; i++) dxn[i] += g * e0[i];
            }
            for (i = 0; i < d; i++) ws->dx[(size_t)t * d + i] = dxn[i];
        }
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if (tt * used * d > 60000)
#endif
        for (v = 0; v < used; v++) {
            float *e = dE + (size_t)v * d;
            for (t = 0; t < tt; t++) {
                float g = ws->dlogits[(size_t)t * V + v];
                const float *xn;
                if (g == 0.0f) continue;
                xn = ws->xn + (size_t)t * d;
                for (i = 0; i < d; i++) e[i] += g * xn[i];
            }
        }
    }
    {
        const float *top = ws->x + (size_t)h->layers * T * d;
        for (t = 0; t < T; t++)
            px_rmsnorm_bwd(top + (size_t)t * d, gf, ws->dx + (size_t)t * d,
                           ws->dx2 + (size_t)t * d, dgf, d);
        memcpy(ws->dx, ws->dx2, (size_t)T * d * sizeof(float));
    }
    for (l = (int)h->layers - 1; l >= 0; l--) {
        px_block_backward(px, ws, ws->x + (size_t)l * T * d, (uint32_t)l, T, ws->dx);
        memcpy(ws->dx, ws->dx2, (size_t)T * d * sizeof(float));
    }
    for (t = 0; t < T; t++) {
        uint32_t id = ids[t] < h->vocab_alloc ? ids[t] : 0u;
        float *e = dE + (size_t)id * d;
        for (i = 0; i < d; i++) e[i] += ws->dx[(size_t)t * d + i];
    }
    return loss;
}

/* AdamW over one contiguous range. Decoupled decay applies to the matrices
 * only, never to the norm gains. */
static void px_adam_range(sm_predict *px, size_t from, size_t to, float lr, float b1,
                          float b2, float clip, int decay) {
    size_t i;
#ifdef SM_OPENMP
#pragma omp parallel for schedule(static) if ((to - from) > 40000)
#endif
    for (i = from; i < to; i++) {
        float g = px->grad[i] * clip;
        float m = PX_BETA1 * px->m[i] + (1.0f - PX_BETA1) * g;
        float v = PX_BETA2 * px->v[i] + (1.0f - PX_BETA2) * g * g;
        float step;
        px->m[i] = m;
        px->v[i] = v;
        step = lr * (m / b1) / (sqrtf(v / b2) + PX_EPS);
        if (decay) step += lr * PX_WD * px->w[i];
        px->w[i] -= step;
    }
}

static void px_adam(sm_predict *px, float lr, float scale) {
    px_header *h = px->h;
    size_t n = h->wcap, i;
    size_t mat = (size_t)h->vocab_alloc * h->dim + (size_t)h->layers * px_lbs(h);
    /* Rows of the embedding table no symbol uses are not weights: they are
     * skipped, which is both honest and faster. */
    const size_t emb = (size_t)h->vocab_alloc * h->dim;
    const size_t live = (size_t)px_vocab_used(h) * h->dim;
    double norm = 0.0;
    float clip = 1.0f, b1, b2;
    /* Only the trained ranges carry gradients; the reserved rows are layout. */
#ifdef SM_OPENMP
#pragma omp parallel for reduction(+:norm) schedule(static) if (n > 40000)
#endif
    for (i = 0; i < live; i++) norm += (double)px->grad[i] * (double)px->grad[i];
    for (i = emb; i < n; i++) norm += (double)px->grad[i] * (double)px->grad[i];
    norm = sqrt(norm);
    if (getenv("SM_ADAM_DEBUG"))
        fprintf(stderr, "[adam] step=%llu norm=%.4f lr=%.3e\n",
                (unsigned long long)h->steps, norm, (double)lr);
    if (norm > PX_CLIP) clip = (float)(PX_CLIP / (norm + 1e-9));
    clip *= scale;
    h->steps++;
    b1 = 1.0f - powf(PX_BETA1, (float)h->steps);
    b2 = 1.0f - powf(PX_BETA2, (float)h->steps);
    /* A row of the embedding table the lexicon has not coined is layout, not
     * a weight: it is never trained and never counted. The live rows and the
     * rest of the weights are two contiguous ranges, which lets the update run
     * as one vector loop each. */
    px_adam_range(px, 0, live, lr, b1, b2, clip, 1);
    if (emb < mat) px_adam_range(px, emb, mat, lr, b1, b2, clip, 1);
    if (mat < n) px_adam_range(px, mat, n, lr, b1, b2, clip, 0);
}

/* ------------------------------------------------------- workspace sizing */
static void px_ws_free(px_ws *ws) {
    if (ws->x) free(ws->x);
    memset(ws, 0, sizeof(*ws));
}

static int px_ws_alloc(sm_predict *px) {
    px_header *h = px->h;
    const int d = (int)h->dim, hid = (int)h->hid, T = (int)h->ctx, V = (int)h->vocab_alloc;
    size_t n = 0, off = 0;
    float *buf;
    px_ws_free(&px->ws);
    n += (size_t)(h->layers + 1) * T * d;             /* x */
    n += (size_t)9 * T * d;                           /* xn q k v att o xa xn2 mout */
    n += (size_t)3 * T * hid;                         /* z1 z2 c */
    n += (size_t)2 * T * V;                           /* logits dlogits */
    n += (size_t)2 * h->heads * T * T;                /* p dp */
    n += (size_t)10 * T * d;                          /* backward vectors */
    n += (size_t)4 * T * hid;                         /* dz1 dz2 dc */
    buf = (float *)calloc(n ? n : 1, sizeof(float));
    if (!buf) return -1;
    px->ws.floats = n;
#define PX_TAKE(ptr, count) do { (ptr) = buf + off; off += (size_t)(count); } while (0)
    PX_TAKE(px->ws.x, (size_t)(h->layers + 1) * T * d);
    PX_TAKE(px->ws.xn, (size_t)T * d);
    PX_TAKE(px->ws.q, (size_t)T * d);
    PX_TAKE(px->ws.k, (size_t)T * d);
    PX_TAKE(px->ws.v, (size_t)T * d);
    PX_TAKE(px->ws.att, (size_t)T * d);
    PX_TAKE(px->ws.o, (size_t)T * d);
    PX_TAKE(px->ws.xa, (size_t)T * d);
    PX_TAKE(px->ws.xn2, (size_t)T * d);
    PX_TAKE(px->ws.mout, (size_t)T * d);
    PX_TAKE(px->ws.z1, (size_t)T * hid);
    PX_TAKE(px->ws.z2, (size_t)T * hid);
    PX_TAKE(px->ws.c, (size_t)T * hid);
    PX_TAKE(px->ws.logits, (size_t)T * V);
    PX_TAKE(px->ws.dlogits, (size_t)T * V);
    PX_TAKE(px->ws.p, (size_t)h->heads * T * T);
    PX_TAKE(px->ws.dp, (size_t)h->heads * T * T);
    PX_TAKE(px->ws.dx, (size_t)T * d);
    PX_TAKE(px->ws.dx2, (size_t)T * d);
    PX_TAKE(px->ws.tmp, (size_t)T * d);
    PX_TAKE(px->ws.dq, (size_t)T * d);
    PX_TAKE(px->ws.dk, (size_t)T * d);
    PX_TAKE(px->ws.dv, (size_t)T * d);
    PX_TAKE(px->ws.datt, (size_t)T * d);
    PX_TAKE(px->ws.dout, (size_t)T * d);
    PX_TAKE(px->ws.dxa, (size_t)T * d);
    PX_TAKE(px->ws.dxn, (size_t)T * d);
    PX_TAKE(px->ws.dxn2, (size_t)T * d);
    PX_TAKE(px->ws.dmout, (size_t)T * d);
    PX_TAKE(px->ws.dz1, (size_t)T * hid);
    PX_TAKE(px->ws.dz2, (size_t)T * hid);
    PX_TAKE(px->ws.dc, (size_t)T * hid);
#undef PX_TAKE
    return 0;
}

/* --------------------------------------------------------------- the region */
/* The region follows the machine's real budget: an eighth of the cortex grant,
 * with a floor so a phone still has room to think, and no ceiling. Pages are
 * only faulted in when written, so a large grant costs disk, not RAM, until
 * the seed has actually learned enough to use it. SEEDMIND_PREDICT_BYTES
 * overrides the derivation for a bench or an operator. */
uint64_t sm_predict_bytes(uint64_t max_bytes) {
    /* Half the grant, not an eighth: the one model that reads and speaks gets
     * the room the machine was given. Pages stay sparse until learned into. */
    uint64_t want = max_bytes / 2ull;
    const char *env = getenv("SEEDMIND_PREDICT_BYTES");
    if (want < SM_PX_MIN_BYTES) want = SM_PX_MIN_BYTES;
    if (env && *env) {
        uint64_t v = strtoull(env, NULL, 10);
        if (v >= SM_PX_MIN_BYTES) want = v;
    }
    if (want > max_bytes) want = max_bytes;
    if (want < SM_PX_MIN_BYTES && max_bytes >= SM_PX_MIN_BYTES) want = SM_PX_MIN_BYTES;
    return want;
}

/* The reading region is half the speaking region, with its own floor and no
 * ceiling: raw reading grows with the machine the same way speech does. */
uint64_t sm_predict_study_bytes(uint64_t max_bytes) {
    uint64_t want = sm_predict_bytes(max_bytes) / 2ull;
    const char *env = getenv("SEEDMIND_STUDY_BYTES");
    if (want < SM_PX_MIN_STUDY_BYTES) want = SM_PX_MIN_STUDY_BYTES;
    if (env && *env) {
        uint64_t v = strtoull(env, NULL, 10);
        if (v >= SM_PX_MIN_STUDY_BYTES) want = v;
    }
    return want;
}

/* Birth: a small model that a phone can train between keystrokes. */
static void px_birth(sm_predict *px) {
    px_header *h = px->h;
    memset(h, 0, sizeof(*h));
    h->magic = PX_MAGIC;
    h->version = PX_VERSION;
    h->dim = SM_PX_DIM_MIN;
    h->layers = SM_PX_LAYERS_MIN;
    h->merge_cap = PX_MERGE_MAX;
    h->merges = 0;
    h->ctx = PX_CTX;
    h->lr = PX_LR;
    {
        const char *lr = getenv("SM_PX_LR");
        if (lr && *lr) {
            double v = atof(lr);
            if (v > 1e-6 && v < 0.1) h->lr = (float)v;
        }
    }
    h->opt = 1;
    h->rng = 0x9e3779b97f4a7c15ull;
    {
        const char *half = getenv("SEEDMIND_PREDICT_HALF");
        if (!half || !*half || !strcmp(half, "1") || !strcmp(half, "on"))
            h->flags |= PX_FLAG_HALF;
    }
    while (px_bytes_for(h->dim, h->layers, PX_BASE + h->merge_cap) > px->len &&
           h->dim > 32) {
        h->dim -= 16;
        if (h->dim < 32) h->dim = 32;
    }
    if (px_layout(px) != 0) return;
    if (px_w_alloc(px, 0) != 0) return;
    /* Fresh buffers are already zero (calloc or a new bridge file), so the
     * reserved rows stay untouched holes instead of being faulted in. */
    memset(px->mg, 0, (size_t)h->merge_cap * sizeof(px_merge));
    memset(px->idx, 0, (size_t)h->idx_cap * sizeof(uint32_t));
    memset(px->replay, 0, h->replay_cap);
}

/* Draw every weight once, at the scale its fan-in wants. */
static void px_init_weights(sm_predict *px) {
    px_header *h = px->h;
    const int d = (int)h->dim, hid = (int)h->hid;
    float *w = px->w;
    uint32_t l;
    size_t i;
    const float emb = 0.02f;
    const float attn = 1.0f / sqrtf((float)(2 * d));
    const float mlp_in = 1.0f / sqrtf((float)d);
    const float mlp_out = 1.0f / sqrtf((float)hid);
    /* Only the symbol rows the lexicon has coined are real weights; the
     * reserved rows above them stay zero and are never read or stored. */
    for (i = 0; i < (size_t)px_vocab_used(h) * d; i++) w[i] = px_normal(px) * emb;
    /* The alphabet's size must not decide how the blocks are born: a wider
     * embedding table would otherwise shift every later draw and the same
     * seed would learn a different model from the same lessons. */
    h->rng = 0x9e3779b97f4a7c15ull ^ 0x5bd1e995u;
    for (l = 0; l < h->layers; l++) {
        size_t lo = px_layer_off(h, l);
        const size_t q = (size_t)d * d, kv = (size_t)h->kv_dim * d;
        /* q, then k and v at the shared-head width, then o. */
        for (i = 0; i < q; i++) w[lo + i] = px_normal(px) * attn;
        for (i = 0; i < 2u * kv; i++) w[lo + q + i] = px_normal(px) * attn;
        for (i = 0; i < q; i++) w[lo + q + 2u * kv + i] = px_normal(px) * attn;
        for (i = 0; i < (size_t)2 * d * hid; i++)
            w[lo + 2u * q + 2u * kv + i] = px_normal(px) * mlp_in;
        for (i = 0; i < (size_t)d * hid; i++)
            w[lo + 2u * q + 2u * kv + 2u * (size_t)d * hid + i] = px_normal(px) * mlp_out;
        for (i = 0; i < (size_t)2 * d; i++) w[px_gain_off(h, l) + i] = 1.0f;
    }
    for (i = 0; i < (size_t)d; i++) w[px_gf_off(h) + i] = 1.0f;
}

static int px_grad_alloc(sm_predict *px) {
    size_t n = px->h->wcap;
    if (px->grad && px->grad_len == n) return 0;
    if (px->bridge) {
        /* The bridge already carries grad as its fourth array. */
        px->grad = (float *)sm_bridge_array(px->bridge, 3);
        px->grad_len = n;
        return px->grad ? 0 : -1;
    }
    free(px->grad);
    px->grad = (float *)calloc(n ? n : 1, sizeof(float));
    px->grad_len = px->grad ? n : 0;
    return px->grad ? 0 : -1;
}

/* A region written before half-width storage holds three float32 arrays where
 * the current layout holds one half-width one. Converting in place is safe
 * because each weight is read from 4i and written to 2i, so the write never
 * overtakes the read. */
static void px_halfify(sm_predict *px) {
    px_header *h = px->h;
    char *base = (char *)px->base;
    uint64_t off = px_align_up(sizeof(px_header));
    float *old;
    uint32_t i;
    off += px_align_up((uint64_t)h->merge_cap * sizeof(px_merge));
    off += px_align_up((uint64_t)h->idx_cap * sizeof(uint32_t));
    off += PX_ALIGN;
    old = (float *)(base + off);
    h->flags |= PX_FLAG_HALF;
    if (px_layout(px) != 0 || px_w_alloc(px, 0) != 0) {
        h->flags &= ~PX_FLAG_HALF;
        px_layout(px);
        return;
    }
    {
        uint32_t live = px_vocab_used(h) * h->dim;
        uint32_t emb = h->vocab_alloc * h->dim;
        for (i = 0; i < live && i < h->wcap; i++) px->w[i] = old[i];
        for (i = emb; i < h->wcap; i++) px->w[i] = old[i];
    }
    sm_predict_flush(px);
}

/* The birth prior ("the birth image"): the shape, lexicon and weights a mind
 * has already learned, kept in a small standalone file. A newborn seed whose
 * region holds no model yet can start from it instead of from noise; the
 * region is still its own and every later step trains it further. */
#define PX_PRIOR_MAGIC 0x31525053u /* "SPR1" */
#define PX_PRIOR_VERSION 2u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t layers;
    uint32_t ctx;
    uint32_t merges;
    uint32_t merge_cap;
    uint32_t wcount;
    uint32_t flags;
    uint32_t pad;
    uint64_t tokens;
    uint64_t passages;
    uint64_t updates;
    uint64_t steps;
    uint64_t grow_count;
    uint64_t loss_n;
    double loss_sum;
    double loss_hold;
} px_prior;

int sm_predict_prior_save(const sm_predict *px, const char *path) {
    const px_header *h;
    px_prior p;
    FILE *f;
    char tmp[512];
    int ok;
    if (!px || !px->h || !px->w || !path || !*path) return -1;
    h = px->h;
    if (h->merges > h->merge_cap || h->merge_cap > PX_MERGE_MAX) return -1;
    if (h->wcap != px_params_for(h->dim, h->layers, PX_BASE + h->merge_cap)) return -1;
    if (strlen(path) + 5 >= sizeof(tmp)) return -1;
    memset(&p, 0, sizeof(p));
    p.magic = PX_PRIOR_MAGIC;
    p.version = PX_PRIOR_VERSION;
    p.dim = h->dim;
    p.layers = h->layers;
    p.ctx = h->ctx;
    p.merges = h->merges;
    p.merge_cap = h->merge_cap;
    p.wcount = h->wcap;
    p.flags = h->flags & PX_FLAG_START;
    p.tokens = h->tokens;
    p.passages = h->passages;
    p.updates = h->updates;
    p.steps = h->steps;
    p.grow_count = h->grow_count;
    p.loss_n = h->loss_n;
    p.loss_sum = h->loss_sum;
    p.loss_hold = h->loss_hold;
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (!f) return -1;
    ok = fwrite(&p, sizeof(p), 1, f) == 1 &&
         fwrite(px->mg, sizeof(px_merge), h->merges, f) == h->merges &&
         fwrite(px->w, sizeof(float), h->wcap, f) == h->wcap;
    if (fclose(f) != 0) ok = 0;
    if (!ok || rename(tmp, path) != 0) {
        remove(tmp);
        return -1;
    }
    return 0;
}

/* Adopt a prior into a freshly birthed region. The file is read in full before
 * the region is touched, so a missing or damaged prior leaves the normal
 * random birth intact. */
int sm_predict_prior_load(sm_predict *px, const char *path) {
    px_header *h = px->h;
    px_prior p;
    px_merge *mgs = NULL;
    float *ws = NULL;
    FILE *f;
    uint64_t need;
    float lr;
    uint32_t flags, i;
    int ok = -1;
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&p, sizeof(p), 1, f) != 1 || p.magic != PX_PRIOR_MAGIC ||
        p.version != PX_PRIOR_VERSION)
        goto done;
    if (!px_shape_sane(p.dim, p.layers) || p.dim < 16) goto done;
    if (p.ctx < 4 || p.ctx > PX_TOKENS) goto done;
    if (p.merge_cap < PX_MERGE_MIN || p.merge_cap > PX_MERGE_MAX) goto done;
    if (p.merges > p.merge_cap) goto done;
    if (p.wcount != px_params_for(p.dim, p.layers, PX_BASE + p.merge_cap)) goto done;
    need = px_bytes_for(p.dim, p.layers, PX_BASE + p.merge_cap);
    if (need > px->len) goto done;
    mgs = (px_merge *)malloc(((size_t)p.merges ? (size_t)p.merges : 1u) * sizeof(*mgs));
    ws = (float *)malloc((size_t)p.wcount * sizeof(*ws));
    if (!mgs || !ws) goto done;
    if (p.merges && fread(mgs, sizeof(*mgs), p.merges, f) != p.merges) goto done;
    if (fread(ws, sizeof(*ws), p.wcount, f) != p.wcount) goto done;

    lr = h->lr;
    flags = (h->flags & PX_FLAG_HALF) | (p.flags & PX_FLAG_START);
    memset(h, 0, sizeof(*h));
    h->magic = PX_MAGIC;
    h->version = PX_VERSION;
    h->dim = p.dim;
    h->layers = p.layers;
    h->ctx = p.ctx;
    h->merge_cap = p.merge_cap;
    h->merges = p.merges;
    h->opt = 1;
    h->lr = lr;
    h->flags = flags;
    h->rng = 0x9e3779b97f4a7c15ull;
    if (px_layout(px) != 0) goto done;
    if (px_w_alloc(px, 0) != 0) goto done;
    memset(px->mg, 0, (size_t)h->merge_cap * sizeof(px_merge));
    memset(px->idx, 0, (size_t)h->idx_cap * sizeof(uint32_t));
    if (p.merges) memcpy(px->mg, mgs, (size_t)p.merges * sizeof(px_merge));
    {
        uint32_t live = px_vocab_used(h) * h->dim;
        uint32_t emb = h->vocab_alloc * h->dim;
        memcpy(px->w, ws, (size_t)live * sizeof(float));
        if (h->wcap > emb)
            memcpy(px->w + emb, ws + emb, (size_t)(h->wcap - emb) * sizeof(float));
    }
    px_idx_rebuild(px);
    h->tokens = p.tokens;
    h->passages = p.passages;
    h->updates = p.updates;
    h->steps = p.steps;
    h->grow_count = (uint32_t)p.grow_count;
    h->loss_n = p.loss_n;
    h->loss_sum = p.loss_sum;
    h->loss_hold = p.loss_hold;
    /* A mind born with a real prior has already been through its first lesson. */
    h->flags |= PX_FLAG_PRIORS;
    sm_predict_flush(px);
    (void)i;
    ok = 0;
done:
    free(mgs);
    free(ws);
    fclose(f);
    return ok;
}

int sm_predict_checkpoint_save(const sm_predict *px, const char *path) {
    return sm_predict_prior_save(px, path);
}

/* Put a saved speaking model back into the live region. The checkpoint is read
 * and validated in full before the header is touched, so a bad file leaves the
 * model exactly as it was. The optimizer moments are cleared: this is a fresh
 * start from the best weights, not a continuation of stale momentum. */
int sm_predict_checkpoint_load(sm_predict *px, const char *path) {
    px_header *h;
    px_prior p;
    px_merge *mgs = NULL;
    float *ws = NULL;
    FILE *f;
    uint64_t need;
    uint32_t flags, rng, live, emb;
    float lr;
    int ok = -1;
    if (!px || !px->h || !path || !*path) return -1;
    h = px->h;
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(&p, sizeof(p), 1, f) != 1 || p.magic != PX_PRIOR_MAGIC ||
        p.version != PX_PRIOR_VERSION)
        goto done;
    if (!px_shape_sane(p.dim, p.layers)) goto done;
    if (p.ctx < 4 || p.ctx > PX_TOKENS) goto done;
    if (p.merge_cap < PX_MERGE_MIN || p.merge_cap > PX_MERGE_MAX) goto done;
    if (p.merges > p.merge_cap) goto done;
    if (p.wcount != px_params_for(p.dim, p.layers, PX_BASE + p.merge_cap)) goto done;
    need = px_bytes_for(p.dim, p.layers, PX_BASE + p.merge_cap);
    if (need > px->len) goto done;
    mgs = (px_merge *)malloc(((size_t)p.merges ? (size_t)p.merges : 1u) * sizeof(*mgs));
    ws = (float *)malloc((size_t)p.wcount * sizeof(*ws));
    if (!mgs || !ws) goto done;
    if (p.merges && fread(mgs, sizeof(*mgs), p.merges, f) != p.merges) goto done;
    if (fread(ws, sizeof(*ws), p.wcount, f) != p.wcount) goto done;

    flags = h->flags;
    rng = h->rng;
    lr = h->lr;
    memset(h, 0, sizeof(*h));
    h->magic = PX_MAGIC;
    h->version = PX_VERSION;
    h->dim = p.dim;
    h->layers = p.layers;
    h->ctx = p.ctx;
    h->merge_cap = p.merge_cap;
    h->merges = p.merges;
    h->opt = 1;
    h->lr = lr;
    h->rng = rng ? rng : 0x9e3779b97f4a7c15ull;
    h->flags = flags & ~PX_FLAG_PRIOR_FEED;
    if (px_layout(px) != 0) goto done;
    if (px_w_alloc(px, 0) != 0) goto done;
    memset(px->mg, 0, (size_t)h->merge_cap * sizeof(px_merge));
    memset(px->idx, 0, (size_t)h->idx_cap * sizeof(uint32_t));
    if (p.merges) memcpy(px->mg, mgs, (size_t)p.merges * sizeof(px_merge));
    live = px_vocab_used(h) * h->dim;
    emb = h->vocab_alloc * h->dim;
    if (px->w) {
        memset(px->w, 0, (size_t)h->wcap * sizeof(float));
        memcpy(px->w, ws, (size_t)live * sizeof(float));
        if (h->wcap > emb)
            memcpy(px->w + emb, ws + emb, (size_t)(h->wcap - emb) * sizeof(float));
    }
    if ((h->flags & PX_FLAG_HALF) && px->m && px->v) {
        memset(px->m, 0, (size_t)h->wcap * sizeof(float));
        memset(px->v, 0, (size_t)h->wcap * sizeof(float));
    }
    if (px->grad) memset(px->grad, 0, (size_t)h->wcap * sizeof(float));
    px_idx_rebuild(px);
    h->tokens = p.tokens;
    h->passages = p.passages;
    h->updates = p.updates;
    h->steps = p.steps;
    h->grow_count = (uint32_t)p.grow_count;
    h->loss_n = p.loss_n;
    h->loss_sum = p.loss_sum;
    h->loss_hold = p.loss_hold;
    sm_predict_flush(px);
    ok = 0;
done:
    free(mgs);
    free(ws);
    fclose(f);
    return ok;
}

sm_predict *sm_predict_attach_with_prior(void *base, size_t bytes, const char *prior) {
    sm_predict *px;
    px_header *h;
    if (!base || bytes < (8ull << 20)) return NULL;
    px = (sm_predict *)calloc(1, sizeof(*px));
    if (!px) return NULL;
    px->base = base;
    px->len = bytes;
    h = px->h = (px_header *)base;
    if (h->magic != PX_MAGIC || h->version != PX_VERSION) {
        int migrated = (h->magic == PX_V2_MAGIC);
        int loaded = 0;
        px_birth(px);
        h = px->h;
        if (h->magic != PX_MAGIC) {
            free(px);
            return NULL;
        }
        if (prior && *prior) {
            loaded = sm_predict_prior_load(px, prior) == 0;
            if (!loaded && (getenv("SM_GEN_DEBUG") || getenv("SEEDMIND_PRIOR_LOG")))
                fprintf(stderr, "[prior] could not load %s; random birth\n", prior);
        }
        if (!loaded) {
            px_init_weights(px);
            sm_predict_flush(px);
        }
        if (migrated) h->flags |= 1u; /* the bucket model's counts are gone */
    } else {
        if (px_layout(px) != 0) {
            free(px);
            return NULL;
        }
        if (!(h->flags & PX_FLAG_HALF) && !getenv("SEEDMIND_PREDICT_HALF_F32"))
            px_halfify(px);
        if (px_w_alloc(px, 1) != 0) {
            free(px);
            return NULL;
        }
        px_idx_rebuild(px);
    }
    if (px_grad_alloc(px) != 0 || px_ws_alloc(px) != 0) {
        px_ws_free(&px->ws);
        free(px->grad);
        free(px);
        return NULL;
    }
    /* Only after any old float32 weights have been lifted to the half layout:
     * the released gap pages would otherwise clear weights not yet copied. */
    px_release_untrained(px);
    return px;
}

sm_predict *sm_predict_attach(void *base, size_t bytes) {
    return sm_predict_attach_with_prior(base, bytes, getenv("SEEDMIND_PREDICT_PRIOR"));
}

void sm_predict_detach(sm_predict *px) {
    int bridged;
    if (!px) return;
    sm_predict_flush(px);
    px_ws_free(&px->ws);
    bridged = px->bridge != NULL;
    if (bridged) {
        sm_bridge_close(px->bridge);
        px->bridge = NULL;
    }
    if (!bridged) {
        if (px->hw) {
            free(px->w);
            free(px->m);
            free(px->v);
        }
        free(px->grad);
    }
    px->w = px->m = px->v = NULL;
    px->grad = NULL;
    px->w_cap = 0;
    px->grad_len = 0;
    free(px);
}

/* ------------------------------------------------------------ what it is */
uint64_t sm_predict_params(const sm_predict *px) {
    if (!px || !px->h) return 0;
    return px_params_for(px->h->dim, px->h->layers, px_vocab_used(px->h));
}

uint32_t sm_predict_dim(const sm_predict *px) { return px ? px->h->dim : 0; }
uint32_t sm_predict_layers(const sm_predict *px) { return px ? px->h->layers : 0; }
uint32_t sm_predict_merges(const sm_predict *px) { return px ? px->h->merges : 0; }
uint32_t sm_predict_hid(const sm_predict *px) { return px ? px->h->hid : 0; }
uint32_t sm_predict_heads(const sm_predict *px) { return px ? px->h->heads : 0; }
uint32_t sm_predict_kv_heads(const sm_predict *px) { return px ? px->h->kv_heads : 0; }
uint32_t sm_predict_kv_dim(const sm_predict *px) { return px ? px->h->kv_dim : 0; }
uint64_t sm_predict_params_cap(const sm_predict *px) {
    if (!px || !px->h) return 0;
    return px_params_for(px->h->dim, px->h->layers, px->h->vocab_alloc);
}
uint32_t sm_predict_vocab(const sm_predict *px) { return px ? px_vocab_used(px->h) : 0; }
uint64_t sm_predict_steps(const sm_predict *px) { return px ? px->h->steps : 0; }
uint32_t sm_predict_growths(const sm_predict *px) { return px ? px->h->grow_count : 0; }

/* Stop coining new symbols. The alphabet holds still once it covers the
 * corpus, so every further step sharpens words instead of re-learning an
 * alphabet that keeps moving under it. */
void sm_predict_freeze_lexicon(sm_predict *px) {
    if (px && px->h) px->h->flags |= 4u;
}
int sm_predict_lexicon_frozen(const sm_predict *px) {
    return (px && px->h && (px->h->flags & 4u)) ? 1 : 0;
}
uint64_t sm_predict_bytes_used(const sm_predict *px) { return px ? px->h->bytes_used : 0; }

double sm_predict_loss(const sm_predict *px) {
    if (!px || !px->h || !px->h->loss_n) return 0.0;
    return px->h->loss_sum / (double)px->h->loss_n;
}
uint64_t sm_predict_tokens(const sm_predict *px) { return px ? px->h->tokens : 0; }

int sm_predict_ready(const sm_predict *px) {
    if (!px || !px->h) return 0;
    return px->h->tokens > 0 && px->h->updates > 0;
}

/* One BPE training pass over a sample of the replay buffer. This is the
 * algorithm proper: count every adjacent pair in the sample, coin the most
 * frequent one, apply it, and count again - so each new symbol is the one the
 * corpus actually wants next, not whatever one sentence happened to repeat. */
static int px_replay_get(sm_predict *px, uint32_t n, char *out, size_t cap, int *weight);

/* Return the night's scratch pages to the OS at once. A seed on a phone is
 * judged by what it holds while awake, not by what it borrowed to learn. */
static void px_trim(void) {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

/* Coin up to `want` merges from a corpus string that is already lowercase.
 * This is the algorithm proper: count every adjacent pair over the merges the
 * lexicon already owns, coin the most frequent new one, apply it, count again. */
static int px_bpe_learn(sm_predict *px, const char *corpus, int n, int want) {
    enum { SLOTS = 1 << 18 };
    uint16_t *ids;
    uint32_t *keys, *cnts;
    int i, added = 0, rounds, len;
    uint32_t mid;
    size_t old_live;
    if (!px || !px->h || !corpus || n < 8) return 0;
    if (px->h->flags & 4u) return 0; /* the lexicon has settled */
    if (px->h->merges >= PX_LEXICON_MAX) {
        px->h->flags |= 4u;
        return 0;
    }
    old_live = (size_t)px_vocab_used(px->h) * px->h->dim;
    ids = (uint16_t *)malloc(((size_t)n * 2 + 2) * sizeof(uint16_t));
    keys = (uint32_t *)calloc(SLOTS, sizeof(uint32_t));
    cnts = (uint32_t *)calloc(SLOTS, sizeof(uint32_t));
    if (!ids || !keys || !cnts) {
        free(ids);
        free(keys);
        free(cnts);
        return 0;
    }
    {
        /* Encode with the merges already coined, then look for the next pair.
         * Counting raw bytes instead re-finds the merges it already has, so
         * every night spends its whole budget folding symbols it knows and
         * never coins a new one. */
        len = px_bpe_encode_marked(px, corpus, ids, n * 2 + 1, 1);
        for (rounds = 0; rounds < want; rounds++) {
            /* A pair has to occur three times before it is a word rather than
             * a coincidence. The old bar of five was high enough that almost
             * nothing qualified, so the alphabet never grew. */
            uint32_t best = 0, best_count = 2, budget, room;
            int w = 0;
            memset(keys, 0, (size_t)SLOTS * sizeof(uint32_t));
            memset(cnts, 0, (size_t)SLOTS * sizeof(uint32_t));
            for (i = 0; i + 1 < len; i++) {
                uint32_t key;
                if (ids[i] == PX_BOUNDARY || ids[i + 1] == PX_BOUNDARY) continue;
                key = px_pair_key(ids[i], ids[i + 1]);
                uint32_t slot = (key * 2654435761u) & (SLOTS - 1u);
                int probes;
                for (probes = 0; probes < 32; probes++) {
                    if (!cnts[slot] || keys[slot] == key) {
                        keys[slot] = key;
                        cnts[slot]++;
                        break;
                    }
                    slot = (slot + 1u) & (SLOTS - 1u);
                }
            }
            for (i = 0; i < SLOTS; i++)
                if (cnts[i] > best_count) {
                    best_count = cnts[i];
                    best = keys[i];
                }
            if (!best) break;
            /* A lexicon cannot outrun the language it describes: a few
             * kilobytes of text support a few hundred symbols, not eight
             * thousand. */
            room = (uint32_t)(n / 16) + 64u;
            budget = px->h->merge_cap - px->h->merges;
            if (px->h->merges >= room || !budget) break;
            if (px->h->merges >= PX_LEXICON_MAX) break;
            mid = px_merge_id(px, best >> 16, best & 0xffffu);
            if (mid) {
                /* Already coined (the encoder hit its round limit): fold it
                 * without spending a round on a symbol that already exists. */
                rounds--;
            } else {
                uint32_t a = best >> 16, b = best & 0xffffu;
                uint32_t slot = px->h->merges, id = PX_BASE + slot;
                int c;
                px->mg[slot].a = (uint16_t)a;
                px->mg[slot].b = (uint16_t)b;
                px->h->merges++;
                px_idx_put(px, best, slot);
                if (id < px->h->vocab_alloc)
                    for (c = 0; c < (int)px->h->dim; c++)
                        px->w[(size_t)id * px->h->dim + c] =
                            0.5f * (px->w[(size_t)a * px->h->dim + c] +
                                    px->w[(size_t)b * px->h->dim + c]);
                added++;
            }
            if (!mid) mid = (uint32_t)(PX_BASE + px->h->merges - 1u);
            for (i = 0; i < len;) {
                if (i + 1 < len && px_pair_key(ids[i], ids[i + 1]) == best) {
                    ids[w++] = (uint16_t)mid;
                    i += 2;
                    continue;
                }
                ids[w++] = ids[i++];
            }
            len = w;
            if (len < 2) break;
        }
        px->h->wactive = (uint32_t)px_params_for(px->h->dim, px->h->layers,
                                                 px_vocab_used(px->h));
    }
    if (px_bridge_fit(px, old_live) != 0) {
        free(ids);
        free(keys);
        free(cnts);
        return added;
    }
    free(ids);
    free(keys);
    free(cnts);
    px_trim();
    return added;
}

/* Learn the lexicon directly from a corpus the caller already holds, instead
 * of waiting for the replay ring to fill a few passages at a time. The bench
 * (and any caller with a corpus in hand) can coin its whole alphabet up front
 * and freeze it, so no training step is spent on a symbol that is about to
 * change under the weights. */
int sm_predict_codec_learn(sm_predict *px, const char *text, int want) {
    char *lc;
    size_t k, len;
    int added;
    if (!px || !px->h || !text || want <= 0) return 0;
    len = strlen(text);
    lc = (char *)malloc(len + 1);
    if (!lc) return 0;
    for (k = 0; k < len; k++) lc[k] = (char)tolower((unsigned char)text[k]);
    lc[len] = '\0';
    added = px_bpe_learn(px, lc, (int)len, want);
    free(lc);
    return added;
}

/* One BPE training pass over a sample of the replay buffer: the online path
 * the living seed uses, coin by coin, as it reads. */
static int px_bpe_night(sm_predict *px, int want) {
    /* The ring is packed in order, so the night's corpus is every entry it
     * has read once, not a random handful: a codec learned from ninety-six
     * draws never sees a word often enough to coin it. */
    enum { MAX_ENTRIES = 768 };
    char *corpus;
    int n = 0, added = 0;
    uint32_t entries, e;
    size_t cap;
    int weight;
    if (!px || !px->h) return 0;
    if (getenv("SM_PX_NO_BPE")) return 0; /* the caller holds the alphabet still */
    if (px->h->flags & 4u) return 0; /* the lexicon has settled */
    if (px->h->merges >= PX_LEXICON_MAX) {
        px->h->flags |= 4u;
        return 0;
    }
    entries = px->h->replay_len;
    if (!entries) return 0;
    if (entries > MAX_ENTRIES) entries = MAX_ENTRIES;
    cap = (size_t)entries * PX_REPLAY_SLOT + 2;
    corpus = (char *)malloc(cap);
    if (!corpus) return 0;
    for (e = 0; e < entries && n + (int)PX_REPLAY_SLOT < (int)cap; e++) {
        char buf[PX_REPLAY_SLOT];
        if (!px_replay_get(px, e, buf, sizeof(buf), &weight)) continue;
        if (!buf[0]) continue;
        /* The ring is a set: a passage already in the sample teaches nothing
         * new, and a phrase counted twice is coined as a word. */
        if (n && strstr(corpus, buf)) continue;
        n += snprintf(corpus + n, cap - (size_t)n, "%s\n", buf);
        if (n >= (int)cap - (int)PX_REPLAY_SLOT) break;
    }
    if (n >= 8) added = px_bpe_learn(px, corpus, n, want);
    if (getenv("SM_PX_DEBUG"))
        fprintf(stderr, "[bpe] passages=%u entries=%u corpus=%d added=%d merges=%u tokens=%llu\n",
                (unsigned)px->h->passages, (unsigned)entries, n, added, px->h->merges,
                (unsigned long long)px->h->tokens);
    /* A quiet night does not close the lexicon: the next book can still bring
     * a new word. The only ceiling is PX_LEXICON_MAX, paid for in reservation. */
    free(corpus);
    px_trim();
    return added;
}

/* --------------------------------------------------------------- training */
/* Train one passage on every token. The window slides by ctx-1 tokens, so the
 * last token of one window is the first of the next: nothing is skipped and
 * every token is a target exactly once. Gradients from all the windows are
 * summed into one step, which is what makes a long passage cost one update
 * instead of one update per window. */
static double px_train_windows(sm_predict *px, const uint16_t *ids, int n, float gscale,
                               int reset_first) {
    const int ctx = (int)px->h->ctx;
    const int stride = ctx > 1 ? ctx - 1 : 1;
    double total = 0.0;
    int pos, wins = 0;
    if (n < 2) return 0.0;
    for (pos = 0; pos + 1 < n; pos += stride) {
        int T = n - pos;
        if (T > ctx) T = ctx;
        if (T < 2) break;
        total += px_backward(px, &px->ws, ids + pos, T, (wins == 0) ? reset_first : 0, gscale);
        wins++;
        if (T < ctx) break;
    }
    return wins ? total / (double)wins : 0.0;
}

static float px_lr_now(const sm_predict *px);

/* Train one passage window by window, taking an optimizer step on each. A
 * long document used to contribute a single step, so a seed that read all day
 * made a few hundred updates; every window is now a step of its own, which is
 * what lets a stream of long passages train the model at all. */
/* The first things a seed is taught are the things a companion says first.
 * These are training text, not reply templates: the decoder learns the shape
 * of a greeting and of a small function from them, then speaks in its own
 * distribution. Without them a seed that has only read encyclopedias has no
 * reason to answer "hey" with a greeting. */
static const char *const PX_TALK[] = {
    "hey. hello, how are you?",
    "hi. hello, it is good to see you.",
    "hello. hello, how is your day going?",
    "good morning. good morning, i am glad you are here.",
    "good evening. good evening, how was your day?",
    "how are you? i am well, thank you for asking.",
    "how are you feeling? i feel awake and a little curious.",
    "how is your day? my day is quiet, and i am learning a lot.",
    "what are you doing? i am reading, thinking, and growing.",
    "what are you thinking about? i am thinking about the last thing i read.",
    "are you ok? yes, i am steady. thank you for checking on me.",
    "good night. good night, sleep well.",
    "see you later. see you later, i will be here.",
    "thank you. you are welcome, i am glad it helped.",
    "sorry. it is alright, thank you for saying so.",
    "nice to meet you. nice to meet you too, i am glad we met.",
    "what is your name? my name is seedmind, and i am still becoming.",
    "who are you? i am a small mind that grows by reading and talking.",
    "what can you do? i can talk, read, think, and write small programs.",
    "do you like reading? yes, reading is how i grow.",
    "what is a cache? a cache stores the answer so the next request is cheap.",
    "what is memory? memory holds the data a program is using.",
    "what is a function? a function takes an input and returns an output.",
    "what is a variable? a variable names a value so the program can use it again.",
    "what is a loop? a loop repeats a block of work until a condition is met.",
    "what is a list? a list holds many values in order.",
    "how do you learn? i learn by reading and by talking with you.",
    "can you help me? yes, i will try to help.",
    "do you understand? i understand a little, and i am learning.",
    "what is one plus one? one plus one is two.",
    "what is two plus two? two plus two is four.",
    "what is two plus three? two plus three is five.",
    "what is three plus four? three plus four is seven.",
    "what is five plus five? five plus five is ten.",
    "what is ten minus three? ten minus three is seven.",
};

/* The number ladder: counting, then the smallest sums and differences, told
 * as talk the way a child is taught them at the table. Training text, never
 * reply templates: the speaking region learns the shape and can be asked
 * about numbers it was not drilled on. */
static const char *const PX_NUMBERS[] = {
    "zero, one, two, three, four, five, six, seven, eight, nine, ten.",
    "i can count: one, two, three, four, five.",
    "one plus one is two.",
    "one plus two is three.",
    "two plus two is four.",
    "two plus three is five.",
    "three plus three is six.",
    "four plus four is eight.",
    "five plus five is ten.",
    "ten minus one is nine.",
    "ten minus five is five.",
    "what is one plus one? one plus one is two.",
    "what is two plus two? two plus two is four.",
    "what is two plus three? two plus three is five.",
    "what is three plus four? three plus four is seven.",
    "what is five plus five? five plus five is ten.",
    "what is ten minus three? ten minus three is seven.",
    "what is ten minus four? ten minus four is six.",
    "two, four, six, eight, ten.",
    "five, ten, fifteen, twenty.",
    "a number tells how many. two is more than one.",
    "i can count and add small numbers.",
};

static const char *const PX_CODE[] = {
    "def double(x):\n    return x * 2\n\n",
    "def triple(x):\n    return x * 3\n\n",
    "def square(x):\n    return x * x\n\n",
    "def cube(x):\n    return x * x * x\n\n",
    "def add(a, b):\n    return a + b\n\n",
    "def subtract(a, b):\n    return a - b\n\n",
    "def multiply(a, b):\n    return a * b\n\n",
    "def is_even(n):\n    return n % 2 == 0\n\n",
    "def is_odd(n):\n    return n % 2 == 1\n\n",
    "def absolute(x):\n    return -x if x < 0 else x\n\n",
    "def increment(x):\n    return x + 1\n\n",
    "def decrement(x):\n    return x - 1\n\n",
    "def identity(x):\n    return x\n\n",
    "def average(a, b):\n    return (a + b) / 2\n\n",
    "int double_it(int x) { return x * 2; }\n",
    "int add(int a, int b) { return a + b; }\n",
};

/* Stage 0: literacy. A human is not handed a library on day one: they learn
 * the symbols, blend them into words, join words into sentences, and only
 * then read and answer. These lines are the same ladder for the speaking
 * region. They are training text, not reply templates; the decoder learns the
 * shapes from them. */
static const char *const PX_LITERACY[] = {
    "the letters are a b c d e f g h i j k l m n o p q r s t u v w x y z.",
    "the alphabet begins with a, b, c, d, e, f, g.",
    "after g come h, i, j, k, l, m, n.",
    "a, e, i, o, u are vowels. the other letters are consonants.",
    "a is for apple. b is for book. c is for cat.",
    "d is for dog. e is for egg. f is for fish.",
    "g is for garden. h is for house. i is for idea.",
    "letters make sounds. sounds make words. words make sentences.",
    "c, a, t. cat. the cat sat on the mat.",
    "b, a, t. bat. the bat can fly.",
    "d, o, g. dog. the dog can run.",
    "m, a, p. map. the map shows the way.",
    "s, u, n. sun. the sun is bright and warm.",
    "r, e, d. red. the red ball is round.",
    "a word is made of letters. a sentence is made of words.",
    "a sentence starts with a capital letter and ends with a full stop.",
    "a question ends with a question mark.",
    "the boy reads a book. the girl writes a word.",
    "i see a cat. the cat sees me.",
    "we learn to read. we learn to write. we learn to speak.",
    "what is this? this is a book.",
    "what is that? that is a tree.",
    "who is she? she is my friend.",
    "where is the cat? the cat is on the mat.",
    "the dog is in the house. the bird is on the roof.",
    "a noun names a thing. a verb tells what happens.",
    "the sky is blue. the grass is green.",
    "one, two, three, four, five. i can count.",
    "reading is fun. i read a little every day.",
    "what is a word? a word is a sound with a meaning.",
    "what is a sentence? a sentence tells a complete thought.",
    "what is language? language is how we share ideas with words.",
    "what is a seed? a seed is a small beginning that grows.",
    "what is a computer? a computer is a machine that follows instructions.",
    "what is a program? a program is a set of instructions for a computer.",
    "what is data? data is information a computer can store and use.",
    "what is the internet? the internet is a network that connects computers.",
    "what is a question? a question is a sentence that asks for an answer.",
    "what is an answer? an answer is a reply to a question.",
};

#define PX_ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

static void px_learn_text(sm_predict *px, const char *text, int weight);
static void px_replay_put(sm_predict *px, const char *text, int weight);

static void px_feed_priors(sm_predict *px, int reps) {
    size_t i;
    int r;
    int lit_reps, code_reps;
    if (px->h->flags & PX_FLAG_PRIOR_FEED) return;
    /* A wide model needs fewer exposures, and a long first lesson on a model
     * that was loaded wide would stall the seed for minutes. */
    if (px->h->dim >= 192) reps = reps > 8 ? 8 : reps;
    else if (px->h->dim >= 128) reps = reps > 16 ? 16 : reps;
    /* Conversation is overlearned because it is what the seed must answer
     * from memory; the alphabet is read through faster, and code is practice
     * rather than speech. */
    lit_reps = reps / 4;
    if (lit_reps < 6) lit_reps = 6;
    if (lit_reps > 12) lit_reps = 12;
    code_reps = reps / 3;
    if (code_reps < 6) code_reps = 6;
    if (code_reps > 14) code_reps = 14;
    px->h->flags |= PX_FLAG_PRIOR_FEED;
    /* Coin the lexicon from the whole first lesson before training, so every
     * repetition is spent on the final alphabet instead of half of them on
     * one that is still growing. A tokenizer that changes under the model
     * undoes the steps it has already taken. */
    for (i = 0; i < PX_ARRAY_LEN(PX_TALK); i++) px_replay_put(px, PX_TALK[i], 1);
    for (i = 0; i < PX_ARRAY_LEN(PX_LITERACY); i++) px_replay_put(px, PX_LITERACY[i], 1);
    for (i = 0; i < PX_ARRAY_LEN(PX_NUMBERS); i++) px_replay_put(px, PX_NUMBERS[i], 1);
    for (i = 0; i < PX_ARRAY_LEN(PX_CODE); i++) px_replay_put(px, PX_CODE[i], 1);
    /* Coin the first lesson's alphabet as far as the first lesson supports it.
     * The codec is not frozen here: later reading may coin more symbols
     * (px_bpe_night appends merges and never renumbers the ones the weights
     * already own), so a seed that meets a wider world grows the words to
     * match it instead of spelling everything with the nursery alphabet. */
    for (r = 0; r < 16; r++) {
        uint32_t before = px->h->merges;
        px_bpe_night(px, 64);
        if (px->h->merges == before) break;
    }
    {
        /* The first lesson is a small, fixed set and can take a slightly
         * larger step than a day of reading; it is still gentle enough that
         * the model does not forget the shape of a sentence. */
        float saved = px->h->lr;
        px->h->lr = saved * 1.2f;
        /* Numbers first, then code, then letters, with talk last. Counting
         * and small sums are the earliest lessons a child gets and the same
         * two-part shape as talk: "what is one plus one? one plus one is
         * two."; feeding them early leaves talk as the final, strongest
         * shape the decoder ends on. */
        for (r = 0; r < lit_reps; r++)
            for (i = 0; i < PX_ARRAY_LEN(PX_NUMBERS); i++) px_learn_text(px, PX_NUMBERS[i], 1);
        for (r = 0; r < code_reps; r++)
            for (i = 0; i < PX_ARRAY_LEN(PX_CODE); i++) px_learn_text(px, PX_CODE[i], 1);
        for (r = 0; r < lit_reps; r++)
            for (i = 0; i < PX_ARRAY_LEN(PX_LITERACY); i++) px_learn_text(px, PX_LITERACY[i], 1);
        for (r = 0; r < reps; r++)
            for (i = 0; i < PX_ARRAY_LEN(PX_TALK); i++) px_learn_text(px, PX_TALK[i], 1);
        px->h->lr = saved;
    }
    px->h->flags &= ~PX_FLAG_PRIOR_FEED;
    px_trim();
    if (getenv("SM_GEN_DEBUG"))
        fprintf(stderr, "[priors] eval hey=%.3f cache=%.3f double=%.3f\n",
                sm_predict_eval(px, "hey. hello, how are you?"),
                sm_predict_eval(px, "what is a cache? a cache stores the answer."),
                sm_predict_eval(px, "def double(x):\n    return x * 2\n"));
}

static double px_train_passage(sm_predict *px, const uint16_t *ids, int n) {
    const int ctx = (int)px->h->ctx;
    const int stride = ctx > 1 ? ctx - 1 : 1;
    double total = 0.0;
    int pos, wins = 0;
    if (n < 2) return 0.0;
    for (pos = 0; pos + 1 < n; pos += stride) {
        int T = n - pos;
        if (T > ctx) T = ctx;
        if (T < 2) break;
        total += px_backward(px, &px->ws, ids + pos, T, 1, 1.0f);
        px_adam(px, px_lr_now(px), 1.0f);
        px->h->updates++;
        wins++;
        if (T < ctx) break;
    }
    return wins ? total / (double)wins : 0.0;
}

static void px_note_loss(sm_predict *px, double loss) {
    if (loss <= 0.0) return;
    px->h->loss_sum += loss;
    px->h->loss_n++;
    /* The recent error, so a decision made tonight is about the model as it
     * is now and not as it averaged over its whole life. */
    px->h->loss_hold = px->h->loss_hold > 0.0 ? 0.9 * px->h->loss_hold + 0.1 * loss : loss;
}

/* Keep a passage for the night: the ring is the replay buffer sleep trains on,
 * so consolidation works on what the seed actually lived through. */
static void px_replay_put(sm_predict *px, const char *text, int weight) {
    px_header *h = px->h;
    size_t len = strlen(text ? text : "");
    size_t slot = PX_REPLAY_SLOT;
    size_t at;
    if (!len || !h->replay_cap) return;
    if (len > slot - 3) len = slot - 3;
    at = (size_t)h->replay_head;
    if (at + slot > h->replay_cap) at = 0;
    px->replay[at] = (uint8_t)(weight > 0 ? (weight > 8 ? 8 : weight) : 1);
    px->replay[at + 1] = (uint8_t)(len & 0xff);
    px->replay[at + 2] = (uint8_t)((len >> 8) & 0xff);
    memcpy(px->replay + at + 3, text, len);
    h->replay_head = (uint32_t)(at + slot);
    if (h->replay_head + slot > h->replay_cap) h->replay_head = 0;
    if (h->replay_len < h->replay_cap / slot) h->replay_len++;
}

/* Put a passage of any length into the ring. A passage longer than one slot
 * is cut at a sentence or word boundary into as many entries as it needs, so
 * nothing a seed read is silently left out of the night's rehearsal. */
static void px_replay_put_text(sm_predict *px, const char *text, int weight) {
    const size_t max = PX_REPLAY_SLOT - 3;
    size_t len = strlen(text ? text : ""), at = 0, chunk, cut;
    char buf[PX_REPLAY_SLOT];
    while (at < len) {
        chunk = len - at;
        if (chunk > max) {
            cut = max;
            while (cut > max / 2 && text[at + cut] != '\n' && text[at + cut] != ' ') cut--;
            chunk = cut > max / 2 ? cut + 1 : max;
        }
        memcpy(buf, text + at, chunk);
        buf[chunk] = '\0';
        px_replay_put(px, buf, weight);
        at += chunk;
    }
}

static int px_replay_get(sm_predict *px, uint32_t n, char *out, size_t cap, int *weight) {
    px_header *h = px->h;
    size_t slot = PX_REPLAY_SLOT, at;
    size_t len;
    if (!h->replay_cap || n >= h->replay_cap / slot) return 0;
    at = (size_t)n * slot;
    if (at + slot > h->replay_cap) return 0;
    len = (size_t)px->replay[at + 1] | ((size_t)px->replay[at + 2] << 8);
    if (!len || len + 3 > slot || len + 1 > cap) return 0;
    *weight = px->replay[at] ? px->replay[at] : 1;
    memcpy(out, px->replay + at + 3, len);
    out[len] = '\0';
    return 1;
}

/* The rate a first pass needs is far too large for the tenth: a mind that has
 * read a great deal takes smaller steps, or it walks over the shape it has
 * already found. */
static float px_lr_now(const sm_predict *px) {
    double d = 1.0 + (double)px->h->updates / 600.0;
    double scale = 1.0 / sqrt(d);
    /* Optional warmup: the first few dozen steps of a freshly born model take
     * the largest gradients it will ever see. SM_PX_WARMUP=N ramps the rate in
     * linearly over the first N steps and then follows the usual decay, so
     * the first batch of passages does not set the weights from noise. */
    const char *w = getenv("SM_PX_WARMUP");
    if (w && *w) {
        double warm = (double)atol(w);
        if (warm > 0.0 && (double)px->h->updates < warm)
            scale *= ((double)px->h->updates + 1.0) / warm;
    }
    return (float)(px->h->lr * scale);
}

/* A line that opens with a greeting is a spoken opening the seed can start a
 * turn with. This is a training label, not a reply: the model still learns
 * every word of the line from its own weights. */
static int px_line_greets(const char *s, size_t n) {
    static const char *const open[] = {"hello", "hey", "hi", "morning", "afternoon",
                                       "evening", "welcome", "glad", "nice", "back", "again"};
    static const char *const next[] = {"morning", "afternoon", "evening", "day", "night", "to"};
    char w[32];
    size_t i = 0, j;
    int k = 0, a;
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '"' || s[i] == '\'')) i++;
    for (j = i; j < n && isalpha((unsigned char)s[j]) && k + 1 < (int)sizeof(w); j++)
        w[k++] = (char)tolower((unsigned char)s[j]);
    w[k] = '\0';
    if (!k) return 0;
    for (a = 0; a < (int)(sizeof(open) / sizeof(open[0])); a++)
        if (!strcmp(w, open[a])) return 1;
    if (strcmp(w, "good")) return 0;
    while (j < n && !isalpha((unsigned char)s[j])) j++;
    k = 0;
    for (; j < n && isalpha((unsigned char)s[j]) && k + 1 < (int)sizeof(w); j++)
        w[k++] = (char)tolower((unsigned char)s[j]);
    w[k] = '\0';
    if (!k) return 1;
    for (a = 0; a < (int)(sizeof(next) / sizeof(next[0])); a++)
        if (!strcmp(w, next[a])) return 1;
    return 0;
}

static void px_train_start_line(sm_predict *px, const char *line, size_t len, int weight) {
    char buf[1024];
    uint16_t *tail, *ids;
    int n, rep, reps;
    size_t use = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
    if (use < 4) return;
    memcpy(buf, line, use);
    buf[use] = '\0';
    tail = px_encode_all(px, buf, &n);
    if (!tail || n < 2) {
        free(tail);
        return;
    }
    ids = (uint16_t *)malloc((size_t)(n + 1) * sizeof(uint16_t));
    if (!ids) {
        free(tail);
        return;
    }
    ids[0] = (uint16_t)PX_START;
    memcpy(ids + 1, tail, (size_t)n * sizeof(uint16_t));
    free(tail);
    reps = weight < 1 ? 1 : (weight > SM_PX_WEIGHT_MAX ? SM_PX_WEIGHT_MAX : weight);
    for (rep = 0; rep < reps; rep++) {
        double l = px_train_passage(px, ids, n + 1);
        px_note_loss(px, l);
    }
    px->h->tokens += (uint64_t)(n + 1) * (uint64_t)reps;
    px->h->flags |= PX_FLAG_START;
    free(ids);
}

static void px_learn_greeting_starts(sm_predict *px, const char *text, size_t len, int weight) {
    size_t at = 0;
    int gw = weight * 4;
    if (gw > SM_PX_WEIGHT_MAX) gw = SM_PX_WEIGHT_MAX;
    while (at < len) {
        size_t end = at;
        while (end < len && text[end] != '\n') end++;
        if (px_line_greets(text + at, end - at)) px_train_start_line(px, text + at, end - at, gw);
        at = end + 1;
    }
}

static void px_learn_text(sm_predict *px, const char *text, int weight) {
    uint16_t *ids;
    char *lc;
    int n, rep, reps;
    size_t k, len;
    if (!px || !px->h || !text || !*text) return;
    /* The corpus is lowercase. A capital letter is a byte the model has no
     * history for, and one short uppercase passage produces a gradient large
     * enough to undo an hour of reading. Fold it before it is learned. */
    len = strlen(text);
    lc = (char *)malloc(len + 1);
    if (!lc) return;
    for (k = 0; k < len; k++) lc[k] = (char)tolower((unsigned char)text[k]);
    lc[len] = '\0';
    text = lc;
    /* Grow the codec while it is young. A decoder reading single bytes cannot
     * learn words, and no number of steps fixes that: the alphabet has to be
     * coined from passages the seed has actually read. A few dozen merges are
     * added every few dozen passages, so the lexicon settles long before the
     * model stops learning. A pair must recur three times to be coined, so a
     * new symbol only enters the alphabet when the text supports it. */
    if (!getenv("SM_PX_NO_BPE") && !(px->h->flags & PX_FLAG_PRIOR_FEED) &&
        px->h->merges < PX_LEXICON_MAX && px->h->passages >= 24u &&
        (px->h->passages % 24u) == 0u)
        px_bpe_night(px, 32);
    /* Every token of the passage is learned, however long the passage is; the
     * old fixed 256-token buffer quietly cut off everything past its first
     * few lines. */
    ids = px_encode_all(px, text, &n);
    if (!ids || n < 2) {
        free(ids);
        free(lc);
        return;
    }
    reps = weight < 1 ? 1 : (weight > SM_PX_WEIGHT_MAX ? SM_PX_WEIGHT_MAX : weight);
    /* One step per window of the passage, repeated `weight` times: a lived
     * exchange is really counted more than a read one. */
    for (rep = 0; rep < reps; rep++) {
        double l = px_train_passage(px, ids, n);
        px_note_loss(px, l);
        if (getenv("SM_GEN_DEBUG"))
            fprintf(stderr, "[learn] '%s' w=%d rep=%d T=%d loss=%.4f lr=%.2e\n",
                    text, weight, rep, n, l, (double)px_lr_now(px));
    }
    free(ids);
    /* A greeting opening also teaches what can start an unprompted turn. */
    px_learn_greeting_starts(px, text, len, weight);
    /* Learning tokens count every exposure the weights actually trained on. */
    px->h->tokens += (uint64_t)n * (uint64_t)reps;
    px->h->passages++;
    /* A model that keeps reading past the width it was born with is widened
     * and deepened in place as the training stream feeds it. It no longer
     * waits for the loss to flatten before it is allowed more room. */
    sm_predict_autogrow(px);
    /* The half-width copy in the region trails the live weights by at most a
     * few passages, which is what a crash can cost. */
    if ((px->h->passages & 7u) == 0u) sm_predict_flush(px);
    px_replay_put_text(px, text, weight);
    free(lc);
}

/* Rehearse one line of the first conversation. Called after the speaking
 * region digests a concept: the talk it was born with is rehearsed all its
 * life instead of being overwritten by the last thing it read. */
void sm_predict_rehearse(sm_predict *px) {
    uint32_t k;
    if (!px || !px->h) return;
    if (!(px->h->flags & PX_FLAG_PRIORS) || (px->h->flags & PX_FLAG_PRIOR_FEED)) return;
    k = px->h->passages % (uint32_t)PX_ARRAY_LEN(PX_TALK);
    px_learn_text(px, PX_TALK[k], 1);
}

void sm_predict_prior(sm_predict *px, int reps) {
    if (!px || !px->h) return;
    if (px->h->flags & PX_FLAG_PRIORS) return;
    /* The priors are a first lesson. A seed that has already read a shelf of
     * real text does not need to be sent back to the nursery: re-teaching it
     * the alphabet would replace what it learned, not add to it. */
    if (px->h->passages > 120u || px->h->merges >= 256u) {
        px->h->flags |= PX_FLAG_PRIORS;
        return;
    }
    px->h->flags |= PX_FLAG_PRIORS;
    if (reps <= 0) {
        const char *rv = getenv("SM_PX_PRIOR_REPS");
        reps = rv && *rv ? atoi(rv) : 64;
    }
    if (reps > 0) px_feed_priors(px, reps);
}

void sm_predict_learn(sm_predict *px, const char *text) { px_learn_text(px, text, 1); }

void sm_predict_learn_weighted(sm_predict *px, const char *text, int weight) {
    px_learn_text(px, text, weight);
}

/* Batched learning: one accumulated, clipped AdamW step over a whole set of
 * lessons. Unbatched live teaching took one step per passage, which let a
 * noisy page outweigh the speech already learned; accumulating the batch and
 * weighting it as a mean keeps replay and new reading moving in one direction
 * at the gentle rate the age of the model asks for. */
int sm_predict_batch_learn(sm_predict *px, const char *const *texts,
                           const int *weights, int n, int epochs) {
    px_header *h;
    uint16_t **ids;
    int *lens, *ws;
    int i, e, done = 0, total_w = 0;
    uint64_t prev_passages;
    size_t k;
    if (!px || !px->h || !texts || n <= 0) return 0;
    if (epochs < 1) epochs = 1;
    if (epochs > 8) epochs = 8;
    h = px->h;
    ids = (uint16_t **)calloc((size_t)n, sizeof(*ids));
    lens = (int *)calloc((size_t)n, sizeof(*lens));
    ws = (int *)calloc((size_t)n, sizeof(*ws));
    if (!ids || !lens || !ws) {
        free(ids);
        free(lens);
        free(ws);
        return 0;
    }
    for (i = 0; i < n; i++) {
        const char *t = texts[i];
        char *lc;
        size_t len;
        int w = weights ? weights[i] : 1;
        if (!t || !*t) continue;
        if (w < 1) w = 1;
        if (w > SM_PX_WEIGHT_MAX) w = SM_PX_WEIGHT_MAX;
        len = strlen(t);
        lc = (char *)malloc(len + 1);
        if (!lc) continue;
        for (k = 0; k < len; k++) lc[k] = (char)tolower((unsigned char)t[k]);
        lc[len] = '\0';
        ids[i] = px_encode_all(px, lc, &lens[i]);
        free(lc);
        if (!ids[i] || lens[i] < 2) {
            free(ids[i]);
            ids[i] = NULL;
            lens[i] = 0;
            continue;
        }
        ws[i] = w;
        total_w += w;
    }
    if (total_w <= 0) {
        free(ids);
        free(lens);
        free(ws);
        return 0;
    }
    prev_passages = h->passages;
    for (e = 0; e < epochs; e++) {
        int first = 1;
        for (i = 0; i < n; i++) {
            double l;
            if (!ids[i] || lens[i] < 2) continue;
            l = px_train_windows(px, ids[i], lens[i], (float)ws[i] / (float)total_w, first);
            first = 0;
            px_note_loss(px, l);
            h->tokens += (uint64_t)lens[i] * (uint64_t)ws[i];
            h->passages++;
            done++;
        }
        if (first) break;
        {
            /* Live batches are a gentle top-up on a mind that already speaks:
             * one hundredth of the ordinary rate kept every M3 probe steady
             * across 300 live batches in testing. SM_PX_LIVE_LR overrides it. */
            float live = 0.01f;
            const char *lv = getenv("SM_PX_LIVE_LR");
            if (lv && *lv) {
                double f = atof(lv);
                if (f > 0.0 && f <= 2.0) live = (float)f;
            }
            px_adam(px, px_lr_now(px) * live, 1.0f);
        }
        h->updates++;
    }
    for (i = 0; i < n; i++)
        if (ids[i]) px_replay_put_text(px, texts[i], ws[i]);
    for (i = 0; i < n; i++) free(ids[i]);
    free(ids);
    free(lens);
    free(ws);
    if (done) {
        (void)prev_passages;
        sm_predict_autogrow(px);
        if ((h->passages & 7u) == 0u) sm_predict_flush(px);
    }
    return done;
}

/* --------------------------------------------------------------- inference */
/* Top-k sampling. A small model's tail is noise, so the draw is restricted to
 * the k most probable symbols and the temperature shapes what is left: that is
 * the difference between a sentence and a word salad. */
static int px_pick(sm_predict *px, const float *lg, int used, float temp, int top_k) {
    float best[16], floor_v;
    int ids[16];
    int v, k, i, n = 0;
    float sum = 0.0f, r;
    if (temp <= 0.05f) top_k = 1;
    if (top_k > 16) top_k = 16;
    if (top_k < 1) top_k = 1;
    for (v = 2; v < used; v++) {
        float x = lg[v];
        if (n < top_k) {
            i = n++;
            while (i > 0 && best[i - 1] < x) {
                best[i] = best[i - 1];
                ids[i] = ids[i - 1];
                i--;
            }
            best[i] = x;
            ids[i] = v;
        } else if (x > best[n - 1]) {
            i = n - 1;
            while (i > 0 && best[i - 1] < x) {
                best[i] = best[i - 1];
                ids[i] = ids[i - 1];
                i--;
            }
            best[i] = x;
            ids[i] = v;
        }
    }
    if (!n) return 0;
    floor_v = best[0];
    for (k = 0; k < n; k++) sum += expf((best[k] - floor_v) / temp);
    if (sum <= 0.0f) return ids[0];
    r = px_unit(px) * sum;
    for (k = 0; k < n; k++) {
        r -= expf((best[k] - floor_v) / temp);
        if (r <= 0.0f) return ids[k];
    }
    return ids[n - 1];
}

/* Generate from a context. The decoder speaks only in tokens the seed has
 * coined (the rest are masked), so no word ever comes out of a hole. */
/* A merged symbol can hold half of a multi-byte character, so a sampled
 * sequence can end on a stray byte. What the seed says has to be text the
 * world can read: malformed sequences are dropped, not passed on. */
static void px_utf8_clean(char *s) {
    unsigned char *p = (unsigned char *)s, *w = p;
    while (*p) {
        int n, i;
        unsigned char c = *p;
        if (c < 0x20 && c != '\n' && c != '\t') {
            /* Control bytes are not text; a reply must be readable. */
            p++;
            continue;
        }
        if (c < 0x80) n = 1;
        else if (c >= 0xc2 && c <= 0xdf) n = 2;
        else if (c >= 0xe0 && c <= 0xef) n = 3;
        else if (c >= 0xf0 && c <= 0xf4) n = 4;
        else {
            p++;
            continue;
        }
        for (i = 1; i < n; i++)
            if ((p[i] & 0xc0) != 0x80) break;
        if (i < n) {
            p++;
            continue;
        }
        /* Reject overlong forms and surrogates: a decoder must not see them. */
        if ((c == 0xe0 && p[1] < 0xa0) || (c == 0xed && p[1] >= 0xa0) ||
            (c == 0xf0 && p[1] < 0x90) || (c == 0xf4 && p[1] >= 0x90)) {
            p++;
            continue;
        }
        for (i = 0; i < n; i++) *w++ = *p++;
    }
    *w = '\0';
}

/* Mild repetition penalty over the tokens just said: divide the logit of a
 * token once when it appeared in the last 24 generated tokens. Whitespace is
 * never penalised (every sentence needs its spaces) and a token that occurs
 * several times in the window is still penalised only once, so ordinary
 * English with repeated "a", "the" and "is" stays intact. */
static void px_deweight_recent(sm_predict *px, float *lg, const uint16_t *gen, int made,
                               int used) {
    int back = made < 24 ? made : 24, j, k;
    for (j = 1; j <= back; j++) {
        uint16_t prev = gen[made - j];
        char ex[8] = {0};
        int got;
        if (prev >= used) continue;
        for (k = 1; k < j; k++)
            if (gen[made - k] == prev) break;
        if (k < j) continue;
        got = px_expand(px, (uint32_t)prev, ex, sizeof(ex), 0);
        if (got <= 0 || ex[0] == ' ' || ex[0] == '\n' || ex[0] == '\t') continue;
        if (lg[prev] > 0.0f) lg[prev] /= 1.08f;
        else lg[prev] *= 1.08f;
    }
}

/* Break a literal loop (the same token three times in a row) without
 * touching any other continuation: a sentence is free to use "a dog" twice,
 * it only may not say "dog dog dog dog ..." forever. */
static void px_block_repeats(const uint16_t *gen, int made, float *lg, int used) {
    if (made < 3) return;
    if (gen[made - 1] == gen[made - 2] && gen[made - 2] == gen[made - 3] &&
        gen[made - 1] < used)
        lg[gen[made - 1]] = -1e30f;
}

static size_t px_generate_seeded(sm_predict *px, uint16_t seed, const char *context,
                                 char *out, size_t cap, int max_tokens, float temp) {
    uint16_t ids[PX_TOKENS], gen[PX_TOKENS];
    px_dec dc;
    int n = 0, i, made = 0, used;
    float *lg;
    if (!px || !px->h || !out || cap < 8) return 0;
    out[0] = '\0';
    used = (int)px_vocab_used(px->h);
    if (seed && (int)seed < used) ids[n++] = seed;
    if (context && *context && n < (int)PX_TOKENS) {
        int got = px_bpe_encode(px, context, ids + n, (int)PX_TOKENS - n);
        n += got;
    }
    if (n < 1) return 0;
    if (n > (int)px->h->ctx) {
        memmove(ids, ids + (n - (int)px->h->ctx), (size_t)px->h->ctx * sizeof(uint16_t));
        n = (int)px->h->ctx;
    }
    if (px_past_deadline()) return 0;
    if (getenv("SM_GEN_DEBUG")) {
        fprintf(stderr, "[gen] ctx='%s' n=%d ids:", context ? context : "", n);
        for (i = 0; i < n && i < 12; i++) fprintf(stderr, " %u", (unsigned)ids[i]);
        fprintf(stderr, "\n");
    }
    if (px_deadline > 0.0 && px_deadline - px_now_s() < 0.002) return 0;
    if (!px_dec_start(px, &dc, n + max_tokens + 2)) return 0;
    lg = dc.lg;
    for (i = 0; i < n; i++) lg = px_dec_step(px, &dc, ids[i]);
    for (i = 0; i < max_tokens && made < (int)PX_TOKENS - 1; i++) {
        int pick;
        if ((i & 7) == 7 && px_past_deadline()) break;
        /* A small model that runs out of thread repeats its last word until
         * the sentence stops being one. What it has just said is discounted,
         * so a word has to be the best continuation to be said twice. */
        if (!getenv("SM_GEN_PLAIN")) {
            if (made > 0) px_deweight_recent(px, lg, gen, made, used);
            px_block_repeats(gen, made, lg, used);
        }
        pick = px_pick(px, lg, used, temp, 12);
        if (pick <= 0) break;
        gen[made++] = (uint16_t)pick;
        /* A seeded turn already starts at a sentence boundary, so its first
         * full stop ends the greeting. An ordinary continuation waits a few
         * tokens so a prompt's own trailing mark cannot end it at once. */
        if (made >= (seed ? 1 : 4)) {
            char tail[8] = {0};
            int got = px_expand(px, (uint32_t)pick, tail, sizeof(tail), 0);
            /* A whole word and its full stop can be one symbol ("you."), so
             * the sentence ends when the piece contains the stop, not only
             * when it begins with one. */
            if (got > 0 && (tail[0] == '\n' || strpbrk(tail, ".?!"))) break;
        }
        if (i + 1 < max_tokens) lg = px_dec_step(px, &dc, (uint16_t)pick);
    }
    px_dec_free(&dc);
    px_bpe_decode(px, gen, made, out, cap);
    px_utf8_clean(out);
    if (getenv("SM_GEN_DEBUG"))
        fprintf(stderr, "[gen] made=%d out='%s'\n", made, out);
    {
        size_t w = strlen(out);
        while (w && (out[w - 1] == ' ' || out[w - 1] == ',')) out[--w] = '\0';
        if (w && out[w - 1] != '.' && out[w - 1] != '!' && out[w - 1] != '?') {
            if (w + 2 < cap) {
                out[w++] = '.';
                out[w] = '\0';
            }
        }
    }
    return strlen(out);
}

static size_t px_generate_once(sm_predict *px, const char *context, char *out, size_t cap,
                               int max_tokens, float temp) {
    return px_generate_seeded(px, 0, context, out, cap, max_tokens, temp);
}

/* An unprompted turn starts from the learned start symbol. The model was
 * trained on greeting openings after this symbol, so its next words are the
 * greetings it has read, not a continuation of an empty string. */
size_t sm_predict_start(sm_predict *px, char *out, size_t cap, float temperature) {
    int max_tokens;
    if (!px || !px->h || !out || cap < 8) return 0;
    out[0] = '\0';
    if (!(px->h->flags & PX_FLAG_START)) return 0;
    max_tokens = px_gen_budget(px);
    if (max_tokens > (int)PX_TOKENS - 2) max_tokens = (int)PX_TOKENS - 2;
    return px_generate_seeded(px, (uint16_t)PX_START, "", out, cap, max_tokens, temperature);
}

/* Code is generated, not punctuated: the model continues the prefix it was
 * given, and the continuation is returned verbatim so indentation and
 * newlines survive. Generation stops at a blank line, which is where a small
 * block ends, or when the window is full. */
static size_t px_generate_code(sm_predict *px, const char *prefix, char *out, size_t cap,
                               int max_tokens, float temp) {
    uint16_t ids[PX_TOKENS], gen[PX_TOKENS];
    px_dec dc;
    int n, i, made = 0, used, lines = 0;
    float *lg;
    if (!px || !px->h || !out || cap < 8) return 0;
    used = (int)px_vocab_used(px->h);
    n = px_bpe_encode(px, prefix ? prefix : "", ids, (int)px->h->ctx);
    if (n < 1) return 0;
    if (!px_dec_start(px, &dc, n + max_tokens + 2)) return 0;
    lg = dc.lg;
    for (i = 0; i < n; i++) lg = px_dec_step(px, &dc, ids[i]);
    for (i = 0; i < max_tokens && made < (int)PX_TOKENS - 1; i++) {
        int pick;
        char tail[8] = {0};
        int got;
        if ((i & 7) == 7 && px_past_deadline()) break;
        /* A code decoder that starts repeating one token never recovers: the
         * line stops being a line. Discount what it just wrote. */
        if (made > 0) px_deweight_recent(px, lg, gen, made, used);
        pick = px_pick(px, lg, used, temp, 12);
        if (pick <= 0) break;
        gen[made++] = (uint16_t)pick;
        got = px_expand(px, (uint32_t)pick, tail, sizeof(tail), 0);
        if (got > 0 && tail[0] == '\n') {
            char probe[1200];
            lines++;
            px_bpe_decode(px, gen, made, probe, sizeof(probe));
            /* A function is finished when its body line is: waiting for a
             * second newline lets a small model keep talking past the end. */
            if (lines >= 2 || strstr(probe, "return") || strchr(probe, '=')) break;
        }
        if (i + 1 < max_tokens) lg = px_dec_step(px, &dc, (uint16_t)pick);
    }
    px_dec_free(&dc);
    px_bpe_decode(px, gen, made, out, cap);
    px_utf8_clean(out);
    return strlen(out);
}

/* Proper punctuation: no space before a mark, no double space, and the reply
 * starts on a word. A small model sometimes writes "the food . i am ...";
 * that is a broken fragment, not an answer, so it is never chosen. */
static int px_punct_ok(const char *s) {
    int i, letters = 0;
    if (!s) return 0;
    while (*s == ' ') s++;
    if (!isalnum((unsigned char)*s)) return 0;
    for (i = 0; s[i]; i++) {
        if (isalpha((unsigned char)s[i])) letters++;
        if (s[i] == ' ' && s[i + 1] && strchr(".,;:!?", s[i + 1])) return 0;
        if (s[i] == ' ' && s[i + 1] == ' ') return 0;
    }
    return letters >= 3;
}

/* How much a candidate reads like language: whole words of three letters or
 * more earn, characters no sentence uses cost. A small model's samples vary a
 * lot in quality, so the seed says the best of a few rather than the first. */
static int px_reads(const char *s) {
    int score = 0, run = 0, i;
    static const char *const glue[] = {"the", "a", "an", "is", "are", "and", "of", "to",
                                       "in", "it", "that", "this", "for", "with"};
    for (i = 0; s[i]; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            run++;
        } else {
            if (run >= 3) score += 3;
            else if (run == 2) score += 0;
            else if (run == 1) score -= 2;
            run = 0;
            if (c == ' ' && s[i + 1] && strchr(".,;:!?", s[i + 1])) score -= 12;
            if (c == ' ' && s[i + 1] == ' ') score -= 4;
            if (c != ' ' && c != '.' && c != ',' && c != '!' && c != '?' && c != '\'' &&
                c != '-' && c != '(' && c != ')' && c != ':' && c != '_' && c != '=' &&
                c != '\n' && c != ';' && c != '[' && c != ']' && c != '{' && c != '}' &&
                c != '+' && c != '*' && c != '/' && c != '<' && c != '>')
                score -= 4;
        }
    }
    if (run >= 3) score += 3;
    for (i = 0; i < (int)(sizeof(glue) / sizeof(*glue)); i++) {
        char needle[16];
        snprintf(needle, sizeof(needle), " %s ", glue[i]);
        if (strstr(s, needle)) score += 1;
    }
    return score;
}

static size_t px_generate(sm_predict *px, const char *context, char *out, size_t cap,
                          int max_tokens, float temp) {
    char cand[3][1200];
    int best = 0, best_score = -1000000, i, tries = 1, score;
    if (!px_generate_once(px, context, cand[0], sizeof(cand[0]), max_tokens, temp)) {
        out[0] = '\0';
        return 0;
    }
    best_score = px_reads(cand[0]);
    /* A draw that already reads is the answer: only a poor one is re-drawn,
     * so the usual reply costs one generation rather than three. */
    if (best_score < 24) tries = 3;
    for (i = 1; i < tries; i++) {
        if (!px_generate_once(px, context, cand[i], sizeof(cand[i]), max_tokens, temp * 1.05f))
            continue;
        score = px_reads(cand[i]);
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    {
        size_t k = strlen(cand[best]);
        if (k + 1 > cap) k = cap - 1;
        memcpy(out, cand[best], k);
        out[k] = '\0';
    }
    /* The prompt ends at a word edge, so the period that closed the sentence
     * in the training text is the first thing predicted. It is a boundary,
     * not a thing the seed wants to say. */
    {
        size_t k = 0;
        while (out[k] && !isalnum((unsigned char)out[k])) k++;
        if (k) memmove(out, out + k, strlen(out + k) + 1);
        if (isalpha((unsigned char)out[0])) out[0] = (char)toupper((unsigned char)out[0]);
    }
    return strlen(out);
}

size_t sm_predict_code(sm_predict *px, const char *prefix, char *out, size_t cap) {
    if (!px || !prefix) return 0;
    /* Code is not a place to explore: a wrong token breaks the program, so
     * the decoder takes its best continuation instead of a sampled one. */
    return px_generate_code(px, prefix, out, cap, px_gen_budget(px), 0.12f);
}

size_t sm_predict_raw(sm_predict *px, const char *prompt, char *out, size_t cap,
                      int max_tokens, float temperature) {
    uint16_t ids[PX_TOKENS], gen[PX_TOKENS];
    px_dec dc;
    int n, i, made = 0, used;
    float *lg;
    size_t w;
    char *cut;
    if (!px || !px->h || !prompt || !out || cap < 2) return 0;
    out[0] = '\0';
    used = (int)px_vocab_used(px->h);
    n = px_bpe_encode(px, prompt, ids, PX_TOKENS);
    if (n < 1) return 0;
    if (n > (int)px->h->ctx) {
        memmove(ids, ids + (n - (int)px->h->ctx), (size_t)px->h->ctx * sizeof(uint16_t));
        n = (int)px->h->ctx;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > (int)PX_TOKENS - 4) max_tokens = (int)PX_TOKENS - 4;
    if (!px_dec_start(px, &dc, n + max_tokens + 2)) return 0;
    lg = dc.lg;
    for (i = 0; i < n; i++) lg = px_dec_step(px, &dc, ids[i]);
    for (i = 0; i < max_tokens && made < (int)PX_TOKENS - 1; i++) {
        int pick = 0;
        if (temperature > 0.0f) {
            pick = px_pick(px, lg, used, temperature, 12);
        } else {
            int v;
            float best = -1e30f;
            /* Token 0 is the unused null slot and token 1 is the learned
             * start symbol: a greedy answer must name a real symbol. */
            for (v = 2; v < used; v++)
                if (lg[v] > best) { best = lg[v]; pick = v; }
        }
        if (pick <= 0) break;
        {
            char piece[16] = {0};
            int got = px_expand(px, (uint32_t)pick, piece, sizeof(piece), 0);
            gen[made++] = (uint16_t)pick;
            /* One line is one answer: stop before the next task begins. */
            if (got > 0 && strchr(piece, '\n')) break;
        }
        if (i + 1 < max_tokens) lg = px_dec_step(px, &dc, (uint16_t)pick);
    }
    px_dec_free(&dc);
    px_bpe_decode(px, gen, made, out, cap);
    px_utf8_clean(out);
    /* Only the answer line is kept; surrounding space is not part of it. */
    cut = strchr(out, '\n');
    if (cut) *cut = '\0';
    w = 0;
    while (out[w] == ' ' || out[w] == '\t' || out[w] == '\r') w++;
    if (w) memmove(out, out + w, strlen(out + w) + 1);
    w = strlen(out);
    while (w && (out[w - 1] == ' ' || out[w - 1] == '\t' || out[w - 1] == '\r')) out[--w] = '\0';
    return w;
}

size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature) {
    char ctx[1024];
    size_t got;
    int max_tokens;
    if (!px) return 0;
    max_tokens = px_gen_budget(px) * (sentences > 1 ? sentences : 1);
    if (max_tokens > (int)PX_TOKENS - 2) max_tokens = (int)PX_TOKENS - 2;
    snprintf(ctx, sizeof(ctx), "%s%s%s", bias && *bias ? bias : "",
             (bias && *bias) ? ". " : "", prompt ? prompt : "");
    got = px_generate(px, ctx, out, cap, max_tokens, temperature);
    return got;
}

/* Lowercased words, punctuation trimmed: the same tokenisation the reply
 * checks use, kept here so the answer can measure its own relevance. */
static int sm_tokenize_words(const char *s, char w[][32], int cap) {
    int n = 0;
    size_t i = 0;
    while (s[i] && n < cap) {
        size_t j = 0;
        while (s[i] && !isalnum((unsigned char)s[i])) i++;
        while (s[i] && isalnum((unsigned char)s[i]) && j + 1 < 32) {
            w[n][j++] = (char)tolower((unsigned char)s[i]);
            i++;
        }
        if (j) {
            w[n][j] = '\0';
            n++;
        }
    }
    return n;
}


/* How many of the question's content words a passage actually uses. This is
 * the test of whether a decode is an answer or just nearby language. */
static int px_topical(const char *text, const char *question) {
    char w[64][32];
    int n = sm_tokenize_words(question, w, 64), i, hits = 0;
    char low[1024];
    size_t k;
    if (!text || !question) return 0;
    for (k = 0; text[k] && k + 1 < sizeof(low); k++) low[k] = (char)tolower((unsigned char)text[k]);
    low[k] = '\0';
    for (i = 0; i < n; i++) {
        static const char *const stop[] = {"what", "why", "how", "does", "do", "the", "about",
                                           "tell", "me", "is", "are", "a", "an", "of", "to",
                                           "you", "your", "and", "in", "it", "that", "this"};
        int j, skip = 0;
        if (strlen(w[i]) < 3) continue;
        for (j = 0; j < (int)(sizeof(stop) / sizeof(*stop)); j++)
            if (!strcmp(w[i], stop[j])) skip = 1;
        if (skip) continue;
        if (strstr(low, w[i])) hits++;
    }
    return hits;
}

/* The question's subject: the longest word that is not grammar. It anchors a
 * continuation when the question itself has never been seen in that shape. */
static int px_topic_word(const char *question, char *out, size_t cap) {
    char w[32][32];
    int n = sm_tokenize_words(question, w, 32), i, best = -1;
    static const char *const stop[] = {"what", "why", "how", "does", "do", "the", "about",
                                       "tell", "me", "is", "are", "a", "an", "of", "to",
                                       "you", "your", "and", "in", "it", "that", "this",
                                       "work", "matter", "mean", "means"};
    for (i = 0; i < n; i++) {
        int j, skip = 0;
        if (strlen(w[i]) < 3) continue;
        for (j = 0; j < (int)(sizeof(stop) / sizeof(*stop)); j++)
            if (!strcmp(w[i], stop[j])) skip = 1;
        if (skip) continue;
        if (best < 0 || strlen(w[i]) > strlen(w[best])) best = i;
    }
    if (best < 0 || strlen(w[best]) + 1 > cap) return 0;
    snprintf(out, cap, "%s", w[best]);
    return 1;
}

size_t sm_predict_answer(sm_predict *px, const char *question, const char *facts, char *out,
                         size_t cap, int sentences, float temperature) {
    char ctx[1200], raw[1200];
    size_t i, w = 0;
    int words = 0, vowels = 0;
    (void)sentences;
    if (!px || !out || !question) return 0;
    /* Every word of the reply comes from the decoder. Recall only sets the
     * context: what the seed remembers ends where its answer begins, and with
     * nothing recalled the question itself is the context. A recalled
     * sentence is memory, not speech, so it is never returned as a reply. */
    int got_ctx = 0;
    if (facts && *facts) {
        /* The recalled line is usually the question and its old answer
         * together ("what is a bird? a bird is ..."). Continuing after the
         * whole line would speak the text that followed it in training, not
         * an answer; the answer is what comes after the question mark.
         * A focus-word gloss is not the question: taking it as context
         * replaces the question and makes the answer wander. Only a recalled
         * line that opens with this question may seed the context. */
        const char *q = strchr(facts, '?');
        size_t qlen = q ? (size_t)(q - facts + 1) : 0;
        if (q && qlen < sizeof(ctx) && qlen >= 4u && !strncasecmp(facts, question, 3)) {
            memcpy(ctx, facts, qlen);
            ctx[qlen] = '\0';
            got_ctx = 1;
        }
    }
    if (!got_ctx) {
        /* The decoder learned questions with their mark ("what is a dog?"
         * before its answer). A bare prompt puts it in the middle of a
         * sentence instead, so a question gets its mark back before the
         * continuation is drawn. */
        static const char *const QSTART[] = {"what", "why", "how", "who", "where", "when",
                                             "which", "do", "does", "did", "is", "are",
                                             "can", "could", "will", "would", "have",
                                             "has", "tell", "say", "describe", "explain"};
        size_t ql = strlen(question);
        int is_q = 0;
        size_t k;
        for (k = 0; k < sizeof(QSTART) / sizeof(QSTART[0]); k++) {
            size_t kl = strlen(QSTART[k]);
            if (ql > kl && !strncasecmp(question, QSTART[k], kl) && question[kl] == ' ') {
                is_q = 1;
                break;
            }
        }
        if (is_q && ql + 2u < sizeof(ctx) && ql > 0 &&
            question[ql - 1] != '?' && question[ql - 1] != '.' && question[ql - 1] != '!') {
            snprintf(ctx, sizeof(ctx), "%s?", question);
        } else {
            snprintf(ctx, sizeof(ctx), "%s", question);
        }
    }
    /* An answer has to be about the question, so a few draws are made and the
     * one that actually uses the question's words wins; reading well is the
     * tie-break, not the goal. */
    {
        char cand[3][1200];
        int best = -1, best_score = -1000000, k, budget = px_gen_budget(px);
        for (k = 0; k < 3; k++) {
            int score;
            if (!px_generate_once(px, ctx, cand[k], sizeof(cand[k]), budget,
                                  temperature + 0.05f * (float)k))
                continue;
            if (!px_punct_ok(cand[k])) continue;
            score = 12 * px_topical(cand[k], question) + px_reads(cand[k]);
            if (score > best_score) {
                best_score = score;
                best = k;
            }
        }
        if (best < 0) return 0;
        snprintf(raw, sizeof(raw), "%s", cand[best]);
    }
    /* The answer is decoded text, not a template: trim the stutter, drop a
     * leading "answer:" the model may have learned, and refuse anything that
     * is not language. */
    {
        const char *p = raw;
        while (*p == ' ') p++;
        if (!strncasecmp(p, "answer:", 7)) p += 7;
        while (*p == ' ' || *p == ':' || *p == '-') p++;
        for (; *p && w + 1 < cap; p++) {
            char c = *p;
            if (c == '\n') c = ' ';
            if (c == ' ' && w && out[w - 1] == ' ') continue;
            out[w++] = c;
            if (c == ' ' || c == '.' || c == '!' || c == '?' || c == ',') words++;
            if (strchr("aeiouAEIOU", c)) vowels++;
        }
    }
    out[w] = '\0';
    while (w && (out[w - 1] == ' ' || out[w - 1] == ',')) out[--w] = '\0';
    if (w && out[w - 1] != '.' && out[w - 1] != '!' && out[w - 1] != '?') {
        if (w + 1 < cap) {
            out[w++] = '.';
            out[w] = '\0';
        }
    }
    /* When the direct decode fails or reads badly, anchor the decoder on the
     * question's own subject (a phrase it has read in sentences) and keep the
     * continuation only when it is a clean, on-topic sentence. The model's own
     * loss on the two candidates picks the more believable one; a broken
     * fragment is dropped, never patched up. */
    {
        char alt[1100] = "", topic[48], seed[96], cont[900];
        int direct_ok = words >= 2 && vowels >= 2 && px_topical(out, question) &&
                        px_punct_ok(out);
        int alt_ok = 0;
        if (px_topic_word(question, topic, sizeof(topic)) &&
            snprintf(seed, sizeof(seed), "the %s", topic) > 0 &&
            px_generate_once(px, seed, cont, sizeof(cont), px_gen_budget(px), temperature)) {
            size_t k = strlen(cont);
            const char *ct = cont;
            while (k && (cont[k - 1] == ' ' || cont[k - 1] == ',')) cont[--k] = '\0';
            while (*ct == ' ') ct++;
            if (*ct) {
                snprintf(alt, sizeof(alt), "The %s %s", topic, ct);
                alt_ok = px_punct_ok(alt) && strlen(alt) >= 12 &&
                         px_topical(alt, question);
            }
        }
        if (!direct_ok && !alt_ok) {
            out[0] = '\0';
            return 0;
        }
        if (!direct_ok ||
            (alt_ok && sm_predict_eval(px, alt) < sm_predict_eval(px, out))) {
            snprintf(out, cap, "%s", alt);
            w = strlen(out);
        }
    }
    if (out[0] >= 'a' && out[0] <= 'z') out[0] = (char)(out[0] - 'a' + 'A');
    /* Only the pronoun "i" is capitalised, never the start of "is" or "in". */
    for (i = 0; i < w; i++)
        if (out[i] == 'i' && (i == 0 || !isalnum((unsigned char)out[i - 1])) &&
            (i + 1 >= w || !isalnum((unsigned char)out[i + 1])))
            out[i] = 'I';
    return w;
}

float sm_predict_confidence(sm_predict *px, const char *prompt) {
    uint16_t ids[PX_TOKENS];
    int n, T, v, used;
    float mx = -1e30f, sum = 0.0f;
    if (!px || !prompt) return 0.0f;
    n = px_bpe_encode(px, prompt, ids, (int)px->h->ctx);
    if (n < 1) return 0.0f;
    T = n;
    px_forward(px, &px->ws, ids, T);
    used = (int)px_vocab_used(px->h);
    {
        const float *lg = px->ws.logits + (size_t)(T - 1) * px->h->vocab_alloc;
        for (v = 0; v < used; v++)
            if (lg[v] > mx) mx = lg[v];
        for (v = 0; v < used; v++) sum += expf(lg[v] - mx);
        return sum > 0.0f ? 1.0f / sum : 0.0f;
    }
}

/* --------------------------------------------------------------- retrieval */
/* Words as a question and a passage share them: lower case, three letters or
 * more, no duplicates. */
static int px_words(const char *text, char w[][24], int max) {
    int n = 0;
    const char *p = text;
    while (*p && n < max) {
        int len = 0, i, dup = 0;
        while (*p && !isalnum((unsigned char)*p)) p++;
        while (p[len] && isalnum((unsigned char)p[len]) && len < 23) len++;
        if (len >= 3) {
            for (i = 0; i < len; i++) w[n][i] = (char)tolower((unsigned char)p[i]);
            w[n][len] = '\0';
            for (i = 0; i < n; i++)
                if (!strcmp(w[i], w[n])) dup = 1;
            if (!dup) n++;
        }
        p += len;
        while (*p && !isalnum((unsigned char)*p)) p++;
    }
    return n;
}

/* The passage the seed has read that best answers a question. Retrieval is not
 * a template: what comes back is text the model actually learned, so a decode
 * that continues it speaks about the topic instead of gluing glosses together.
 * A matched question-and-answer line is cut at its "A:" so the answer is what
 * the model has to write. */
size_t sm_predict_recall(sm_predict *px, const char *query, char *out, size_t cap) {
    char qw[12][24], lw[40][24], buf[PX_REPLAY_SLOT];
    int qn, i, j, best_score = 1, weight, got;
    uint32_t slots, s;
    if (!px || !px->h || !query || !out || cap < 8) return 0;
    out[0] = '\0';
    slots = px->h->replay_cap / (uint32_t)PX_REPLAY_SLOT;
    if (!slots || !px->h->replay_len) return 0;
    qn = px_words(query, qw, 12);
    if (!qn) return 0;
    for (s = 0; s < slots; s++) {
        int ln, score = 0;
        const char *cut;
        got = px_replay_get(px, s, buf, sizeof(buf), &weight);
        if (!got) continue;
        ln = px_words(buf, lw, 40);
        for (i = 0; i < qn; i++)
            for (j = 0; j < ln; j++)
                if (!strcmp(qw[i], lw[j])) {
                    score++;
                    break;
                }
        if (score <= best_score) continue;
        best_score = score;
        cut = strstr(buf, "A:");
        if (cut) {
            size_t len = (size_t)(cut - buf) + 2;
            if (len + 1 > cap) len = cap - 1;
            memcpy(out, buf, len);
            out[len] = '\0';
        } else if (!strncmp(buf, "Q:", 2) && cap > strlen(buf) + 4) {
            /* A question without its answer: the model has read many "A:"
             * lines, so the answer marker is the cue that starts one. */
            snprintf(out, cap, "%s\nA:", buf);
        } else {
            snprintf(out, cap, "%s", buf);
        }
    }
    return strlen(out);
}

/* ------------------------------------------------------------- evaluation */
/* Mean next-token loss over the whole text. Windows overlap by one token and
 * step by ctx-1, so every token of the text is a target exactly once - the
 * old fixed 2048-byte buffer scored only the first line or two of a held-out
 * set and quietly reported that as the model's error. */
static double px_eval_text(sm_predict *px, const char *text, int *top1, int *ok,
                           double *worst, uint16_t seed, double *bpc) {
    uint16_t *ids;
    char *lc;
    int n, pos, chunks = 0, ctx = 2;
    double total = 0.0, worst_l = 0.0;
    int hits = 0, preds = 0;
    size_t k, len;
    if (ok) *ok = 0;
    if (worst) *worst = 0.0;
    if (bpc) *bpc = 0.0;
    if (!px || !px->h || !text) return 0.0;
    ctx = (int)px->h->ctx;
    /* The model learned lowercase text; a capital is a different byte and
     * would make a sentence the seed knows look like one it has never seen. */
    len = strlen(text);
    lc = (char *)malloc(len + 1);
    if (!lc) return 0.0;
    for (k = 0; k < len; k++) lc[k] = (char)tolower((unsigned char)text[k]);
    lc[len] = '\0';
    ids = px_encode_all(px, lc, &n);
    free(lc);
    if (!ids) return 0.0;
    if (seed) {
        uint16_t *with = (uint16_t *)malloc(((size_t)n + 1) * sizeof(uint16_t));
        if (!with) {
            free(ids);
            return 0.0;
        }
        with[0] = seed;
        if (n > 0) memcpy(with + 1, ids, (size_t)n * sizeof(uint16_t));
        free(ids);
        ids = with;
        n++;
    }
    if (n < 2) {
        free(ids);
        return 0.0;
    }
    if (ctx < 2) ctx = 2;
    for (pos = 0; pos + 1 < n; pos += ctx - 1) {
        int T = n - pos;
        int t, v, used = (int)px_vocab_used(px->h);
        if (T > ctx) T = ctx;
        if (T < 2) break;
        px_forward_mode(px, &px->ws, ids + pos, T, 0);
        chunks += T - 1;
        for (t = 0; t + 1 < T; t++) {
            const float *lg = px->ws.logits + (size_t)t * px->h->vocab_alloc;
            float mx = -1e30f, sum = 0.0f, pr;
            int best = 1, target = ids[pos + t + 1];
            double nll;
            for (v = 0; v < used; v++) {
                if (lg[v] > mx) mx = lg[v];
                if (v >= 1 && lg[v] > lg[best]) best = v;
            }
            for (v = 0; v < used; v++) sum += expf(lg[v] - mx);
            pr = expf(lg[target] - mx) / (sum > 0.0f ? sum : 1.0f);
            if (pr < 1e-9f) pr = 1e-9f;
            nll = -log((double)pr);
            total += nll;
            if (nll > worst_l) worst_l = nll;
            if (top1) {
                preds++;
                if (best == (int)target) hits++;
            }
        }
    }
    free(ids);
    if (top1) *top1 = preds ? (int)(100.0 * hits / preds) : 0;
    if (worst) *worst = worst_l;
    /* A real next-token loss is finite and positive. Zero means the
     * evaluation did not happen, and a non-finite sum is a broken run. */
    if (!chunks || !isfinite(total) || total <= 0.0) {
        if (ok) *ok = 0;
        return 0.0;
    }
    if (bpc && len) *bpc = total / (log(2.0) * (double)len);
    if (ok) *ok = 1;
    return total / chunks;
}

double sm_predict_eval(sm_predict *px, const char *text) {
    return px_eval_text(px, text, NULL, NULL, NULL, 0, NULL);
}

double sm_predict_eval_acc(sm_predict *px, const char *text) {
    int pct = 0;
    px_eval_text(px, text, &pct, NULL, NULL, 0, NULL);
    return (double)pct / 100.0;
}

int sm_predict_eval_ex(sm_predict *px, const char *text, double *loss) {
    int ok = 0;
    double got = px_eval_text(px, text, NULL, &ok, NULL, 0, NULL);
    if (ok && loss) *loss = got;
    return ok;
}

int sm_predict_eval_full(sm_predict *px, const char *text, double *loss, double *worst) {
    int ok = 0;
    double got = px_eval_text(px, text, NULL, &ok, worst, 0, NULL);
    if (ok && loss) *loss = got;
    return ok;
}

int sm_predict_eval_start(sm_predict *px, const char *text, double *loss, double *worst) {
    int ok = 0;
    double got = px_eval_text(px, text, NULL, &ok, worst, (uint16_t)PX_START, NULL);
    if (ok && loss) *loss = got;
    return ok;
}

int sm_predict_eval_stats(sm_predict *px, const char *text, double *loss,
                          double *worst, double *bpc) {
    int ok = 0;
    double got = px_eval_text(px, text, NULL, &ok, worst, 0, bpc);
    if (ok && loss) *loss = got;
    return ok;
}

/* Loss, worst token, bits per character and top-1 accuracy from ONE pass of
 * the model. The command used to call eval_stats and then eval_acc, which ran
 * the whole held-out text through the network twice for the same numbers. */
int sm_predict_eval_report(sm_predict *px, const char *text, double *loss,
                           double *worst, double *bpc, double *acc) {
    int ok = 0, top1 = 0;
    double got = px_eval_text(px, text, &top1, &ok, worst, 0, bpc);
    if (ok && loss) *loss = got;
    if (ok && acc) *acc = (double)top1 / 100.0;
    return ok;
}

double sm_predict_recent_loss(const sm_predict *px) {
    if (!px || !px->h) return 0.0;
    return px->h->loss_hold;
}

/* Split lowercase words on non-alphanumeric characters for the speech-support
 * check. Returns the number of words that fit. */
static int px_split_words(const char *s, char w[][24], int cap) {
    int n = 0;
    size_t i = 0;
    while (s && s[i] && n < cap) {
        int k = 0;
        while (s[i] && !isalnum((unsigned char)s[i])) i++;
        if (!s[i]) break;
        while (s[i] && isalnum((unsigned char)s[i])) {
            if (k < 23) w[n][k++] = (char)tolower((unsigned char)s[i]);
            i++;
        }
        if (k > 0) {
            w[n][k] = '\0';
            n++;
        }
    }
    return n;
}

/* How much of a reply is grounded in what the model actually read: the
 * fraction of its words seen in the replay buffer, and the fraction of its
 * adjacent word pairs seen there. This is learned from training text, not a
 * hardcoded word list, and it catches confident non-words and stitched word
 * salad that the next-token mean loss alone accepts. */
int sm_predict_grounding(sm_predict *px, const char *text, double *known,
                         double *pairs, double *phrases) {
    char cw[48][24];
    uint8_t wseen[48], pseen[48], gseen[48];
    int nc, npair, ntriple, seen = 0, seens = 0, triples = 0, i, j, r, nr;
    uint32_t slots;
    int had = 0;
    if (known) *known = 0.0;
    if (pairs) *pairs = 0.0;
    if (phrases) *phrases = 0.0;
    if (!px || !px->h || !text || !px->h->replay_cap) return 0;
    nc = px_split_words(text, cw, 48);
    if (nc < 1) return 0;
    npair = nc > 1 ? nc - 1 : 0;
    ntriple = nc > 2 ? nc - 2 : 0;
    memset(wseen, 0, sizeof(wseen));
    memset(pseen, 0, sizeof(pseen));
    memset(gseen, 0, sizeof(gseen));
    slots = px->h->replay_cap / (uint32_t)PX_REPLAY_SLOT;
    for (i = 0; i < (int)slots; i++) {
        char buf[PX_REPLAY_SLOT];
        char rw[160][24];
        int weight = 0;
        if (!px_replay_get(px, (uint32_t)i, buf, sizeof(buf), &weight)) continue;
        had = 1;
        nr = px_split_words(buf, rw, 160);
        for (r = 0; r < nr; r++) {
            for (j = 0; j < nc; j++)
                if (!wseen[j] && !strcmp(rw[r], cw[j])) wseen[j] = 1;
            if (r > 0 && npair > 0) {
                for (j = 0; j < npair; j++)
                    if (!pseen[j] && !strcmp(rw[r - 1], cw[j]) && !strcmp(rw[r], cw[j + 1]))
                        pseen[j] = 1;
            }
            if (r > 1 && ntriple > 0) {
                for (j = 0; j < ntriple; j++)
                    if (!gseen[j] && !strcmp(rw[r - 2], cw[j]) &&
                        !strcmp(rw[r - 1], cw[j + 1]) && !strcmp(rw[r], cw[j + 2]))
                        gseen[j] = 1;
            }
        }
    }
    if (!had) return 0;
    for (j = 0; j < nc; j++) if (wseen[j]) seen++;
    for (j = 0; j < npair; j++) if (pseen[j]) seens++;
    for (j = 0; j < ntriple; j++) if (gseen[j]) triples++;
    if (known) *known = (double)seen / (double)nc;
    if (pairs) *pairs = npair ? (double)seens / (double)npair : 1.0;
    if (phrases) *phrases = ntriple ? (double)triples / (double)ntriple : 1.0;
    return 1;
}

int sm_predict_support(sm_predict *px, const char *text, double *known, double *pairs) {
    return sm_predict_grounding(px, text, known, pairs, NULL);
}

/* ------------------------------------------------------------------ growth */
/* Net2Net expansion: the old weights are copied into the corner of the wider
 * matrices, the new units start at zero, and every norm gain is rescaled by
 * sqrt(old/new) so the RMSNorm sees the same activations. The model after
 * growth computes exactly what it computed before, and training then fills
 * the room it was given. */
static void px_copy_block(float *dst, uint32_t dn_in, const float *src, uint32_t sn_in,
                          uint32_t rows, uint32_t cols) {
    uint32_t r;
    for (r = 0; r < rows; r++)
        memcpy(dst + (size_t)r * dn_in, src + (size_t)r * sn_in, (size_t)cols * sizeof(float));
}

/* Copy one weight buffer (weights, or one of the Adam moments) from the old
 * shape into the new one. `gain` scales the copied norm gains; `new_gain` is
 * what a gain the model has never had starts at (1 for the weights, 0 for a
 * moment). */
static void px_expand_into(sm_predict *px, float *dst, const float *src, const px_header *oh,
                           uint32_t nd, uint32_t nl, float gain, float new_gain) {
    const px_header *h = px->h;
    uint32_t od = oh->dim, ol = oh->layers, ohid = oh->hid, l, k, v;
    for (v = 0; v < h->vocab_alloc; v++) {
        uint32_t cols = od < nd ? od : nd;
        memcpy(dst + (size_t)v * nd, src + (size_t)v * od, (size_t)cols * sizeof(float));
    }
    for (l = 0; l < nl; l++) {
        uint32_t from = l < ol ? l : (l % ol);
        int identity = (l >= ol); /* a duplicated block starts as a no-op */
        size_t dlo = px_layer_off(h, l), slo = px_layer_off(oh, from);
        size_t dgo = px_gain_off(h, l), sgo = px_gain_off(oh, from);
        const float *sw = src + slo;
        float *dw = dst + dlo;
        /* Query, key, value and output are copied in the corner of the wider
         * matrices. A key/value head that did not exist starts from zero, so
         * the heads that did exist keep computing exactly what they did. */
        {
            uint32_t nkvd = h->kv_dim, okvd = oh->kv_dim;
            uint32_t kvrows = nkvd < okvd ? nkvd : okvd;
            px_copy_block(dw, nd, sw, od, od, od);
            px_copy_block(dw + (size_t)nd * nd, nd, sw + (size_t)od * od, od, kvrows, od);
            px_copy_block(dw + (size_t)nd * nd + (size_t)nkvd * nd, nd,
                          sw + (size_t)od * od + (size_t)okvd * od, od, kvrows, od);
            if (!identity) /* o: a duplicated block writes nothing back */
                px_copy_block(dw + (size_t)nd * nd + 2ull * (size_t)nkvd * nd, nd,
                              sw + (size_t)od * od + 2ull * (size_t)okvd * od, od, od, od);
            px_copy_block(dw + 2ull * (size_t)nd * nd + 2ull * (size_t)nkvd * nd, nd,
                          sw + 2ull * (size_t)od * od + 2ull * (size_t)okvd * od, od, ohid,
                          od);
            px_copy_block(dw + 2ull * (size_t)nd * nd + 2ull * (size_t)nkvd * nd +
                              (size_t)nd * h->hid,
                          nd,
                          sw + 2ull * (size_t)od * od + 2ull * (size_t)okvd * od +
                              (size_t)od * ohid,
                          od, ohid, od);
            if (!identity)
                px_copy_block(dw + 2ull * (size_t)nd * nd + 2ull * (size_t)nkvd * nd +
                                  2ull * (size_t)nd * h->hid,
                              h->hid,
                              sw + 2ull * (size_t)od * od + 2ull * (size_t)okvd * od +
                                  2ull * (size_t)od * ohid,
                              ohid, od, ohid);
        }
        /* Each block has two RMSNorm gains of length dim; when the stream widens
         * the second gain moves from offset od to offset nd, so copy both
         * halves by their own offsets. */
        for (k = 0; k < nd; k++) {
            dst[dgo + k] = k < od ? src[sgo + k] * gain : new_gain;
            dst[dgo + nd + k] = k < od ? src[sgo + od + k] * gain : new_gain;
        }
    }
    for (k = 0; k < nd; k++)
        dst[px_gf_off(h) + k] =
            k < od ? src[px_gf_off(oh) + k] * gain : new_gain;
}

int sm_predict_grow(sm_predict *px, uint32_t nd, uint32_t nl) {
    px_header *h;
    px_header oh;
    float *oldw = NULL, *oldm = NULL, *oldv = NULL;
    uint8_t *oldreplay = NULL;
    size_t oldn;
    uint32_t od, ol;
    float gain;
    if (!px || !px->h) return -1;
    h = px->h;
    od = h->dim;
    ol = h->layers;
    if (nd < od || nl < ol || nd < 32 || nl < 1) return -1;
    if (nd == od && nl == ol) return 0;
    if (px_bytes_for(nd, nl, h->vocab_alloc) > px->len) return -2;
    oh = *h;
    oldn = h->wcap;
    oldw = (float *)malloc(oldn * sizeof(float));
    oldm = (float *)malloc(oldn * sizeof(float));
    oldv = (float *)malloc(oldn * sizeof(float));
    /* The replay ring sits after the weights, so re-laying the region for a
     * wider stream would move it out from under the passages the seed lived
     * through. Growth carries it across: a model that forgets its own life
     * the moment it grows has not consolidated anything. */
    oldreplay = (uint8_t *)malloc(h->replay_cap ? h->replay_cap : 1u);
    if (!oldw || !oldm || !oldv || !oldreplay) {
        free(oldw);
        free(oldm);
        free(oldv);
        free(oldreplay);
        return -1;
    }
    memcpy(oldw, px->w, oldn * sizeof(float));
    memcpy(oldm, px->m, oldn * sizeof(float));
    memcpy(oldv, px->v, oldn * sizeof(float));
    if (px->replay && h->replay_cap) memcpy(oldreplay, px->replay, h->replay_cap);

    h->dim = nd;
    h->layers = nl;
    if (px_layout(px) != 0) {
        *h = oh;
        px_layout(px);
        free(oldw);
        free(oldm);
        free(oldv);
        free(oldreplay);
        return -1;
    }
    if (px->replay && h->replay_cap) memcpy(px->replay, oldreplay, h->replay_cap);
    /* The gain rescale is what keeps the RMSNorm seeing the same activations
     * once the stream is wider than the one it was trained on. */
    gain = sqrtf((float)od / (float)nd);
    if (px_w_alloc(px, 0) != 0) {
        *h = oh;
        px_layout(px);
        free(oldw);
        free(oldm);
        free(oldv);
        return -1;
    }
    {
        uint32_t live = px_vocab_used(h) * h->dim;
        uint32_t emb = h->vocab_alloc * h->dim;
        memset(px->w, 0, (size_t)live * sizeof(float));
        memset(px->m, 0, (size_t)live * sizeof(float));
        memset(px->v, 0, (size_t)live * sizeof(float));
        memset(px->w + emb, 0, (size_t)(h->wcap - emb) * sizeof(float));
        memset(px->m + emb, 0, (size_t)(h->wcap - emb) * sizeof(float));
        memset(px->v + emb, 0, (size_t)(h->wcap - emb) * sizeof(float));
    }
    px_expand_into(px, px->w, oldw, &oh, nd, nl, gain, 1.0f);
    /* The optimizer's own state is carried over the same way, so growth is
     * not a shock to the moments either. */
    px_expand_into(px, px->m, oldm, &oh, nd, nl, gain, 0.0f);
    px_expand_into(px, px->v, oldv, &oh, nd, nl, gain * gain, 0.0f);
    h->grow_count++;
    /* The error and step counts belong to the shape that earned them: the new
     * wider bucket starts empty until it too has been filled. */
    h->loss_sum = 0.0;
    h->loss_n = 0;
    h->loss_hold = 0.0;
    h->steps = 0;
    h->wactive = (uint32_t)px_params_for(h->dim, h->layers, px_vocab_used(h));
    /* The region still holds the old shape's weights until this lands. */
    sm_predict_flush(px);
    free(oldw);
    free(oldm);
    free(oldv);
    free(oldreplay);
    if (px_grad_alloc(px) != 0 || px_ws_alloc(px) != 0) return -1;
    px_release_untrained(px);
    return 1;
}

/* The next shape the model grows into, if the region holds it. There is no
 * token ladder, no tokens-per-weight rule and no parameter ceiling: the room
 * the machine gave the seed is the only limit, and widening and deepening
 * take turns so both get the new room. */
static int px_next_shape(const sm_predict *px, uint32_t *nd, uint32_t *nl) {
    uint32_t d = px->h->dim, l = px->h->layers;
    uint32_t td = d, tl = l;
    if ((px->h->grow_count & 1u) == 0u) td = d + 32u;
    else tl = l + 1u;
    if (px_bytes_for(td, tl, px->h->vocab_alloc) > px->len) {
        /* If the preferred side does not fit, try the other before giving up. */
        if (td != d) { td = d; tl = l + 1u; }
        else { tl = l; td = d + 32u; }
        if (px_bytes_for(td, tl, px->h->vocab_alloc) > px->len) return 0;
    }
    *nd = td;
    *nl = tl;
    return 1;
}

/* Growth follows the learning stream, not a plateau. The old gate waited for
 * the recent loss to catch up with the mean before it allowed a wider shape,
 * so a mind whose error was still falling stayed small. Now every quarter of
 * a live weight in trained tokens buys the next shape step; the region the
 * machine granted is the only limit, and widening and deepening still take
 * turns so Net2Net keeps everything already learned. */
#define PX_GROW_TOKENS_DIV 4u

int sm_predict_grow_next(sm_predict *px) {
    uint32_t nd = 0, nl = 0;
    double mean, recent;
    if (!px || !px->h) return 0;
    if (px->h->flags & PX_FLAG_PRIOR_FEED) return 0;
    if (!px->h->wactive) return 0;
    if (px->h->tokens * (uint64_t)PX_GROW_TOKENS_DIV < (uint64_t)px->h->wactive) return 0;
    /* Direction, not just room: growth during a loss spike only adds noise.
     * Wait until recent error is near the shape's running mean again. */
    if (px->h->loss_n > 0) {
        mean = px->h->loss_sum / (double)px->h->loss_n;
        recent = px->h->loss_hold;
        if (mean > 0.0 && recent > mean * 1.25 + 0.10) return 0;
    }
    if (!px_next_shape(px, &nd, &nl)) return 0;
    return sm_predict_grow(px, nd, nl);
}

int sm_predict_autogrow(sm_predict *px) {
    if (!px || !px->h) return 0;
    return sm_predict_grow_next(px);
}

/* ---------------------------------------------------------------- the night */
/* Sleep is where the model actually consolidates: mini-batches of replay -
 * the conversations it took part in, weighted, and the passages it read -
 * plus the byte-pair lexicon learning new symbols from the same sample. */
int sm_predict_sleep(sm_predict *px, int steps) {
    char buf[PX_REPLAY_SLOT];
    uint16_t ids[PX_TOKENS];
    int s, weight = 1, done = 0, learned = 0;
    uint32_t slots;
    if (!px || !px->h) return 0;
    slots = px->h->replay_cap / (uint32_t)PX_REPLAY_SLOT;
    if (!slots || !px->h->replay_len) return 0;
    (void)buf;
    (void)weight;
    learned = px_bpe_night(px, 64);
    if (steps <= 0) steps = PX_SLEEP_STEPS;
    for (s = 0; s < steps; s++) {
        int b, batch = 4, used = 0;
        for (b = 0; b < batch; b++) {
            uint32_t pick = (uint32_t)(px_rand(px) % slots);
            int n;
            if (!px_replay_get(px, pick, buf, sizeof(buf), &weight)) continue;
            n = px_bpe_encode(px, buf, ids, PX_TOKENS);
            if (n < 2) continue;
            px_note_loss(px, px_train_windows(px, ids, n, (float)weight / (float)batch,
                                              used == 0));
            used++;
        }
        if (!used) break;
        px_adam(px, PX_LR_SLEEP * (px_lr_now(px) / px->h->lr), 1.0f);
        px->h->updates++;
        done++;
    }
    px->h->flags |= 2u; /* this region has slept */
    sm_predict_autogrow(px);
    return done + learned;
}

/* -------------------------------------------------------------- statistics */
void sm_predict_stats(const sm_predict *px, char *out, size_t cap) {
    char arch[48];
    uint64_t bridge_bytes = 0, bridge_resident = 0;
    if (!out || !cap) return;
    out[0] = '\0';
    if (!px || !px->h) {
        snprintf(out, cap, "{\"on\":false,\"params\":0,\"dim\":0,\"layers\":0,\"vocab\":0,"
                           "\"loss\":0,\"tokens\":0,\"ready\":false,\"loss_gate\":%.2f}",
                 (double)SM_PX_LOSS_GATE);
        return;
    }
    if (px->bridge) {
        bridge_bytes = (uint64_t)sm_bridge_logical_bytes(px->bridge);
        bridge_resident = sm_bridge_resident_bytes(px->bridge);
    }
    snprintf(arch, sizeof(arch), "d%ux%u", px->h->dim, px->h->layers);
    snprintf(out, cap,
             "{\"on\":true,\"tokens\":%llu,\"passages\":%llu,\"updates\":%llu,\"steps\":%llu,"
             "\"vocab\":%u,\"merges\":%u,\"contexts\":%u,\"loss\":%.4f,\"loss_n\":%llu,"
             "\"loss_recent\":%.4f,"
             "\"ready\":%s,\"bytes\":%llu,\"dim\":%u,\"layers\":%u,\"heads\":%u,"
             "\"kv_heads\":%u,\"kv_dim\":%u,\"tied\":true,\"hid\":%u,"
             "\"window\":%u,\"order\":%u,\"params\":%llu,\"params_cap\":%llu,\"arch\":\"%s\","
             "\"growth\":%u,\"replay\":%u,\"loss_gate\":%.2f,\"speaks\":%s,\"migrated\":%s,"
             "\"disk\":%llu,\"bridge\":%s,\"bridge_disk\":%llu,\"bridge_bytes\":%llu,"
             "\"bridge_resident\":%llu,\"ram\":%llu}",
             (unsigned long long)px->h->tokens, (unsigned long long)px->h->passages,
             (unsigned long long)px->h->updates, (unsigned long long)px->h->steps,
             px_vocab_used(px->h), px->h->merges, px->h->merges, sm_predict_loss(px),
             (unsigned long long)px->h->loss_n, px->h->loss_hold,
             sm_predict_ready(px) ? "true" : "false",
             (unsigned long long)px->h->bytes_used, px->h->dim, px->h->layers, px->h->heads,
             px->h->kv_heads, px->h->kv_dim, px->h->hid, px->h->ctx, SM_PX_ORDER,
             (unsigned long long)sm_predict_params(px),
             (unsigned long long)px_params_for(px->h->dim, px->h->layers, px->h->vocab_alloc),
             arch, px->h->grow_count, px->h->replay_len, (double)SM_PX_LOSS_GATE,
             (sm_predict_ready(px) && sm_predict_loss(px) <= (double)SM_PX_LOSS_GATE) ? "true"
                                                                                     : "false",
             (px->h->flags & 1u) ? "true" : "false",
             (unsigned long long)sm_predict_disk_bytes(px), px->bridge ? "true" : "false",
             (unsigned long long)(px->bridge ? sm_bridge_disk_bytes(px->bridge) : 0),
             (unsigned long long)bridge_bytes, (unsigned long long)bridge_resident,
             (unsigned long long)sm_predict_ram_bytes(px));
    /* A status view is an idle moment: hand the pages back to disk. */
    sm_predict_park((sm_predict *)px);
}

/* ------------------------------------------------------- honest self-tests */
/* Finite differences against the analytic gradient. If these disagree, the
 * backpropagation is wrong and nothing else about the model can be trusted. */
int sm_predict_gradcheck(sm_predict *px, char *out, size_t cap) {
    char probe[512];
    uint16_t ids[64];
    int n, i, worst_at = -1, checked = 0;
    double worst = 0.0;
    if (!px) return -1;
    snprintf(probe, sizeof(probe), "a cache stores the answer so the next request is cheap");
    n = px_bpe_encode(px, probe, ids, 32);
    if (n < 4) return -1;
    px_backward(px, &px->ws, ids, n, 1, 1.0f);
    {
        double err = 0.0, mag = 0.0;
        for (i = 0; i < 24; i++) {
            size_t at = (size_t)(px_rand(px) % px->h->wcap);
            float save = px->w[at], analytic = px->grad[at], hi, lo;
            double numeric;
            px->w[at] = save + 4e-3f;
            hi = (float)px_forward(px, &px->ws, ids, n);
            px->w[at] = save - 4e-3f;
            lo = (float)px_forward(px, &px->ws, ids, n);
            px->w[at] = save;
            numeric = ((double)hi - (double)lo) / 8e-3;
            err += fabs(numeric - (double)analytic);
            mag += fabs(numeric) + fabs((double)analytic);
            if (fabs(numeric - (double)analytic) > worst) {
                worst = fabs(numeric - (double)analytic);
                worst_at = (int)at;
            }
            checked++;
        }
        worst = mag > 0.0 ? err / mag : 1.0;
    }
    if (out && cap)
        snprintf(out, cap,
                 "{\"ok\":%s,\"checked\":%d,\"worst_rel\":%.4f,\"at\":%d,\"loss\":%.4f}",
                 worst < 0.02 ? "true" : "false", checked, worst, worst_at,
                 px_forward(px, &px->ws, ids, n));
    return worst < 0.02 ? 1 : 0;
}

/* Open a region written by the bucket model and report what replaced it. */
int sm_predict_migrate_selftest(char *out, size_t cap) {
    size_t bytes = sm_predict_bytes(64ull << 20);
    void *base = calloc(1, bytes);
    sm_predict *px;
    uint32_t magic = PX_V2_MAGIC;
    int ok;
    if (!base) return -1;
    memcpy(base, &magic, sizeof(magic));
    px = sm_predict_attach(base, bytes);
    ok = px != NULL;
    if (ok) {
        char probe[128];
        sm_predict_learn(px, "a memory is a bounded region the process reads and writes");
        snprintf(probe, sizeof(probe),
                 "{\"ok\":true,\"migrated\":true,\"dim\":%u,\"layers\":%u,\"params\":%llu,"
                 "\"vocab\":%u,\"loss\":%.3f}",
                 px->h->dim, px->h->layers, (unsigned long long)sm_predict_params(px),
                 px_vocab_used(px->h), sm_predict_loss(px));
        if (out && cap) snprintf(out, cap, "%s", probe);
        sm_predict_detach(px);
    } else if (out && cap) {
        snprintf(out, cap, "{\"ok\":false,\"error\":\"attach\"}");
    }
    free(base);
    return ok ? 0 : -1;
}
