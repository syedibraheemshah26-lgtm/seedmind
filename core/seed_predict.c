/* The predictive core: embeddings, an attention window and a bucket table.
 *
 * See seed_predict.h. Everything here is POD inside the cortex map: no
 * allocation after attach, no libc state, so the model streams with the organ
 * and the process stays small however large the map is.
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "seed_predict.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PX_MAGIC 0x534d5058u /* "SMPX" */
#define PX_VERSION 2u
#define PX_V1_VERSION 1u
#define PX_PROBES 8          /* buckets tried before giving up */
#define PX_WORD_PROBES 8     /* slots tried per token lookup */
#define PX_TOKENS 256        /* tokens per passage */
#define PX_BIAS 24           /* words the retrieval and question may boost */
#define PX_KEYWORDS 12       /* question words the decoder is anchored to */
#define PX_LR 0.030f
#define PX_LOSS_ALPHA 0.002  /* running mean of the next-token loss */
#define PX_DISCOUNT 0.75     /* mass a context gives up to the order below */
#define PX_RECENCY 0.32f     /* how fast attention fades with distance */
#define PX_RECAY 0.7261f     /* exp(-PX_RECENCY), applied once per token */
#define PX_ATTN_GAIN 2.2f    /* how sharply attention follows similarity */
#define PX_TEXT 24           /* bytes of a token's text, including the nul */

/* A word record: a fixed header, then `dim` floats laid out at the stride the
 * header carries. The width is chosen when the region is opened, so the same
 * code runs at 64 dimensions on a phone and 128 on a workstation. */
typedef struct {
    uint32_t hash;
    uint32_t count;
    char text[PX_TEXT];
} px_word;
#define PX_WORD_HDR ((size_t)sizeof(px_word))

typedef struct {
    uint32_t tok;
    uint32_t cnt;
} px_next;

typedef struct {
    uint32_t key;   /* hashed context; 0 marks an empty bucket */
    uint32_t total; /* times the context was seen */
    uint16_t n;     /* continuations held */
    uint16_t pad;
    uint32_t pad2;
    px_next next[SM_PX_NEXT];
} px_bucket;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_cap;
    uint32_t bucket_cap;
    uint32_t dim;
    uint32_t order;
    uint32_t window;
    uint32_t stride;
    uint64_t tokens;
    uint64_t passages;
    uint64_t updates;
    uint64_t loss_n;
    double loss_sum;
    uint64_t buckets_used;
    uint64_t total_words;
    uint32_t vocab_used;
    float lr;
    uint32_t migrated; /* 1 when this region was carried over from v1 */
    uint32_t grad_tick;
    uint64_t rng;
} px_header;

/* The v1 header, byte for byte, so an older region can be read before it is
 * rewritten. Never write through this type. */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_cap;
    uint32_t bucket_cap;
    uint32_t dim;
    uint32_t order;
    uint64_t tokens;
    uint64_t passages;
    uint64_t updates;
    uint64_t loss_n;
    double loss_sum;
    uint64_t buckets_used;
    uint64_t total_words;
    uint32_t vocab_used;
    float lr;
    uint32_t pad;
    uint64_t rng;
} px_header_v1;

struct sm_predict {
    void *base;
    size_t len;
    px_header *h;
    px_word *words;
    px_bucket *buckets;
    float *w; /* dim x dim */
    float *b; /* dim */
};

typedef struct {
    uint32_t id;
    uint8_t punct;
} px_tok;

/* ------------------------------------------------------------- utilities */
static uint32_t px_hash(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

static uint64_t px_rand(sm_predict *px) {
    uint64_t x = px->h->rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    px->h->rng = x ? x : 0x9e3779b97f4a7c15ull;
    return px->h->rng;
}

static double px_unit(sm_predict *px) {
    return (double)(px_rand(px) >> 11) / 9007199254740992.0;
}

static int px_punct(char c) {
    return strchr(".,!?;:(){}[]<>+-*/=\"'#", c) != NULL;
}

static int px_space_before(const char *tok) {
    if (!tok[0]) return 0;
    return !(px_punct(tok[0]) && tok[1] == '\0');
}

static int px_is_stop(const char *w) {
    static const char *const stop[] = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "in", "on", "for", "and", "or", "but", "with", "as", "at",
        "by", "it", "this", "that", "these", "those", "do", "does", "did",
        "how", "what", "why", "when", "where", "who", "which", "can", "could",
        "would", "should", "i", "you", "we", "they", "he", "she", "me", "my",
        "your", "our", "their", "not", "no", "yes", "if", "then", "than", "so",
        "such", "from", "about", "into", "over", "under", "more", "most",
        "some", "any", "all", "one", "there", "here", "its", "has", "have",
        "had", "will", "may", "might", "must", "shall", "us", "them", "his",
        "her", "him", "am", "were", "also", "just", "only", "very", "much"};
    size_t i;
    for (i = 0; i < sizeof(stop) / sizeof(*stop); i++)
        if (!strcmp(w, stop[i])) return 1;
    return 0;
}

/* ------------------------------------------------------------- vocabulary */
static px_word *px_word_at(const sm_predict *px, uint32_t id) {
    return (px_word *)((char *)px->words + (size_t)(id - 1) * px->h->stride);
}

static float *px_vec(sm_predict *px, uint32_t id) {
    return (float *)((char *)px_word_at(px, id) + PX_WORD_HDR);
}

static const float *px_vec_c(const sm_predict *px, uint32_t id) {
    return (const float *)((const char *)px_word_at(px, id) + PX_WORD_HDR);
}

static uint32_t px_word_id(sm_predict *px, const char *text, size_t len, int create) {
    uint32_t hash, slot, i, dim = px->h->dim;
    if (!px->words || px->h->vocab_cap == 0) return 0;
    if (len >= PX_TEXT) len = PX_TEXT - 1;
    hash = px_hash(text, len);
    slot = hash % px->h->vocab_cap;
    for (i = 0; i < PX_WORD_PROBES; i++) {
        uint32_t id = (slot + i) % px->h->vocab_cap + 1u;
        px_word *w = px_word_at(px, id);
        if (w->count == 0) {
            uint32_t j;
            float *v;
            /* A read-only lookup must never write: a half-made slot with a
             * zero count would later be taken by another word, and the id it
             * handed out would silently point at the wrong token. */
            if (create <= 1) return 0;
            w->hash = hash;
            w->count = 1;
            px->h->vocab_used++;
            memcpy(w->text, text, len);
            w->text[len] = '\0';
            /* A deterministic small vector per token, so two tokens never
             * start out identical and the gradient has something to split. */
            v = px_vec(px, id);
            for (j = 0; j < dim; j++) {
                uint32_t x = (hash >> ((j * 7) % 24)) * 2654435761u + j * 40503u;
                v[j] = ((float)((x >> 8) & 0xffffu) / 65535.0f - 0.5f) * 0.16f;
            }
            return id;
        }
        if (w->hash == hash && strlen(w->text) == len && !memcmp(w->text, text, len)) {
            if (create > 1 && w->count < 0xffffffffu) w->count++;
            return id;
        }
    }
    return 0; /* the table is full: the token is still read, just not stored */
}

static const char *px_word_text(const sm_predict *px, uint32_t id) {
    if (!px->words || !id || id > px->h->vocab_cap) return "";
    return px_word_at(px, id)->text;
}

static const float *px_word_vec(const sm_predict *px, uint32_t id) {
    static const float zero[SM_PX_DIM_MAX];
    if (!px->words || !id || id > px->h->vocab_cap) return zero;
    return px_vec_c(px, id);
}

/* --------------------------------------------------------------- tokens */
static int px_tokenize(sm_predict *px, const char *text, px_tok *out, int max, int count) {
    char buf[PX_TEXT];
    size_t k = 0;
    int n = 0;
    const unsigned char *p = (const unsigned char *)(text ? text : "");
    for (;;) {
        unsigned char c = *p;
        int word = isalnum(c) || c == '_';
        if (word && k + 1 < sizeof(buf)) {
            buf[k++] = (char)tolower(c);
        } else {
            if (k) {
                buf[k] = '\0';
                if (n < max) {
                    out[n].id = px_word_id(px, buf, k, count ? 2 : 1);
                    out[n].punct = 0;
                    n++;
                }
                k = 0;
            }
            if (!c) break;
            if (c == '\n' || px_punct((char)c)) {
                char one[2];
                one[0] = (char)c;
                one[1] = '\0';
                if (n < max) {
                    out[n].id = px_word_id(px, one, 1, count ? 2 : 1);
                    out[n].punct = (uint8_t)(c != '\n');
                    n++;
                }
            }
        }
        if (!c) break;
        p++;
    }
    return n;
}

/* -------------------------------------------------------------- buckets */
static uint32_t px_ctx_key(const px_tok *t, int i, int k) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)k;
    int j;
    for (j = i - k; j < i; j++) {
        h ^= (uint64_t)t[j].id + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h | 1u; /* never 0: zero marks an empty bucket */
}

static px_bucket *px_bucket_find(sm_predict *px, uint32_t key, int create) {
    uint32_t slot, i, weakest = 0;
    if (!px->buckets || px->h->bucket_cap == 0) return NULL;
    slot = (key ^ (key >> 15)) % px->h->bucket_cap;
    for (i = 0; i < PX_PROBES; i++) {
        px_bucket *b = &px->buckets[(slot + i) % px->h->bucket_cap];
        if (b->key == key) return b;
        if (b->key == 0) {
            if (!create) return NULL;
            memset(b, 0, sizeof(*b));
            b->key = key;
            px->h->buckets_used++;
            return b;
        }
    }
    if (!create) return NULL;
    /* A full probe window recycles its coldest context rather than growing. */
    for (i = 0; i < PX_PROBES; i++) {
        px_bucket *b = &px->buckets[(slot + i) % px->h->bucket_cap];
        if (b->total < px->buckets[(slot + weakest) % px->h->bucket_cap].total) weakest = i;
    }
    {
        px_bucket *b = &px->buckets[(slot + weakest) % px->h->bucket_cap];
        memset(b, 0, sizeof(*b));
        b->key = key;
        return b;
    }
}

static void px_bucket_bump_at(sm_predict *px, uint32_t key, px_bucket *b, uint32_t tok) {
    int i, free_slot = -1, weakest = 0;
    if (!b) b = px_bucket_find(px, key, 1);
    if (!b) return;
    b->total++;
    for (i = 0; i < b->n && i < SM_PX_NEXT; i++) {
        if (b->next[i].tok == tok) {
            b->next[i].cnt++;
            return;
        }
    }
    for (i = 0; i < SM_PX_NEXT; i++) {
        if (b->next[i].cnt == 0) {
            free_slot = i;
            break;
        }
        if (b->next[i].cnt < b->next[weakest].cnt) weakest = i;
    }
    if (free_slot < 0) free_slot = weakest;
    if (b->next[free_slot].cnt == 0) {
        b->next[free_slot].tok = tok;
        b->next[free_slot].cnt = 1;
        if (b->n < SM_PX_NEXT) b->n++;
    } else if (b->next[free_slot].cnt <= 1) {
        b->next[free_slot].tok = tok;
        b->next[free_slot].cnt = 1;
    }
}

static double px_unigram(const sm_predict *px, uint32_t tok) {
    double total, vocab;
    if (!px->words || !px->h->total_words) return 1e-9;
    total = (double)px->h->total_words;
    vocab = (double)(px->h->vocab_used ? px->h->vocab_used : 1);
    if (!tok || tok > px->h->vocab_cap) return 0.5 / (total + 0.5 * vocab);
    return ((double)px_word_at(px, tok)->count + 0.5) / (total + 0.5 * vocab);
}

/* Absolute discounting: a context keeps its own mass minus a small discount,
 * and the discount is handed to the order below. Unlike a fixed interpolation
 * weight this does not collapse when a context has been seen many times, so
 * more reading does not make held-out text look worse. */
static double px_bucket_p(const px_bucket *b, uint32_t tok, double lower) {
    double total, cnt = 0.0, lambda;
    int j;
    if (!b) return lower;
    total = (double)b->total;
    if (total <= 0.0) return lower;
    for (j = 0; j < b->n && j < SM_PX_NEXT; j++)
        if (b->next[j].tok == tok) cnt = (double)b->next[j].cnt;
    lambda = PX_DISCOUNT * (double)b->n / total;
    if (lambda > 1.0) lambda = 1.0;
    return (cnt > PX_DISCOUNT ? cnt - PX_DISCOUNT : 0.0) / total + lambda * lower;
}

/* The next-token probability: each order hands a pseudo-count to the order
 * below it, so an unseen 4-gram falls back smoothly to its trigram, bigram,
 * word and finally the vocabulary. This is a real distribution, so the loss
 * it reports is a real cross-entropy rather than a score. */
static double px_prob(const sm_predict *px, const px_tok *t, int i) {
    double p = px_unigram(px, t[i].id);
    int k;
    for (k = 1; k <= SM_PX_ORDER && k <= i; k++) {
        px_bucket *b = px_bucket_find((sm_predict *)px, px_ctx_key(t, i, k), 0);
        if (!b || !b->total) continue;
        p = px_bucket_p(b, t[i].id, p);
    }
    return p > 1e-12 ? p : 1e-12;
}

/* ----------------------------------------------------------- attention */
/* The window is read the way a mind reads a phrase: the nearest token matters
 * most, and a token that resembles the one just read matters more than its
 * distance alone would say. Both terms are cheap and neither needs a
 * parameter of its own, so the model stays small enough to live in the map. */
static void px_attend(sm_predict *px, const px_tok *ctx, int k, float *out, float *alpha) {
    float w[SM_PX_CTX];
    const float *q = k > 0 ? px_word_vec(px, ctx[k - 1].id) : NULL;
    double sum = 0.0;
    int j, a;
    uint32_t dim = px->h->dim;
    {
        /* exp(-recency * distance) as a running product: ten exponentials per
         * token would cost more than the rest of the step. */
        float rec = 1.0f;
        for (j = k - 1; j >= 0; j--) {
            w[j] = rec;
            rec *= PX_RECAY;
        }
    }
    for (j = 0; j < k; j++) {
        double sim = 0.0;
        if (q) {
            const float *v = px_word_vec(px, ctx[j].id);
            double dot = 0.0, nq = 0.0, nv = 0.0;
            for (a = 0; a < (int)dim; a++) {
                dot += (double)v[a] * q[a];
                nq += (double)q[a] * q[a];
                nv += (double)v[a] * v[a];
            }
            sim = (nq > 1e-9 && nv > 1e-9) ? dot / sqrt(nq * nv) : 0.0;
        }
        w[j] = (float)(w[j] * exp((double)PX_ATTN_GAIN * sim));
        sum += w[j];
    }
    if (sum <= 0.0) sum = 1.0;
    for (a = 0; a < (int)dim; a++) out[a] = 0.0f;
    for (j = 0; j < k; j++) {
        const float *v = px_word_vec(px, ctx[j].id);
        float wt = (float)(w[j] / sum);
        if (alpha) alpha[j] = wt;
        for (a = 0; a < (int)dim; a++) out[a] += wt * v[a];
    }
}

static void px_predict_vec(sm_predict *px, const px_tok *ctx, int k, float *out) {
    float c[SM_PX_DIM_MAX];
    int a, b;
    uint32_t dim = px->h->dim;
    px_attend(px, ctx, k, c, NULL);
    for (a = 0; a < (int)dim; a++) {
        float s = px->b ? px->b[a] : 0.0f;
        if (px->w)
            for (b = 0; b < (int)dim; b++) s += px->w[a * dim + b] * c[b];
        out[a] = s;
    }
}

/* ------------------------------------------------------------- gradient */
/* One online step of the projection. `t[i]` is the token to predict and the
 * window behind it is the input. */
static void px_grad(sm_predict *px, const px_tok *t, int i) {
    float c[SM_PX_DIM_MAX], y[SM_PX_DIM_MAX], e[SM_PX_DIM_MAX], alpha[SM_PX_CTX];
    const float *tgt;
    int k = i < SM_PX_CTX ? i : SM_PX_CTX;
    int a, b;
    uint32_t dim = px->h->dim;
    float lr = px->h->lr;
    if (!px->w || k == 0) return;
    px_attend(px, t + i - k, k, c, alpha);
    for (a = 0; a < (int)dim; a++) {
        float s = px->b[a];
        for (b = 0; b < (int)dim; b++) s += px->w[a * dim + b] * c[b];
        y[a] = s;
    }
    tgt = px_word_vec(px, t[i].id);
    for (a = 0; a < (int)dim; a++) {
        float d = y[a] - tgt[a];
        if (d > 2.0f) d = 2.0f;
        if (d < -2.0f) d = -2.0f;
        e[a] = d;
    }
    /* W -= lr e cT ; b -= lr e ; the target vector chases the prediction and
     * the context vectors move by the transposed error, each by the share of
     * attention it was actually given. Each row is one contiguous SAXPY, and
     * the transposed product is accumulated row by row for the same reason:
     * this loop runs on every token the seed ever reads. */
    for (a = 0; a < (int)dim; a++) {
        float *restrict row = px->w + (size_t)a * dim;
        const float *restrict cc = c;
        float s = lr * e[a];
        for (b = 0; b < (int)dim; b++) row[b] -= s * cc[b];
        px->b[a] -= s;
    }
    if (t[i].id && t[i].id <= px->h->vocab_cap) {
        float *tw = px_vec(px, t[i].id);
        for (a = 0; a < (int)dim; a++) tw[a] -= lr * e[a];
    }
    {
        float g[SM_PX_DIM_MAX];
        int j;
        for (a = 0; a < (int)dim; a++) g[a] = 0.0f;
        for (j = 0; j < (int)dim; j++) {
            const float *restrict row = px->w + (size_t)j * dim;
            float s = lr * e[j];
            for (a = 0; a < (int)dim; a++) g[a] += s * row[a];
        }
        for (b = 0; b < k; b++) {
            uint32_t id = t[i - k + b].id;
            float *cw;
            if (!id || id > px->h->vocab_cap) continue;
            cw = px_vec(px, id);
            for (a = 0; a < (int)dim; a++) cw[a] += alpha[b] * g[a];
        }
    }
    px->h->updates++;
}

/* ----------------------------------------------------------------- layout */
static size_t px_round8(size_t n) { return (n + 7u) & ~(size_t)7u; }

/* Choose the width and the table sizes the region can hold. A larger grant
 * buys a wider embedding first and more context buckets second. */
static void px_choose_layout(size_t bytes, uint32_t *dim, uint32_t *stride, uint32_t *vocab_cap,
                             uint32_t *bucket_cap) {
    uint32_t d = SM_PX_DIM_MIN;
    uint64_t words_bytes;
    size_t fixed;
    *vocab_cap = SM_PX_VOCAB;
    /* 128 floats per word is worth it only when the region can also hold a
     * few hundred thousand contexts beside it. */
    if (bytes >= ((size_t)24 << 20)) d = SM_PX_DIM_MAX;
    *dim = d;
    *stride = (uint32_t)px_round8(PX_WORD_HDR + (size_t)d * sizeof(float));
    words_bytes = (uint64_t)*vocab_cap * *stride;
    fixed = sizeof(px_header) + (size_t)(d * d + d) * sizeof(float);
    if (fixed + words_bytes + 4096 > bytes) {
        uint64_t room = bytes > fixed ? (uint64_t)bytes - fixed : 0;
        uint32_t cap = (uint32_t)(room / 2 / *stride);
        if (cap < 1024) cap = 1024;
        if (cap > SM_PX_VOCAB) cap = SM_PX_VOCAB;
        *vocab_cap = cap;
        words_bytes = (uint64_t)cap * *stride;
    }
    *bucket_cap = (uint32_t)((bytes > fixed + words_bytes ? bytes - fixed - words_bytes : 0) /
                             sizeof(px_bucket));
    if (*bucket_cap < 1024) *bucket_cap = 1024;
}

static size_t px_region_need(uint32_t dim, uint32_t stride, uint32_t vocab_cap,
                             uint32_t bucket_cap) {
    return sizeof(px_header) + (size_t)(dim * dim + dim) * sizeof(float) +
           (size_t)vocab_cap * stride + (size_t)bucket_cap * sizeof(px_bucket);
}

static void px_bind(sm_predict *px, void *base, size_t bytes) {
    px_header *h = (px_header *)base;
    px->base = base;
    px->len = bytes;
    px->h = h;
    px->w = (float *)((char *)base + sizeof(px_header));
    px->b = px->w + (size_t)h->dim * h->dim;
    px->words = (px_word *)(px->b + h->dim);
    px->buckets = (px_bucket *)((char *)px->words + (size_t)h->vocab_cap * h->stride);
}

/* Carry a v1 region (32-d words, three tokens of context) into the current
 * layout. The words keep their text, their counts and the first 32 floats of
 * their vectors; every context bucket is copied across, so the seed does not
 * have to relearn what it had already read. Order matters: each table is
 * moved from the far end backwards, and only then is the network written,
 * because the wider network overlaps where the old words used to live. */
static int px_migrate_v1(sm_predict *px, const px_header_v1 *o) {
    /* The old header lives in the same bytes the new one is written over, so
     * it is copied out first: reading through the pointer after the rewrite
     * would read the fields that were just written, not the ones it had. */
    px_header_v1 old = *o;
    px_header lh;
    sm_predict scratch;
    uint32_t dim, stride, vocab_cap, bucket_cap, i;
    size_t need, old_stride = px_round8(PX_WORD_HDR + 32u * sizeof(float));
    char *base = (char *)px->base;
    char *old_words = base + sizeof(px_header_v1) + (32u * 32u + 32u) * sizeof(float);
    char *old_buckets;
    char *new_words, *new_buckets;
    px_bucket *tmp = NULL;
    uint32_t old_vocab = old.vocab_cap, old_buckets_n = old.bucket_cap, kept = 0;
    if (old.dim != 32 || !old_vocab || !old_buckets_n) return 0;
    old_buckets = old_words + (size_t)old_vocab * old_stride;
    px_choose_layout(px->len, &dim, &stride, &vocab_cap, &bucket_cap);
    need = px_region_need(dim, stride, vocab_cap, bucket_cap);
    if (need > px->len) return 0;
    new_words = base + sizeof(px_header) + (size_t)(dim * dim + dim) * sizeof(float);
    new_buckets = new_words + (size_t)vocab_cap * stride;

    /* 1. Contexts first, and through a copy: a bucket's slot is derived from
     *    the table size, so the new table must be rehashed, not shifted. The
     *    old table is read out before anything is written because the two
     *    tables overlap. */
    tmp = (px_bucket *)malloc((size_t)old_buckets_n * sizeof(px_bucket));
    if (tmp && vocab_cap == old_vocab) {
        memcpy(tmp, old_buckets, (size_t)old_buckets_n * sizeof(px_bucket));
        memset(new_buckets, 0, (size_t)bucket_cap * sizeof(px_bucket));
        memset(&lh, 0, sizeof(lh));
        lh.magic = PX_MAGIC;
        lh.version = PX_VERSION;
        lh.vocab_cap = vocab_cap;
        lh.bucket_cap = bucket_cap;
        lh.dim = dim;
        scratch = *px;
        scratch.h = &lh;
        scratch.words = (px_word *)new_words;
        scratch.buckets = (px_bucket *)new_buckets;
        for (i = 0; i < old_buckets_n; i++) {
            px_bucket *dst;
            if (!tmp[i].key || !tmp[i].total) continue;
            dst = px_bucket_find(&scratch, tmp[i].key, 1);
            if (!dst) continue;
            *dst = tmp[i];
            kept++;
        }
        free(tmp);
        tmp = NULL;
    }
    /* 2. words, far end first */
    {
        uint32_t n = old_vocab < vocab_cap ? old_vocab : vocab_cap;
        for (i = n; i-- > 0;) {
            char *d = new_words + (size_t)i * stride;
            const char *s = old_words + (size_t)i * old_stride;
            float *nv = (float *)(d + PX_WORD_HDR);
            const float *ov = (const float *)(s + PX_WORD_HDR);
            memmove(d, s, PX_WORD_HDR);
            memcpy(nv, ov, 32u * sizeof(float));
            memset(nv + 32, 0, (size_t)(dim - 32u) * sizeof(float));
        }
    }
    /* 3. the network, in the top-left corner of the wider matrix */
    {
        const float *ow = (const float *)(base + sizeof(px_header_v1));
        float *nw = (float *)(base + sizeof(px_header));
        float *nb = nw + (size_t)dim * dim;
        for (i = 0; i < (uint32_t)(dim * dim); i++) nw[i] = 0.0f;
        for (i = 0; i < 32u * 32u; i++) nw[(i / 32u) * dim + (i % 32u)] = ow[i];
        for (i = 0; i < 32u; i++) nb[i] = ow[32u * 32u + i];
        for (i = 32u; i < dim; i++) nb[i] = 0.0f;
    }
    /* 4. the header last, so a torn migration reads as a fresh model rather
     *    than as a half-moved one. */
    {
        px_header *h = (px_header *)base;
        memset(h, 0, sizeof(*h));
        h->magic = PX_MAGIC;
        h->version = PX_VERSION;
        h->vocab_cap = vocab_cap;
        h->bucket_cap = bucket_cap;
        h->dim = dim;
        h->order = SM_PX_ORDER;
        h->window = SM_PX_CTX;
        h->stride = stride;
        h->tokens = old.tokens;
        h->passages = old.passages;
        h->updates = old.updates;
        h->loss_n = old.loss_n;
        h->loss_sum = old.loss_sum;
        h->buckets_used = kept;
        h->total_words = old.total_words;
        h->vocab_used = old.vocab_used;
        h->lr = old.lr > 0.0f ? old.lr : PX_LR;
        h->migrated = 1;
        h->rng = old.rng ? old.rng : 0x2545f4914f6cdd1dull;
    }
    px_bind(px, base, px->len);
    return 1;
}

uint64_t sm_predict_bytes(uint64_t max_bytes) {
    uint64_t want = max_bytes / 8;
    if (want < SM_PX_MIN_BYTES) want = SM_PX_MIN_BYTES;
    if (want > SM_PX_MAX_BYTES) want = SM_PX_MAX_BYTES;
    return (want + 4095ull) & ~4095ull;
}

sm_predict *sm_predict_attach(void *base, size_t bytes) {
    sm_predict *px;
    px_header *h;
    if (!base || bytes < sizeof(px_header) + 4096) return NULL;
    px = (sm_predict *)calloc(1, sizeof(*px));
    if (!px) return NULL;
    h = (px_header *)base;
    if (h->magic == PX_MAGIC && h->version == PX_V1_VERSION) {
        px->base = base;
        px->len = bytes;
        if (!px_migrate_v1(px, (const px_header_v1 *)base)) {
            /* The region cannot hold the wider model: start it fresh rather
             * than run a model that does not fit. */
            memset(base, 0, sizeof(px_header));
        }
    }
    h = (px_header *)base;
    if (h->magic != PX_MAGIC || h->version != PX_VERSION || h->vocab_cap == 0 || h->dim < 1 ||
        h->stride < PX_WORD_HDR) {
        uint32_t dim, stride, vocab_cap, bucket_cap;
        px_choose_layout(bytes, &dim, &stride, &vocab_cap, &bucket_cap);
        if (px_region_need(dim, stride, vocab_cap, bucket_cap) > bytes) {
            free(px);
            return NULL;
        }
        /* Only the header and the small network are written: a fresh sparse
         * region already reads as zeros, so laying the model out costs no
         * disk and no resident pages until it is actually learned into. */
        memset(base, 0, sizeof(px_header) + (size_t)(dim * dim + dim) * sizeof(float));
        h->magic = PX_MAGIC;
        h->version = PX_VERSION;
        h->vocab_cap = vocab_cap;
        h->bucket_cap = bucket_cap;
        h->dim = dim;
        h->order = SM_PX_ORDER;
        h->window = SM_PX_CTX;
        h->stride = stride;
        h->lr = PX_LR;
        h->rng = 0x2545f4914f6cdd1dull;
    }
    px_bind(px, base, bytes);
    return px;
}

void sm_predict_detach(sm_predict *px) { free(px); }

/* --------------------------------------------------------------- training */
/* How many tokens pass between two corrections of the projection. The dense
 * update costs dim*dim, so the stride keeps the per-token cost roughly flat
 * as the width grows. */
static uint32_t px_grad_stride(uint32_t dim) { return dim >= 128 ? 32u : 8u; }

static void px_learn(sm_predict *px, const char *text, int weight) {
    px_tok toks[PX_TOKENS];
    int n, i;
    if (!px || !px->h || !text) return;
    n = px_tokenize(px, text, toks, PX_TOKENS, 1);
    if (n < 2) return;
    px->h->passages++;
    for (i = 1; i < n; i++) {
        px_bucket *bk[SM_PX_ORDER];
        uint32_t keys[SM_PX_ORDER];
        int k, nb = 0;
        if (!toks[i].id) continue;
        /* One probe per order, shared by the loss and the count: the bucket
         * table lives in the mmap, and every extra lookup is a cache miss. */
        for (k = 1; k <= SM_PX_ORDER && k <= i; k++) {
            keys[nb] = px_ctx_key(toks, i, k);
            bk[nb] = px_bucket_find(px, keys[nb], 0);
            nb++;
        }
        /* The sample decision rides on the token counter, not on the sample
         * counter: the sample counter only advances inside this block, so
         * gating on it froze the loss for good once it reached 2001. */
        if (px->h->loss_n < 2000 || (px->h->tokens & 3u) == 0) {
            double p = px_unigram(px, toks[i].id), loss;
            for (k = 0; k < nb; k++) p = px_bucket_p(bk[k], toks[i].id, p);
            if (p < 1e-9) p = 1e-9;
            loss = -log(p);
            if (px->h->loss_n == 0)
                px->h->loss_sum = loss;
            else
                px->h->loss_sum =
                    (1.0 - PX_LOSS_ALPHA * 4.0) * px->h->loss_sum + PX_LOSS_ALPHA * 4.0 * loss;
            px->h->loss_n++;
        }
        /* A passage the seed lived through (a conversation) is counted more
         * than once, so a handful of greetings can outweigh a shelf of
         * encyclopedic prose. The loss still measures each token once. */
        for (k = 0; k < nb; k++) {
            int w;
            for (w = 0; w < weight; w++) px_bucket_bump_at(px, keys[k], bk[k], toks[i].id);
        }
        /* The counts move on every token; the projection is corrected on a
         * stride that grows with its own width, so a wide model on a big
         * machine costs no more per passage than a narrow one on a phone. */
        if (px->h->grad_tick++ % px_grad_stride(px->h->dim) == 0) px_grad(px, toks, i);
        px->h->tokens++;
        px->h->total_words++;
    }
}

void sm_predict_learn(sm_predict *px, const char *text) { px_learn(px, text, 1); }

void sm_predict_learn_weighted(sm_predict *px, const char *text, int weight) {
    if (weight < 1) weight = 1;
    if (weight > SM_PX_WEIGHT_MAX) weight = SM_PX_WEIGHT_MAX;
    px_learn(px, text, weight);
}

double sm_predict_loss(const sm_predict *px) {
    if (!px || !px->h || !px->h->loss_n) return 0.0;
    return px->h->loss_sum;
}

uint64_t sm_predict_tokens(const sm_predict *px) { return px && px->h ? px->h->tokens : 0; }

int sm_predict_ready(const sm_predict *px) {
    if (!px || !px->h) return 0;
    /* The projection is corrected on a stride, so `updates` counts real
     * corrections rather than tokens: 120 of them is already a model that has
     * been reshaped by thousands of words. */
    return px->h->tokens >= 4000 && px->h->buckets_used >= 512 && px->h->updates >= 120;
}

/* Held-out loss: the same cross-entropy, computed without learning, so a
 * benchmark can show what the model knows rather than what it just wrote. */
double sm_predict_eval(sm_predict *px, const char *text) {
    px_tok toks[PX_TOKENS];
    int n, i, seen = 0;
    double sum = 0.0;
    if (!px || !px->h || !text) return 0.0;
    n = px_tokenize(px, text, toks, PX_TOKENS, 0);
    for (i = 1; i < n; i++) {
        double p;
        /* A word the model has never met is not skipped: it is a token it
         * cannot predict, and counting it is what makes the untrained score
         * honest rather than zero. */
        p = px_prob(px, toks, i);
        if (p < 1e-9) p = 1e-9;
        sum += -log(p);
        seen++;
    }
    return seen ? sum / (double)seen : 0.0;
}

/* ------------------------------------------------------------- decoding */
typedef struct {
    uint32_t tok;
    double score;
} px_cand;

typedef struct {
    uint32_t id;
    float weight;
    int used;
} px_kw;

static int px_add_cand(px_cand *list, int n, int max, uint32_t tok, double score) {
    int i;
    for (i = 0; i < n; i++) {
        if (list[i].tok == tok) {
            list[i].score += score;
            return n;
        }
    }
    if (n < max) {
        list[n].tok = tok;
        list[n].score = score;
        return n + 1;
    }
    return n;
}

static double px_cos(const float *a, const float *b, uint32_t dim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    uint32_t i;
    for (i = 0; i < dim; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na < 1e-9 || nb < 1e-9) return 0.0;
    return dot / sqrt(na * nb);
}

/* Candidate continuations, in the order a mind would consider them: what the
 * exact context says first, then what the embedding expects, then the words
 * the question was asked with and the words the cortex retrieved. */
static int px_gather(sm_predict *px, const px_tok *ctx, int nctx, px_kw *kw, int nkw,
                     const float *topic, int have_topic, px_cand *list, int max) {
    int n = 0, k, i, evidence = 0;
    static const double order_w[SM_PX_ORDER + 1] = {0.0, 0.08, 0.13, 0.24, 0.55};
    for (k = nctx; k >= 1; k--) {
        double w = order_w[k];
        px_bucket *b = px_bucket_find(px, px_ctx_key(ctx, nctx, k), 0);
        if (!b || !b->total) continue;
        evidence += (int)b->total;
        for (i = 0; i < b->n && i < SM_PX_NEXT; i++) {
            if (!b->next[i].cnt) continue;
            n = px_add_cand(list, n, max, b->next[i].tok,
                            w * (double)b->next[i].cnt / (double)b->total);
        }
    }
    /* Generalisation: the token whose vector the network expects, even if the
     * exact context has never been seen. When the context itself has been
     * seen often enough to predict, it is left to do the predicting. */
    if (evidence < 3 && px->w && px->h->tokens > 32) {
        uint32_t stride = px->h->vocab_cap / 512u;
        int seen = 0;
        float pred[SM_PX_DIM_MAX];
        px_predict_vec(px, ctx, nctx, pred);
        if (!stride) stride = 1;
        for (i = 0; i < (int)px->h->vocab_cap && seen < 512; i += (int)stride) {
            const px_word *w = px_word_at(px, (uint32_t)i + 1u);
            double sim;
            if (w->count < 2) continue;
            seen++;
            sim = px_cos(pred, px_vec_c(px, (uint32_t)i + 1u), px->h->dim);
            if (sim > 0.45) n = px_add_cand(list, n, max, (uint32_t)i + 1u, 0.16 * sim);
        }
    }
    /* Topic pull: a word that means something close to what the question and
     * the retrieved facts are about is always worth considering. */
    if (have_topic && topic) {
        uint32_t stride = px->h->vocab_cap / 512u;
        int seen = 0;
        if (!stride) stride = 1;
        for (i = 0; i < (int)px->h->vocab_cap && seen < 512 && n < max - 1; i += (int)stride) {
            const px_word *w = px_word_at(px, (uint32_t)i + 1u);
            double sim;
            if (w->count < 2 || !w->text[0] || px_punct(w->text[0])) continue;
            seen++;
            sim = px_cos(topic, px_vec_c(px, (uint32_t)i + 1u), px->h->dim);
            if (sim > 0.55) n = px_add_cand(list, n, max, (uint32_t)i + 1u, 0.10 * sim);
        }
    }
    if (n == 0) {
        /* Nothing is known about this context at all: fall back to the
         * frequent words sampled across the vocabulary, so the seed can still
         * open a sentence instead of falling silent. */
        uint32_t stride = px->h->vocab_cap / 256u;
        uint32_t i2;
        int picked = 0;
        if (!stride) stride = 1;
        for (i2 = 0; i2 < px->h->vocab_cap && picked < 8; i2 += stride) {
            const px_word *w = px_word_at(px, i2 + 1u);
            if (w->count < 3) continue;
            if (w->text[0] == '\0' || px_punct(w->text[0])) continue;
            n = px_add_cand(list, n, max, i2 + 1u, 0.02 + 0.001 * (double)w->count);
            picked++;
        }
    }
    /* The words the question was asked with, and the words the cortex
     * retrieved, are injected as candidates in their own right: a bias that
     * could only reweight what the passage already suggested could never
     * bring the answer back on topic. */
    for (k = 0; k < nkw && k < PX_KEYWORDS; k++) {
        if (!kw[k].id || kw[k].used) continue;
        n = px_add_cand(list, n, max, kw[k].id, 0.16 * (double)kw[k].weight);
    }
    return n;
}

static void px_emit(sm_predict *px, uint32_t tok, char *out, size_t cap, size_t *len,
                    int *at_start) {
    const char *text = px_word_text(px, tok);
    size_t tlen = strlen(text);
    if (!tlen || *len + tlen + 3 >= cap) return;
    if (!strcmp(text, "\n")) {
        out[(*len)++] = '\n';
        *at_start = 1;
        out[*len] = '\0';
        return;
    }
    if (px_space_before(text) && *len > 0 && out[*len - 1] != ' ' && out[*len - 1] != '\n' &&
        !strchr("([{/-", out[*len - 1]))
        out[(*len)++] = ' ';
    if (*at_start && isalpha((unsigned char)text[0])) {
        out[(*len)++] = (char)toupper((unsigned char)text[0]);
        if (tlen > 1) {
            memcpy(out + *len, text + 1, tlen - 1);
            *len += tlen - 1;
        }
        *at_start = 0;
    } else {
        memcpy(out + *len, text, tlen);
        *len += tlen;
        if (isalnum((unsigned char)text[0]) || text[0] == '_') *at_start = 0;
    }
    out[*len] = '\0';
}

static int px_is_boundary(const sm_predict *px, uint32_t tok) {
    const char *t = px_word_text(px, tok);
    return t[0] && !t[1] && strchr(".!?", t[0]) != NULL;
}

static uint32_t px_sample(sm_predict *px, px_cand *list, int n, float temperature) {
    double total = 0.0, pick;
    int i;
    if (n <= 0) return 0;
    if (temperature < 0.05f) temperature = 0.05f;
    for (i = 0; i < n; i++) {
        if (list[i].score <= 0.0) continue;
        list[i].score = pow(list[i].score, 1.0 / (double)temperature);
        total += list[i].score;
    }
    if (total <= 0.0) return list[0].tok;
    pick = px_unit(px) * total;
    for (i = 0; i < n; i++) {
        if (list[i].score <= 0.0) continue;
        pick -= list[i].score;
        if (pick <= 0.0) return list[i].tok;
    }
    return list[n - 1].tok;
}

/* The shared decode loop. `anchor` turns on the rule that a reply which has
 * drifted away from every word it was asked about is pulled back: when the
 * context predicts nothing worth saying and no keyword has been used for a
 * while, the next token is the question's own word. That is what keeps an
 * answer an answer instead of a passage that happened to follow. */
static size_t px_decode(sm_predict *px, const px_tok *seed, int nseed, px_kw *kw, int nkw,
                        const float *topic, int have_topic, char *out, size_t cap,
                        int sentences, float temperature, int anchor) {
    px_tok ctx[SM_PX_CTX];
    int nctx = 0, i, emitted = 0, words = 0, done = 0, since_kw = 0;
    uint32_t last_word = 0;
    size_t len = 0;
    int at_start = 1;
    if (!px || !px->h || !out || cap < 8) return 0;
    out[0] = '\0';
    if (!px->h->tokens) return 0;
    for (i = nseed > SM_PX_CTX ? nseed - SM_PX_CTX : 0; i < nseed; i++) ctx[nctx++] = seed[i];
    for (i = 0; i < sentences * 24 && emitted < 240; i++) {
        px_cand list[64];
        int n = px_gather(px, ctx, nctx, kw, nkw, topic, have_topic, list, 64);
        uint32_t tok;
        int j, back, best = -1;
        if (n <= 0) break;
        for (j = 0; j < n; j++)
            if (best < 0 || list[j].score > list[best].score) best = j;
        /* The anchor: nothing is being predicted with any confidence and the
         * answer has not touched the question for a while, so take the
         * question's own word. */
        if (anchor && words >= 2 && since_kw > 6 && list[best].score < 0.10) {
            int pick = -1;
            for (j = 0; j < nkw; j++)
                if (kw[j].id && !kw[j].used && (pick < 0 || kw[j].weight > kw[pick].weight)) pick = j;
            if (pick >= 0) {
                tok = kw[pick].id;
                goto have_token;
            }
        }
        /* A word just said is worth less than a word not yet said: without
         * this a confident model loops on its own favourite token. */
        for (j = 0; j < n; j++)
            for (back = 0; back < SM_PX_CTX && back < nctx; back++)
                if (list[j].tok == ctx[nctx - 1 - back].id) list[j].score *= 0.35;
        tok = px_sample(px, list, n, temperature);
        if (!tok) break;
        {
            const char *tt = px_word_text(px, tok);
            int tries = 0;
            while (tt[0] && px_punct(tt[0]) && !tt[1] && words < 4 && tries < 4) {
                for (j = 0; j < n; j++)
                    if (list[j].tok == tok) list[j].score = 0.0;
                tok = px_sample(px, list, n, temperature);
                if (!tok) break;
                tt = px_word_text(px, tok);
                tries++;
            }
            if (!tok) break;
        }
    have_token:
        for (j = 0; j < nkw; j++)
            if (kw[j].id == tok) {
                kw[j].used = 1;
                since_kw = 0;
            }
        since_kw++;
        {
            const char *tt = px_word_text(px, tok);
            if (tt[0] && px_punct(tt[0]) && !tt[1]) {
                if (words < 4) {
                    /* Too short to stop: keep the stop in the context and
                     * read on, so the same prediction is not drawn again
                     * forever from an unchanged context. */
                    if (nctx < SM_PX_CTX) {
                        ctx[nctx].id = tok;
                        nctx++;
                    } else {
                        memmove(ctx, ctx + 1, sizeof(ctx[0]) * (SM_PX_CTX - 1));
                        ctx[SM_PX_CTX - 1].id = tok;
                    }
                    at_start = 1;
                    continue;
                }
                px_emit(px, tok, out, cap, &len, &at_start);
                emitted++;
                done++;
                if (done >= sentences) break;
                nctx = 0;
                if (last_word) {
                    ctx[0].id = last_word;
                    ctx[0].punct = 0;
                    nctx = 1;
                }
                at_start = 1;
                continue;
            }
        }
        px_emit(px, tok, out, cap, &len, &at_start);
        emitted++;
        if (isalnum((unsigned char)px_word_text(px, tok)[0])) words++;
        if (!px_is_boundary(px, tok)) last_word = tok;
        if (nctx < SM_PX_CTX) {
            ctx[nctx].id = tok;
            nctx++;
        } else {
            memmove(ctx, ctx + 1, sizeof(ctx[0]) * (SM_PX_CTX - 1));
            ctx[SM_PX_CTX - 1].id = tok;
        }
    }
    /* Close an unfinished sentence, then tidy the seams: a corpus that
     * writes ",." or ".;?" must not teach the seed to write them too. */
    while (len > 0 && out[len - 1] == ' ') len--;
    if (len && !strchr(".!?\n", out[len - 1]) && len + 2 < cap) out[len++] = '.';
    out[len] = '\0';
    {
        size_t r = 0, w = 0;
        while (r < len) {
            char ch = out[r];
            int is_p = strchr(".,!?;:", ch) != NULL;
            if (is_p && w > 0 && strchr(".,!?;:", out[w - 1])) {
                char prev = out[w - 1];
                int strong_prev = strchr(".!?", prev) != NULL;
                int strong_now = strchr(".!?", ch) != NULL;
                if (strong_prev && !strong_now) {
                    r++;
                    continue;
                }
                if (strong_prev && strong_now && prev == ch) {
                    r++;
                    continue;
                }
                w--;
            }
            out[w++] = ch;
            r++;
        }
        out[w] = '\0';
        len = w;
    }
    if (words < 4) {
        out[0] = '\0';
        return 0;
    }
    return len;
}

/* Collect the words a piece of text was *about*: alphabetic, at least three
 * letters, not a function word, and met often enough to be speakable. */
static int px_keywords(sm_predict *px, const char *text, float weight, px_kw *out, int max,
                       int *n) {
    px_tok toks[128];
    int i, nt = px_tokenize(px, text ? text : "", toks, 128, 0);
    for (i = 0; i < nt && *n < max; i++) {
        const char *w = px_word_text(px, toks[i].id);
        int k, dup = 0;
        if (!toks[i].id || !w[0] || px_punct(w[0]) || strlen(w) < 3) continue;
        if (!isalpha((unsigned char)w[0]) || px_is_stop(w)) continue;
        if (px_word_at(px, toks[i].id)->count < 2) continue;
        for (k = 0; k < *n; k++)
            if (out[k].id == toks[i].id) {
                if (out[k].weight < weight) out[k].weight = weight;
                dup = 1;
                break;
            }
        if (dup) continue;
        out[*n].id = toks[i].id;
        out[*n].weight = weight;
        out[*n].used = 0;
        (*n)++;
    }
    return *n;
}

/* The average meaning of the words the answer must stay close to. */
static int px_topic_vec(sm_predict *px, const px_kw *kw, int nkw, float *topic) {
    uint32_t dim = px->h->dim, a;
    int i, used = 0;
    for (a = 0; a < dim; a++) topic[a] = 0.0f;
    for (i = 0; i < nkw; i++) {
        const float *v;
        if (!kw[i].id) continue;
        v = px_word_vec(px, kw[i].id);
        for (a = 0; a < dim; a++) topic[a] += kw[i].weight * v[a];
        used++;
    }
    if (!used) return 0;
    {
        double nrm = 0.0;
        for (a = 0; a < dim; a++) nrm += (double)topic[a] * topic[a];
        nrm = sqrt(nrm);
        if (nrm < 1e-9) return 0;
        for (a = 0; a < dim; a++) topic[a] = (float)(topic[a] / nrm);
    }
    return 1;
}

size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature) {
    px_tok seed[128];
    px_kw kw[PX_KEYWORDS];
    float topic[SM_PX_DIM_MAX];
    int nseed, nkw = 0, have_topic;
    if (!px || !px->h) return 0;
    nseed = px_tokenize(px, prompt ? prompt : "", seed, 128, 0);
    px_keywords(px, bias, 0.7f, kw, PX_KEYWORDS, &nkw);
    have_topic = px_topic_vec(px, kw, nkw, topic);
    return px_decode(px, seed, nseed, kw, nkw, topic, have_topic, out, cap, sentences,
                     temperature, 0);
}

size_t sm_predict_answer(sm_predict *px, const char *question, const char *facts, char *out,
                         size_t cap, int sentences, float temperature) {
    px_tok seed[128];
    px_kw kw[PX_KEYWORDS];
    float topic[SM_PX_DIM_MAX];
    int nseed, nkw = 0, have_topic;
    if (!px || !px->h) return 0;
    nseed = px_tokenize(px, question ? question : "", seed, 128, 0);
    /* The question's own words carry the full weight; the retrieved facts
     * carry half, because they say what the seed knows rather than what was
     * asked. */
    px_keywords(px, question, 1.0f, kw, PX_KEYWORDS, &nkw);
    px_keywords(px, facts, 0.55f, kw, PX_KEYWORDS, &nkw);
    have_topic = px_topic_vec(px, kw, nkw, topic);
    return px_decode(px, seed, nseed, kw, nkw, topic, have_topic, out, cap, sentences,
                     temperature, 1);
}

float sm_predict_confidence(sm_predict *px, const char *prompt) {
    px_tok toks[128];
    px_cand list[64];
    int n, i, m;
    double best = 0.0, sum = 0.0;
    if (!px || !px->h || !px->h->tokens) return 0.0f;
    n = px_tokenize(px, prompt ? prompt : "", toks, 128, 0);
    m = px_gather(px, toks + (n > SM_PX_CTX ? n - SM_PX_CTX : 0),
                  n < SM_PX_CTX ? n : SM_PX_CTX, NULL, 0, NULL, 0, list, 64);
    for (i = 0; i < m; i++) {
        if (list[i].score > best) best = list[i].score;
        sum += list[i].score;
    }
    if (sum <= 0.0) return 0.0f;
    return (float)(best / sum > 1.0 ? 1.0 : best / sum);
}

/* How often the model's own best candidate is the token that actually came
 * next, counted only where it had a candidate at all. */
double sm_predict_eval_acc(sm_predict *px, const char *text) {
    px_tok toks[PX_TOKENS];
    int n, i, hit = 0, seen = 0;
    if (!px || !px->h || !text) return 0.0;
    n = px_tokenize(px, text, toks, PX_TOKENS, 0);
    for (i = 1; i < n; i++) {
        px_cand list[64];
        int k = i < SM_PX_CTX ? i : SM_PX_CTX;
        int m, j, best = -1;
        if (!toks[i].id) {
            seen++; /* no candidate can be right about an unknown word */
            continue;
        }
        m = px_gather(px, toks + i - k, k, NULL, 0, NULL, 0, list, 64);
        if (m <= 0) continue;
        seen++;
        for (j = 0; j < m; j++)
            if (best < 0 || list[j].score > list[best].score) best = j;
        if (list[best].tok == toks[i].id) hit++;
    }
    return seen ? (double)hit / (double)seen : 0.0;
}

/* Build a v1 region in memory, migrate it, and report what survived. This is
 * the migration the seed performs on a cortex written by an older build: the
 * words keep their text and counts, the vectors keep their first 32 floats,
 * the context buckets keep their continuations, and the counters survive. */
int sm_predict_migrate_selftest(char *out, size_t cap) {
    size_t bytes = (size_t)32 << 20;
    void *buf = calloc(1, bytes);
    px_header_v1 *o;
    sm_predict *px;
    char *old_words;
    char *old_buckets;
    uint32_t i, kept_words = 0, kept_buckets = 0, first_id = 0;
    int ok = 0;
    if (!buf) return 0;
    o = (px_header_v1 *)buf;
    o->magic = PX_MAGIC;
    o->version = PX_V1_VERSION;
    o->vocab_cap = SM_PX_VOCAB;
    o->dim = 32;
    o->order = 3;
    o->tokens = 4321;
    o->passages = 99;
    o->updates = 4321;
    o->loss_n = 4321;
    o->loss_sum = 3.5;
    o->vocab_used = 40;
    o->total_words = 4321;
    o->lr = PX_LR;
    o->rng = 0x123456789abcdefull;
    old_words = (char *)buf + sizeof(px_header_v1) + (32u * 32u + 32u) * sizeof(float);
    old_buckets = old_words + (size_t)SM_PX_VOCAB * px_round8(PX_WORD_HDR + 32u * sizeof(float));
    o->bucket_cap = (uint32_t)(((char *)buf + bytes - old_buckets) / sizeof(px_bucket));
    /* Forty words, each in the slot its hash picks, with a small vector. */
    for (i = 0; i < 40; i++) {
        char text[8];
        uint32_t hash, slot, id, j;
        px_word *w;
        float *v;
        snprintf(text, sizeof(text), "w%u", i);
        hash = px_hash(text, strlen(text));
        slot = hash % SM_PX_VOCAB;
        id = slot + 1u;
        w = (px_word *)(old_words + (size_t)slot * px_round8(PX_WORD_HDR + 32u * sizeof(float)));
        w->hash = hash;
        w->count = 10u + i;
        memcpy(w->text, text, strlen(text) + 1);
        v = (float *)((char *)w + PX_WORD_HDR);
        for (j = 0; j < 32u; j++) v[j] = 0.01f * (float)(i + j);
        if (!first_id) first_id = id;
    }
    /* One context bucket with two continuations, filed where the old table
     * would have put it. */
    {
        px_header lh;
        sm_predict scratch;
        px_bucket *b;
        memset(&lh, 0, sizeof(lh));
        memset(&scratch, 0, sizeof(scratch));
        lh.magic = PX_MAGIC;
        lh.version = PX_V1_VERSION;
        lh.vocab_cap = SM_PX_VOCAB;
        lh.bucket_cap = o->bucket_cap;
        lh.dim = 32;
        lh.stride = (uint32_t)px_round8(PX_WORD_HDR + 32u * sizeof(float));
        scratch.h = &lh;
        scratch.words = (px_word *)old_words;
        scratch.buckets = (px_bucket *)old_buckets;
        b = px_bucket_find(&scratch, 0xabcdefu, 1);
        if (b) {
            b->total = 7;
            b->n = 2;
            b->next[0].tok = first_id;
            b->next[0].cnt = 5;
            b->next[1].tok = 2;
            b->next[1].cnt = 2;
        }
    }
    px = sm_predict_attach(buf, bytes);
    if (px && px->h) {
        px_bucket *b = px_bucket_find(px, 0xabcdefu, 0);
        const char *txt = px_word_text(px, first_id);
        const float *vec = px_word_vec(px, first_id);
        kept_words = px->h->vocab_used;
        kept_buckets = b && b->total == 7 && b->next[0].cnt == 5 ? 1u : 0u;
        ok = px->h->migrated == 1 && px->h->version == PX_VERSION && px->h->dim >= SM_PX_DIM_MIN &&
             px->h->window == SM_PX_CTX && px->h->order == SM_PX_ORDER && px->h->tokens == 4321 &&
             px->h->loss_n == 4321 && px->h->vocab_used == 40 && !strcmp(txt, "w0") &&
             fabsf(vec[1] - 0.01f) < 1e-6f && kept_buckets;
        if (out)
            snprintf(out, cap,
                     "{\"ok\":%s,\"migrated\":%s,\"dim\":%u,\"window\":%u,\"order\":%u,"
                     "\"tokens\":%llu,\"words\":%u,\"buckets\":%u,\"first_word\":\"%s\"}",
                     ok ? "true" : "false", px->h->migrated ? "true" : "false", px->h->dim,
                     px->h->window, px->h->order, (unsigned long long)px->h->tokens, kept_words,
                     kept_buckets, txt);
        sm_predict_detach(px);
    } else if (out) {
        snprintf(out, cap, "{\"ok\":false,\"error\":\"attach failed\"}");
    }
    free(buf);
    return ok;
}

void sm_predict_stats(const sm_predict *px, char *out, size_t cap) {
    if (!out || !cap) return;
    if (!px || !px->h) {
        snprintf(out, cap, "{\"on\":false,\"tokens\":0,\"vocab\":0,\"contexts\":0,"
                           "\"loss\":0,\"ready\":false,\"bytes\":0,\"loss_gate\":%.1f,"
                           "\"speaks\":false}", SM_PX_LOSS_GATE);
        return;
    }
    snprintf(out, cap,
             "{\"on\":true,\"tokens\":%llu,\"passages\":%llu,\"updates\":%llu,\"vocab\":%u,"
             "\"contexts\":%llu,\"loss\":%.3f,\"loss_n\":%llu,\"ready\":%s,\"bytes\":%zu,"
             "\"dim\":%u,"
             "\"window\":%u,\"order\":%u,\"migrated\":%s,\"loss_gate\":%.1f,"
             "\"speaks\":%s}",
             (unsigned long long)px->h->tokens, (unsigned long long)px->h->passages,
             (unsigned long long)px->h->updates, px->h->vocab_used,
             (unsigned long long)px->h->buckets_used, px->h->loss_sum,
             (unsigned long long)px->h->loss_n, sm_predict_ready(px) ? "true" : "false",
             px->len, px->h->dim, px->h->window,
             px->h->order, px->h->migrated ? "true" : "false", SM_PX_LOSS_GATE,
             (sm_predict_ready(px) && px->h->loss_sum < SM_PX_LOSS_GATE) ? "true" : "false");
}
