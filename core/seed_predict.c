/* The predictive core: embeddings, a context network and a bucket table.
 *
 * See seed_predict.h. Everything here is POD inside the cortex map: no
 * allocation, no libc state, so the model streams with the organ and the
 * process stays small however large the map is.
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
#define PX_VERSION 1u
#define PX_PROBES 8          /* buckets tried before giving up */
#define PX_WORD_PROBES 8     /* slots tried per token lookup */
#define PX_TOKENS 256        /* tokens per passage */
#define PX_BIAS 16           /* words the cortex retrieval may boost */
#define PX_LR 0.035f
#define PX_LOSS_ALPHA 0.002  /* running mean of the next-token loss */
#define PX_DISCOUNT 0.75     /* mass a context gives up to the order below */

typedef struct {
    uint32_t hash;
    uint32_t count;
    char text[24];
    float vec[SM_PX_DIM];
} px_word;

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
} px_header;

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

/* ------------------------------------------------------------- vocabulary */
static uint32_t px_word_id(sm_predict *px, const char *text, size_t len, int create) {
    uint32_t hash, slot, i;
    if (!px->words || px->h->vocab_cap == 0) return 0;
    if (len >= sizeof(px->words[0].text)) len = sizeof(px->words[0].text) - 1;
    hash = px_hash(text, len);
    slot = hash % px->h->vocab_cap;
    for (i = 0; i < PX_WORD_PROBES; i++) {
        px_word *w = &px->words[(slot + i) % px->h->vocab_cap];
        if (w->count == 0) {
            int j;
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
            for (j = 0; j < SM_PX_DIM; j++) {
                uint32_t v = (hash >> ((j * 7) % 24)) * 2654435761u + (uint32_t)j * 40503u;
                w->vec[j] = ((float)((v >> 8) & 0xffffu) / 65535.0f - 0.5f) * 0.16f;
            }
            return (uint32_t)((slot + i) % px->h->vocab_cap) + 1u;
        }
        if (w->hash == hash && strlen(w->text) == len && !memcmp(w->text, text, len)) {
            if (create > 1 && w->count < 0xffffffffu) w->count++;
            return (uint32_t)((slot + i) % px->h->vocab_cap) + 1u;
        }
    }
    return 0; /* the table is full: the token is still read, just not stored */
}

static const char *px_word_text(const sm_predict *px, uint32_t id) {
    if (!px->words || !id || id > px->h->vocab_cap) return "";
    return px->words[id - 1].text;
}

static const float *px_word_vec(const sm_predict *px, uint32_t id) {
    static const float zero[SM_PX_DIM];
    if (!px->words || !id || id > px->h->vocab_cap) return zero;
    return px->words[id - 1].vec;
}

/* --------------------------------------------------------------- tokens */
static int px_tokenize(sm_predict *px, const char *text, px_tok *out, int max, int count) {
    char buf[24];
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
    return ((double)px->words[tok - 1].count + 0.5) / (total + 0.5 * vocab);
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
 * below it, so an unseen trigram falls back smoothly to its bigram, its word
 * and finally the vocabulary. This is a real distribution, so the loss it
 * reports is a real cross-entropy rather than a score. */
static double px_prob(const sm_predict *px, const px_tok *t, int i) {
    double p = px_unigram(px, t[i].id);
    int k;
    for (k = 1; k <= SM_PX_CONTEXT && k <= i; k++) {
        px_bucket *b = px_bucket_find((sm_predict *)px, px_ctx_key(t, i, k), 0);
        if (!b || !b->total) continue;
        p = px_bucket_p(b, t[i].id, p);
    }
    return p > 1e-12 ? p : 1e-12;
}

/* ------------------------------------------------------------- gradient */
static void px_grad(sm_predict *px, const px_tok *t, int i) {
    float c[SM_PX_DIM], y[SM_PX_DIM], e[SM_PX_DIM];
    const float *tgt;
    int k = i < SM_PX_CONTEXT ? i : SM_PX_CONTEXT;
    int a, b;
    float lr = px->h->lr;
    if (!px->w || k == 0) return;
    for (a = 0; a < SM_PX_DIM; a++) c[a] = 0.0f;
    for (b = 0; b < k; b++) {
        const float *v = px_word_vec(px, t[i - k + b].id);
        for (a = 0; a < SM_PX_DIM; a++) c[a] += v[a];
    }
    for (a = 0; a < SM_PX_DIM; a++) c[a] /= (float)k;
    for (a = 0; a < SM_PX_DIM; a++) {
        float s = px->b[a];
        for (b = 0; b < SM_PX_DIM; b++) s += px->w[a * SM_PX_DIM + b] * c[b];
        y[a] = s;
    }
    tgt = px_word_vec(px, t[i].id);
    for (a = 0; a < SM_PX_DIM; a++) {
        float d = y[a] - tgt[a];
        if (d > 2.0f) d = 2.0f;
        if (d < -2.0f) d = -2.0f;
        e[a] = d;
    }
    /* W -= lr e cT ; b -= lr e ; the target vector chases the prediction and
     * the context vectors move by the transposed error. */
    for (a = 0; a < SM_PX_DIM; a++) {
        for (b = 0; b < SM_PX_DIM; b++) px->w[a * SM_PX_DIM + b] -= lr * e[a] * c[b];
        px->b[a] -= lr * e[a];
    }
    if (t[i].id && t[i].id <= px->h->vocab_cap) {
        px_word *tw = &px->words[t[i].id - 1];
        for (a = 0; a < SM_PX_DIM; a++) tw->vec[a] -= lr * e[a];
    }
    {
        /* The transpose is the same vector for every context token, so it is
         * computed once: this loop runs on every token the seed ever reads. */
        float g[SM_PX_DIM];
        for (a = 0; a < SM_PX_DIM; a++) {
            float sum = 0.0f;
            int j;
            for (j = 0; j < SM_PX_DIM; j++) sum += px->w[j * SM_PX_DIM + a] * e[j];
            g[a] = lr * sum / (float)k;
        }
        for (b = 0; b < k; b++) {
            uint32_t id = t[i - k + b].id;
            px_word *cw;
            if (!id || id > px->h->vocab_cap) continue;
            cw = &px->words[id - 1];
            for (a = 0; a < SM_PX_DIM; a++) cw->vec[a] += g[a];
        }
    }
    px->h->updates++;
}

/* ----------------------------------------------------------------- layout */
static void px_layout(size_t bytes, uint32_t *vocab_cap, uint32_t *bucket_cap, size_t *need) {
    size_t fixed = sizeof(px_header) + (size_t)(SM_PX_DIM * SM_PX_DIM + SM_PX_DIM) * sizeof(float);
    size_t words = (size_t)SM_PX_VOCAB * sizeof(px_word);
    size_t rest;
    *vocab_cap = SM_PX_VOCAB;
    if (fixed + words >= bytes) {
        *vocab_cap = (uint32_t)((bytes > fixed ? bytes - fixed : 0) / 2 / sizeof(px_word));
        if (*vocab_cap > SM_PX_VOCAB) *vocab_cap = SM_PX_VOCAB;
        words = (size_t)*vocab_cap * sizeof(px_word);
    }
    rest = bytes > fixed + words ? bytes - fixed - words : 0;
    *bucket_cap = (uint32_t)(rest / sizeof(px_bucket));
    if (*bucket_cap < 1024) *bucket_cap = 1024;
    *need = fixed + words + (size_t)*bucket_cap * sizeof(px_bucket);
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
    uint32_t vocab_cap, bucket_cap;
    size_t need;
    if (!base || bytes < sizeof(px_header) + 4096) return NULL;
    px_layout(bytes, &vocab_cap, &bucket_cap, &need);
    if (need > bytes) return NULL;
    px = (sm_predict *)calloc(1, sizeof(*px));
    if (!px) return NULL;
    px->base = base;
    px->len = bytes;
    h = (px_header *)base;
    if (h->magic != PX_MAGIC || h->version != PX_VERSION || h->vocab_cap == 0) {
        /* Only the header and the small network are written: a fresh sparse
         * region already reads as zeros, so laying the model out costs no
         * disk and no resident pages until it is actually learned into. */
        memset(base, 0, sizeof(px_header) + (size_t)(SM_PX_DIM * SM_PX_DIM + SM_PX_DIM) *
                                        sizeof(float));
        h->magic = PX_MAGIC;
        h->version = PX_VERSION;
        h->vocab_cap = vocab_cap;
        h->bucket_cap = bucket_cap;
        h->dim = SM_PX_DIM;
        h->order = SM_PX_CONTEXT;
        h->lr = PX_LR;
        h->rng = 0x2545f4914f6cdd1dull;
    }
    px->h = h;
    px->w = (float *)((char *)base + sizeof(px_header));
    px->b = px->w + SM_PX_DIM * SM_PX_DIM;
    px->words = (px_word *)(px->b + SM_PX_DIM);
    px->buckets = (px_bucket *)(px->words + h->vocab_cap);
    return px;
}

void sm_predict_detach(sm_predict *px) { free(px); }

/* --------------------------------------------------------------- training */
void sm_predict_learn(sm_predict *px, const char *text) {
    px_tok toks[PX_TOKENS];
    int n, i;
    if (!px || !px->h || !text) return;
    n = px_tokenize(px, text, toks, PX_TOKENS, 1);
    if (n < 2) return;
    px->h->passages++;
    for (i = 1; i < n; i++) {
        px_bucket *bk[SM_PX_CONTEXT];
        uint32_t keys[SM_PX_CONTEXT];
        int k, nb = 0;
        if (!toks[i].id) continue;
        /* One probe per order, shared by the loss and the count: the bucket
         * table lives in the mmap, and every extra lookup is a cache miss. */
        for (k = 1; k <= SM_PX_CONTEXT && k <= i; k++) {
            keys[nb] = px_ctx_key(toks, i, k);
            bk[nb] = px_bucket_find(px, keys[nb], 0);
            nb++;
        }
        if (px->h->loss_n < 2000 || (px->h->loss_n & 3u) == 0) {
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
        for (k = 0; k < nb; k++) px_bucket_bump_at(px, keys[k], bk[k], toks[i].id);
        px_grad(px, toks, i);
        px->h->tokens++;
        px->h->total_words++;
    }
}

double sm_predict_loss(const sm_predict *px) {
    if (!px || !px->h || !px->h->loss_n) return 0.0;
    return px->h->loss_sum;
}

uint64_t sm_predict_tokens(const sm_predict *px) { return px && px->h ? px->h->tokens : 0; }

int sm_predict_ready(const sm_predict *px) {
    if (!px || !px->h) return 0;
    return px->h->tokens >= 4000 && px->h->buckets_used >= 512 && px->h->updates >= 4000;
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

/* ------------------------------------------------------------- generation */
typedef struct {
    uint32_t tok;
    double score;
} px_cand;

static double px_cos(const float *a, const float *b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    int i;
    for (i = 0; i < SM_PX_DIM; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na < 1e-9 || nb < 1e-9) return 0.0;
    return dot / sqrt(na * nb);
}

static void px_predict_vec(sm_predict *px, const px_tok *ctx, int k, float *out) {
    float c[SM_PX_DIM];
    int a, b;
    for (a = 0; a < SM_PX_DIM; a++) c[a] = 0.0f;
    for (b = 0; b < k; b++) {
        const float *v = px_word_vec(px, ctx[b].id);
        for (a = 0; a < SM_PX_DIM; a++) c[a] += v[a];
    }
    if (k > 0)
        for (a = 0; a < SM_PX_DIM; a++) c[a] /= (float)k;
    for (a = 0; a < SM_PX_DIM; a++) {
        float s = px->b ? px->b[a] : 0.0f;
        if (px->w)
            for (b = 0; b < SM_PX_DIM; b++) s += px->w[a * SM_PX_DIM + b] * c[b];
        out[a] = s;
    }
}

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

static int px_gather(sm_predict *px, const px_tok *ctx, int nctx, const uint32_t *bias, int nbias,
                     px_cand *list, int max) {
    int n = 0, k, i, evidence = 0;
    float pred[SM_PX_DIM];
    for (k = nctx; k >= 1; k--) {
        double w = k == 3 ? 0.70 : (k == 2 ? 0.20 : 0.10);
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
        px_predict_vec(px, ctx, nctx, pred);
        for (i = 0; i < (int)px->h->vocab_cap && seen < 512; i += (int)(stride ? stride : 1)) {
            const px_word *w = &px->words[i];
            double sim;
            if (w->count < 2) continue;
            seen++;
            sim = px_cos(pred, w->vec);
            if (sim > 0.45) n = px_add_cand(list, n, max, (uint32_t)i + 1u, 0.16 * sim);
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
            const px_word *w = &px->words[i2];
            if (w->count < 3) continue;
            if (w->text[0] == '\0' || px_punct(w->text[0])) continue;
            n = px_add_cand(list, n, max, i2 + 1u, 0.02 + 0.001 * (double)w->count);
            picked++;
        }
    }
    /* The cortex's own retrieval tips the scale towards what the thought is
     * about, without overruling what the context actually predicts. */
    for (i = 0; i < n; i++)
        for (k = 0; k < nbias; k++)
            if (list[i].tok == bias[k]) list[i].score *= 1.7;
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

/* How often the model's own best candidate is the token that actually came
 * next, counted only where it had a candidate at all. */
double sm_predict_eval_acc(sm_predict *px, const char *text) {
    px_tok toks[PX_TOKENS];
    int n, i, hit = 0, seen = 0;
    if (!px || !px->h || !text) return 0.0;
    n = px_tokenize(px, text, toks, PX_TOKENS, 0);
    for (i = 1; i < n; i++) {
        px_cand list[48];
        int k = i < SM_PX_CONTEXT ? i : SM_PX_CONTEXT;
        int m, j, best = -1;
        if (!toks[i].id) {
            seen++; /* no candidate can be right about an unknown word */
            continue;
        }
        m = px_gather(px, toks + i - k, k, NULL, 0, list, 48);
        if (m <= 0) continue;
        seen++;
        for (j = 0; j < m; j++)
            if (best < 0 || list[j].score > list[best].score) best = j;
        if (list[best].tok == toks[i].id) hit++;
    }
    return seen ? (double)hit / (double)seen : 0.0;
}

size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature) {
    px_tok ctx[SM_PX_CONTEXT];
    px_tok prompt_toks[64];
    px_tok bias_toks[64];
    uint32_t bias_ids[PX_BIAS];
    int nctx = 0, np, nb, i, emitted = 0, words = 0, done = 0;
    uint32_t last_word = 0;
    size_t len = 0;
    int at_start = 1;
    if (!px || !px->h || !out || cap < 8) return 0;
    out[0] = '\0';
    if (!px->h->tokens) return 0;
    np = px_tokenize(px, prompt ? prompt : "", prompt_toks, 64, 0);
    nb = px_tokenize(px, bias ? bias : "", bias_toks, 64, 0);
    for (i = 0; i < nb && i < PX_BIAS; i++) bias_ids[i] = bias_toks[i].id;
    nb = nb < PX_BIAS ? nb : PX_BIAS;
    for (i = 0; i < SM_PX_CONTEXT; i++) {
        ctx[i].id = 0;
        ctx[i].punct = 0;
    }
    for (i = np > SM_PX_CONTEXT ? np - SM_PX_CONTEXT : 0; i < np; i++) ctx[nctx++] = prompt_toks[i];
    for (i = 0; i < sentences * 24 && emitted < 240; i++) {
        px_cand list[48];
        int n = px_gather(px, ctx, nctx, bias_ids, nb, list, 48);
        uint32_t tok;
        int j, back;
        if (n <= 0) break;
        /* A word just said is worth less than a word not yet said: without
         * this a confident model loops on its own favourite token. */
        for (j = 0; j < n; j++)
            for (back = 0; back < SM_PX_CONTEXT && back < nctx; back++)
                if (list[j].tok == ctx[nctx - 1 - back].id) list[j].score *= 0.35;
        tok = px_sample(px, list, n, temperature);
        if (!tok) break;
        /* A full stop before the phrase has said anything is the model
         * ending a sentence it has not begun: strike that candidate and draw
         * again rather than answer in two words. */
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
        {
            const char *tt = px_word_text(px, tok);
            if (tt[0] && px_punct(tt[0]) && !tt[1]) {
                if (words < 4) {
                    /* Too short to stop: keep the stop in the context and
                     * read on, so the same prediction is not drawn again
                     * forever from an unchanged context. */
                    if (nctx < SM_PX_CONTEXT) {
                        ctx[nctx].id = tok;
                        nctx++;
                    } else {
                        memmove(ctx, ctx + 1, sizeof(ctx[0]) * (SM_PX_CONTEXT - 1));
                        ctx[SM_PX_CONTEXT - 1].id = tok;
                    }
                    at_start = 1;
                    continue;
                }
            if (px_is_boundary(px, tok)) {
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
        }
        px_emit(px, tok, out, cap, &len, &at_start);
        emitted++;
        if (isalnum((unsigned char)px_word_text(px, tok)[0])) words++;
        if (!px_is_boundary(px, tok)) last_word = tok;
        if (nctx < SM_PX_CONTEXT) {
            ctx[nctx].id = tok;
            nctx++;
        } else {
            memmove(ctx, ctx + 1, sizeof(ctx[0]) * (SM_PX_CONTEXT - 1));
            ctx[SM_PX_CONTEXT - 1].id = tok;
        }
    }
    /* Close an unfinished sentence, then tidy the seams. */
    while (len > 0 && out[len - 1] == ' ') len--;
    if (len && !strchr(".!?\n", out[len - 1]) && len + 2 < cap) out[len++] = '.';
    out[len] = '\0';
    while (len >= 2 && out[len - 1] == '.' && out[len - 2] == '.') {
        out[len - 2] = '.';
        out[len - 1] = '\0';
        len--;
    }
    if (words < 4) {
        out[0] = '\0';
        return 0;
    }
    return len;
}

float sm_predict_confidence(sm_predict *px, const char *prompt) {
    px_tok toks[64], ctx[SM_PX_CONTEXT];
    px_cand list[48];
    int n, i, nctx = 0;
    double total = 0.0, best = 0.0;
    if (!px || !px->h || !px->h->tokens) return 0.0f;
    n = px_tokenize(px, prompt ? prompt : "", toks, 64, 0);
    for (i = n > SM_PX_CONTEXT ? n - SM_PX_CONTEXT : 0; i < n; i++) ctx[nctx++] = toks[i];
    if (!nctx) return 0.0f;
    n = px_gather(px, ctx, nctx, NULL, 0, list, 48);
    for (i = 0; i < n; i++) {
        if (list[i].score > best) best = list[i].score;
        total += list[i].score;
    }
    if (total <= 0.0) return 0.0f;
    return (float)(best / total);
}

void sm_predict_stats(const sm_predict *px, char *out, size_t cap) {
    uint32_t vocab = 0, i;
    if (!out || !cap) return;
    if (!px || !px->h) {
        snprintf(out, cap, "{\"on\":false,\"tokens\":0,\"loss\":0,\"ready\":false}");
        return;
    }
    for (i = 0; i < px->h->vocab_cap; i++)
        if (px->words[i].count) vocab++;
    snprintf(out, cap,
             "{\"on\":true,\"tokens\":%llu,\"passages\":%llu,\"updates\":%llu,\"vocab\":%u,"
             "\"contexts\":%llu,\"loss\":%.3f,\"ready\":%s,\"bytes\":%llu}",
             (unsigned long long)px->h->tokens, (unsigned long long)px->h->passages,
             (unsigned long long)px->h->updates, vocab,
             (unsigned long long)px->h->buckets_used, sm_predict_loss(px),
             sm_predict_ready(px) ? "true" : "false", (unsigned long long)px->len);
}
