/* SeedMind — continuous frame-delta vision.
 *
 * The browser (or any client) never sends pictures. It sends the cheap
 * statistics it already computes while diffing two downscaled frames: motion
 * energy, presence, scene salience, the motion centroid and a coarse
 * face-region luminance hash. This module turns that stream into visual
 * Mentalese glyphs and recognises the companion's face.
 */
#include "seed_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static float ema(float prev, float x, float alpha) {
    return prev <= 0.0f ? x : prev + alpha * (x - prev);
}

/* Hamming similarity of two 64-bit feature hashes, 0..1. */
static float hash_similarity(uint64_t a, uint64_t b) {
    uint64_t x = a ^ b;
    int same = 0, i;
    if (!a || !b) return 0.0f;
    for (i = 0; i < 64; i++) {
        if (!((x >> i) & 1ull)) same++;
    }
    return (float)same / 64.0f;
}

static void classify_scene(const sm_vision *v, char *out, size_t cap) {
    const char *motion = v->motion > 0.45f ? "busy" : v->motion > 0.12f ? "moving" : "still";
    const char *who = v->stranger ? "stranger" : v->recognized ? "friend" : "empty";
    snprintf(out, cap, "%s %s", motion, who);
}

static void coin_visual(sm_brain *b, const char *scene) {
    char gloss[SM_GLOSS_CAP];
    int i;
    snprintf(gloss, sizeof(gloss), "sight %s", scene);
    for (i = 1; i < (int)b->meta.lex_count; i++) {
        if (b->lex[i].alive && !strcmp(b->lex[i].gloss, gloss)) {
            snprintf(b->vision.glyph, sizeof(b->vision.glyph), "%s", b->lex[i].glyph);
            return;
        }
    }
    if (b->vision.coins >= 64) return;
    if (sm_lex_coin(b, gloss, 0, NULL, 0) > 0) {
        b->vision.coins++;
        snprintf(b->vision.glyph, sizeof(b->vision.glyph), "%s",
                 b->lex[b->meta.lex_count - 1].glyph);
    }
}

/* --------------------------------------------------------- adaptive seeing
 * Detail, region grid and sampling rate are read-outs of two things: how much
 * the seed has grown, and how much the frame itself carries. There is no
 * stage switch and no ceiling, so the organ sharpens continuously from cortex
 * awakening onward instead of waiting for a permission to see better. */

static float clamp01(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

/* 0 at cortex awakening (50B), approaching 1 a thousand-fold further along. */
static float capacity_detail(const sm_brain *b) {
    double p = (double)b->meta.params;
    if (p <= 5.0e10) return 0.0f;
    return clamp01((float)(log(p / 5.0e10) / log(1.0e5)));
}

static float adapt_detail(const sm_brain *b, const sm_frame *f) {
    float cue = 0.60f * clamp01(f->salience) + 0.40f * clamp01(f->motion);
    return clamp01(0.34f * capacity_detail(b) + 0.42f * cue + 0.24f * clamp01(b->meta.curiosity));
}

/* Visual acuity is a read-out of mass and of the workspace ceiling, and it is
 * continuous in both: nothing here is a stage switch or a slider.
 *
 *      1M -> 4      50B -> 64      2T -> 256     25T -> 512
 *    100T -> 1024   1P -> 1600
 *
 * Between anchors the width moves in log2, so growth reads as doubling
 * without ever jumping a whole tier, and the width is kept a multiple of four
 * so every eye is exactly 4:3. The workspace ceiling is the only cap: a
 * 120 MB eco phone sees 320 wide, a workstation 1600. */
static const double SM_ACUITY_P[] = {0.0, 1.0e6, 5.0e10, 2.0e12, 2.5e13, 1.0e14, 1.0e15};
static const double SM_ACUITY_W[] = {4.0, 4.0, 64.0, 256.0, 512.0, 1024.0, 1600.0};

uint32_t sm_acuity_cap(uint64_t ram_mb) {
    if (ram_mb == 0) ram_mb = 120;      /* the eco floor */
    if (ram_mb < 256) return 320;
    if (ram_mb < 512) return 512;
    if (ram_mb < 1024) return 768;
    if (ram_mb < 2048) return 1024;
    if (ram_mb < 4096) return 1280;
    return SM_RETINA_MAX_W;
}

void sm_vision_acuity(uint64_t params, uint64_t ram_mb, uint32_t *w, uint32_t *h) {
    const size_t n = sizeof(SM_ACUITY_P) / sizeof(SM_ACUITY_P[0]);
    double p = (double)params, t = 0.0, lw = 2.0;
    uint32_t cap = sm_acuity_cap(ram_mb);
    int width;
    size_t i;
    if (p >= SM_ACUITY_P[1]) {
        for (i = 1; i + 1 < n; i++)
            if (p <= SM_ACUITY_P[i + 1]) break;
        if (i + 1 >= n) i = n - 2;
        t = (log10(p) - log10(SM_ACUITY_P[i])) /
            (log10(SM_ACUITY_P[i + 1]) - log10(SM_ACUITY_P[i]));
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        lw = log2(SM_ACUITY_W[i]) + t * (log2(SM_ACUITY_W[i + 1]) - log2(SM_ACUITY_W[i]));
    }
    width = (int)(pow(2.0, lw) + 0.5);
    width = (width / 4) * 4;                       /* exact 4:3 at every step */
    if (width < (int)SM_RETINA_MIN_W) width = (int)SM_RETINA_MIN_W;
    if (width > (int)cap) width = (int)cap;
    if (width > (int)SM_RETINA_MAX_W) width = (int)SM_RETINA_MAX_W;
    *w = (uint32_t)width;
    *h = (uint32_t)(width / 4 * 3);
}

/* The retina is the eye of the moment: two float planes on the heap, sized
 * to what the seed has grown into. It is not part of the arena, so a seed
 * that is not looking costs nothing and a brain file never carries a pointer
 * or 15 MB of pixels. Reallocating keeps the block when the eye only shrinks
 * (a restarted brain re-grows into the same size). */
int sm_retina_ensure(sm_brain *b, uint32_t w, uint32_t h) {
    sm_retina *r;
    size_t n;
    float *cell;
    if (!b) return -1;
    r = &b->retina;
    if (w < SM_RETINA_MIN_W) w = SM_RETINA_MIN_W;
    if (h < 3u) h = 3u;
    if (w > SM_RETINA_MAX_W) w = SM_RETINA_MAX_W;
    if (h > SM_RETINA_MAX_H) h = SM_RETINA_MAX_H;
    n = (size_t)w * (size_t)h;
    if (r->cell && r->edge && r->cap >= n) {
        r->w = w;
        r->h = h;
        return 0;
    }
    cell = (float *)realloc(r->cell, n * sizeof(float));
    if (!cell) return -1;
    r->cell = cell;
    cell = (float *)realloc(r->edge, n * sizeof(float));
    if (!cell) return -1;
    r->edge = cell;
    r->cap = (uint32_t)n;
    r->w = w;
    r->h = h;
    if (w > r->peak_w) r->peak_w = w;
    if (h > r->peak_h) r->peak_h = h;
    return 0;
}

void sm_retina_free(sm_brain *b) {
    if (!b) return;
    free(b->retina.cell);
    free(b->retina.edge);
    b->retina.cell = NULL;
    b->retina.edge = NULL;
    b->retina.w = b->retina.h = b->retina.cap = 0;
}

/* Pool the live retina into the bounded impression the arena keeps. A small
 * eye is copied whole; a larger one is averaged down to 256x192, with the
 * sharpest contour in each block kept, so sleep replays a scene that still
 * has its edges. */
static void sm_retina_remember(sm_brain *b) {
    sm_seen *s = &b->seen;
    sm_retina *r = &b->retina;
    uint32_t mw, mh, x, y;
    if (!r->cell || !r->w || !r->h) return;
    mw = r->w < SM_SEEN_COLS ? r->w : SM_SEEN_COLS;
    mh = r->h < SM_SEEN_ROWS ? r->h : SM_SEEN_ROWS;
    if (mw == r->w && mh == r->h) {
        memcpy(s->cell, r->cell, (size_t)mw * mh * sizeof(float));
        memcpy(s->edge, r->edge, (size_t)mw * mh * sizeof(float));
    } else {
        for (y = 0; y < mh; y++) {
            uint32_t y0 = (uint32_t)((uint64_t)y * r->h / mh);
            uint32_t y1 = (uint32_t)((uint64_t)(y + 1) * r->h / mh);
            if (y1 <= y0) y1 = y0 + 1;
            if (y1 > r->h) y1 = r->h;
            for (x = 0; x < mw; x++) {
                uint32_t x0 = (uint32_t)((uint64_t)x * r->w / mw);
                uint32_t x1 = (uint32_t)((uint64_t)(x + 1) * r->w / mw);
                double acc = 0.0;
                float top = 0.0f;
                uint32_t gx, gy, n = 0;
                if (x1 <= x0) x1 = x0 + 1;
                if (x1 > r->w) x1 = r->w;
                for (gy = y0; gy < y1; gy++)
                    for (gx = x0; gx < x1; gx++) {
                        uint32_t i = gy * r->w + gx;
                        acc += (double)r->cell[i];
                        if (r->edge[i] > top) top = r->edge[i];
                        n++;
                    }
                s->cell[y * mw + x] = n ? (float)(acc / (double)n) : 0.0f;
                s->edge[y * mw + x] = top;
            }
        }
    }
    s->grid_w = mw;
    s->grid_h = mh;
    s->cells = mw * mh;
}

/* The dashboard's copy of the eye: a small header, then one byte of luminance
 * per cell and one byte of contour energy. 1600x1200 is 3.8 MB, written only
 * when a browser is actually watching. */
int sm_retina_dump(sm_brain *b, const char *path) {
    FILE *f;
    uint8_t hdr[10];
    uint8_t *row;
    uint32_t i, n;
    if (!b || !path || !*path) return -1;
    if (!b->retina.cell || !b->retina.edge || !b->retina.w || !b->retina.h) return -1;
    n = b->retina.w * b->retina.h;
    row = (uint8_t *)malloc(n);
    if (!row) return -1;
    f = fopen(path, "wb");
    if (!f) {
        free(row);
        return -1;
    }
    memcpy(hdr, "SMRT", 4);
    hdr[4] = 1;
    hdr[5] = 0;
    hdr[6] = (uint8_t)(b->retina.w & 255u);
    hdr[7] = (uint8_t)(b->retina.w >> 8);
    hdr[8] = (uint8_t)(b->retina.h & 255u);
    hdr[9] = (uint8_t)(b->retina.h >> 8);
    fwrite(hdr, 1, sizeof(hdr), f);
    for (i = 0; i < n; i++) row[i] = (uint8_t)(clamp01(b->retina.cell[i]) * 255.0f + 0.5f);
    fwrite(row, 1, n, f);
    for (i = 0; i < n; i++) row[i] = (uint8_t)(clamp01(b->retina.edge[i]) * 255.0f + 0.5f);
    fwrite(row, 1, n, f);
    free(row);
    fclose(f);
    b->retina.dumps++;
    return 0;
}

/* A camera frame, already reduced to luminance by the browser: w x h bytes,
 * or the same container sm_retina_dump writes. No image codec in the engine. */
int sm_retina_load_file(sm_brain *b, const char *path, uint32_t w, uint32_t h) {
    FILE *f;
    uint8_t hdr[10];
    uint8_t *raw = NULL;
    long size;
    uint32_t i, n, rw = w, rh = h, edge_at = 0;
    int container = 0;
    if (!b || !path || !*path) return -1;
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    if (size >= 10) {
        if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
            fclose(f);
            return -1;
        }
        if (!memcmp(hdr, "SMRT", 4)) {
            container = 1;
            rw = (uint32_t)hdr[6] | ((uint32_t)hdr[7] << 8);
            rh = (uint32_t)hdr[8] | ((uint32_t)hdr[9] << 8);
            size -= 10;
        } else {
            rewind(f);
        }
    }
    if (!rw || !rh || rw > SM_RETINA_MAX_W || rh > SM_RETINA_MAX_H) {
        fclose(f);
        return -1;
    }
    n = rw * rh;
    if (size < (long)n) {
        fclose(f);
        return -1;
    }
    raw = (uint8_t *)malloc((size_t)n * (container ? 2u : 1u));
    if (!raw) {
        fclose(f);
        return -1;
    }
    if (fread(raw, 1, (size_t)n * (container ? 2u : 1u), f) < (size_t)n) {
        free(raw);
        fclose(f);
        return -1;
    }
    fclose(f);
    if (sm_retina_ensure(b, rw, rh) != 0) {
        free(raw);
        return -1;
    }
    for (i = 0; i < n; i++) b->retina.cell[i] = (float)raw[i] / 255.0f;
    edge_at = container ? n : 0;
    if (edge_at) {
        for (i = 0; i < n; i++) b->retina.edge[i] = (float)raw[edge_at + i] / 255.0f;
    } else {
        uint32_t x, y;
        for (y = 0; y < rh; y++)
            for (x = 0; x < rw; x++) {
                uint32_t i2 = y * rw + x;
                float r = x + 1 < rw ? b->retina.cell[i2 + 1] : b->retina.cell[i2];
                float d = y + 1 < rh ? b->retina.cell[i2 + rw] : b->retina.cell[i2];
                b->retina.edge[i2] = clamp01(fabsf(b->retina.cell[i2] - r) +
                                             fabsf(b->retina.cell[i2] - d));
            }
    }
    free(raw);
    b->retina.loads++;
    return 0;
}

/* Where a frame's grid came from. A client that still sends 4x3 to a 256x192
 * eye is understood: the count alone names the layout it was drawn at, and
 * every grid this engine draws is 4:3, so the width is n * 4/3. */
static void source_dims(const sm_frame *f, int *sw, int *sh) {
    int n = f->cells;
    int w;
    if (n < 0) n = 0;
    if (n > SM_SEEN_MAX) n = SM_SEEN_MAX;
    if (f->cell_w > 0 && f->cell_h > 0 && f->cell_w * f->cell_h >= n) {
        *sw = f->cell_w;
        *sh = f->cell_h;
        return;
    }
    if (n == 0) { *sw = 0; *sh = 0; return; }
    w = (int)(sqrtf((float)n * 4.0f / 3.0f) + 0.5f);
    if (w > 0 && n % w == 0 && w * 3 == (n / w) * 4) {
        *sw = w;
        *sh = n / w;
        return;
    }
    *sw = (int)ceilf(sqrtf((float)n));
    *sh = (n + *sw - 1) / *sw;
}

/* One sample of a source grid at a continuous coordinate, bilinear and
 * clamped at the edges. When the source and the eye agree this is an exact
 * pass-through; when a 4x3 frame meets a 16x12 eye it is a clean upsample. */
static float sample_grid(const float *src, int sw, int sh, float fx, float fy) {
    int x0, y0, x1, y1;
    float tx, ty, a, b, c, d, top, bot;
    if (sw <= 0 || sh <= 0) return 0.0f;
    if (fx < 0.0f) fx = 0.0f;
    if (fy < 0.0f) fy = 0.0f;
    if (fx > (float)(sw - 1)) fx = (float)(sw - 1);
    if (fy > (float)(sh - 1)) fy = (float)(sh - 1);
    x0 = (int)fx;
    y0 = (int)fy;
    x1 = x0 + 1 < sw ? x0 + 1 : x0;
    y1 = y0 + 1 < sh ? y0 + 1 : y0;
    tx = fx - (float)x0;
    ty = fy - (float)y0;
    a = src[y0 * sw + x0];
    b = src[y0 * sw + x1];
    c = src[y1 * sw + x0];
    d = src[y1 * sw + x1];
    top = a + (b - a) * tx;
    bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

/* A 16-nibble layout signature at any acuity: the grid is pooled into 4x4
 * first, so the same scene reads the same at 4x3 and at 16x12. */
static uint64_t layout_hash(const sm_seen *s) {
    uint64_t h = 0;
    int py, px;
    for (py = 0; py < 4; py++) {
        int y0 = py * (int)s->grid_h / 4, y1 = (py + 1) * (int)s->grid_h / 4;
        if (y1 <= y0) y1 = y0 + 1;
        if (y1 > (int)s->grid_h) y1 = (int)s->grid_h;
        for (px = 0; px < 4; px++) {
            int x0 = px * (int)s->grid_w / 4, x1 = (px + 1) * (int)s->grid_w / 4;
            float sum = 0.0f;
            int gx, gy, n = 0;
            if (x1 <= x0) x1 = x0 + 1;
            if (x1 > (int)s->grid_w) x1 = (int)s->grid_w;
            for (gy = y0; gy < y1; gy++)
                for (gx = x0; gx < x1; gx++) {
                    sum += s->cell[gy * (int)s->grid_w + gx];
                    n++;
                }
            h = (h << 4) | (uint64_t)((int)((n ? sum / (float)n : 0.0f) * 15.0f) & 15);
        }
    }
    return h;
}

/* How different two layouts are, nibble by nibble (16 regions at most). */
static float pattern_novelty(uint64_t a, uint64_t b) {
    int i, diff = 0;
    if (!b) return 1.0f;
    for (i = 0; i < 16; i++)
        if (((a >> (i * 4)) & 15ull) != ((b >> (i * 4)) & 15ull)) diff++;
    return (float)diff / 16.0f;
}

static const char *const SM_FORMS[12] = {
    "triangle", "square", "disc", "ring", "stripe", "checker",
    "arc", "cross", "lattice", "wave", "pair", "spiral",
};

/* Implicit shapes, evaluated at a region centre in [-1, 1]^2. Cheap on
 * purpose: twelve of these cost a few microseconds. */
static int shape_inside(int form, float u, float v) {
    float r2 = u * u + v * v;
    switch (form) {
        case 0: return v <= 0.55f - 0.85f * fabsf(u) && v >= -0.55f;
        case 1: return fabsf(u) < 0.52f && fabsf(v) < 0.52f;
        case 2: return r2 < 0.32f;
        case 3: return r2 < 0.46f && r2 > 0.17f;
        case 4: return (((int)((u + 1.0f) * 2.5f)) & 1) == 0;
        case 5: return ((((int)((u + 1.0f) * 2.5f)) ^ ((int)((v + 1.0f) * 2.5f))) & 1) == 0;
        case 6: return r2 < 0.58f && r2 > 0.26f && v > -0.15f;
        case 7: return fabsf(u) < 0.17f || fabsf(v) < 0.17f;
        case 8: return fabsf(u * 3.0f - (float)((int)(u * 3.0f))) < 0.28f ||
                       fabsf(v * 3.0f - (float)((int)(v * 3.0f))) < 0.28f;
        case 9: return fabsf(v - 0.38f * sinf(u * 4.2f)) < 0.17f;
        case 10: return (u + 0.36f) * (u + 0.36f) + v * v < 0.15f ||
                        (u - 0.36f) * (u - 0.36f) + v * v < 0.15f;
        default: {
            float a = atan2f(v, u);
            float r = sqrtf(r2);
            return fabsf(r - (a / 6.2831853f + 0.5f) * 0.85f) < 0.11f;
        }
    }
}

/* Name a form once, the first time it is imagined. */
static void coin_form(sm_brain *b, int form) {
    sm_seen *s = &b->seen;
    char gloss[SM_GLOSS_CAP];
    int id;
    if (form < 0 || form >= 12) return;
    if (s->form_mask & (1u << (uint32_t)form)) return;
    snprintf(gloss, sizeof(gloss), "sight imagined %s", SM_FORMS[form]);
    id = sm_lex_coin(b, gloss, 0, NULL, 0);
    if (id <= 0) return;
    s->form_mask |= 1u << (uint32_t)form;
    s->glyphs++;
    snprintf(s->glyph, sizeof(s->glyph), "%s", b->lex[id].glyph);
    snprintf(b->vision.glyph, sizeof(b->vision.glyph), "%s", b->lex[id].glyph);
}

/* Push a visual observation into the world cluster, tagged with its glyph. */
static void learn_world(sm_brain *b, const sm_seen *s, int glyph_id, int contours, int form) {
    char text[112];
    int ids[1];
    if (!b->cortex || !sm_cortex_awake((sm_cortex *)b->cortex)) return;
    if (glyph_id <= 0) return;
    snprintf(text, sizeof(text), "sight %s shape %s contour %d depth %d region %u",
             s->scene[0] ? s->scene : "imagined",
             (form >= 0 && form < 12) ? SM_FORMS[form] : "layout",
             contours, (int)(s->depth * 9.0f), s->cells);
    ids[0] = glyph_id;
    if (sm_cortex_learn((sm_cortex *)b->cortex, text, ids, 1) > 0) b->seen.world_nodes++;
}

void sm_see(sm_brain *b, const sm_frame *f) {
    sm_seen *s;
    sm_retina *r;
    float detail, mean = 0.0f, var = 0.0f, depth, novelty, edge_mean = 0.0f;
    uint64_t pattern = 0;
    uint32_t rw, rh, rcells, i, contours = 0;
    int sw = 0, sh = 0, src_n, glyph_id = 0;

    if (!b || !f) return;
    s = &b->seen;
    detail = adapt_detail(b, f);
    /* The eye is the one the seed has grown into: a continuous read-out of
     * mass, capped only by the workspace ceiling. A client cannot ask for a
     * different one, so the retina and the server's picture cannot disagree. */
    sm_vision_acuity(b->meta.params, b->ram_budget_mb, &rw, &rh);
    if (sm_retina_ensure(b, rw, rh) != 0) return;
    r = &b->retina;
    rw = r->w;
    rh = r->h;
    rcells = rw * rh;
    source_dims(f, &sw, &sh);

    /* A camera or a screen also feeds the social/face organ. Imagination does
     * not: a synthesised shape must never become, or erode, the companion's
     * face anchor. */
    if (f->source != SM_SEEN_PRACTICE)
        sm_vision_ingest(b, f->motion, f->presence, f->salience, f->dx, f->dy, f->face);

    /* Every frame is read at the eye's own acuity. A smaller grid is
     * upsampled into it, a larger one is sampled down, so the client never
     * has to know what the seed has grown into. A preloaded frame is already
     * in the retina: the engine rasterised the room or loaded a camera frame
     * there, and the eye must not sample its own picture again. */
    if (!f->preloaded) {
        for (i = 0; i < rcells; i++) {
            if (sw <= 0 || sh <= 0) {
                r->cell[i] = 0.0f;
                r->edge[i] = 0.0f;
            } else {
                float fx = ((float)(i % (int)rw) + 0.5f) * (float)sw / (float)rw - 0.5f;
                float fy = ((float)(i / (int)rw) + 0.5f) * (float)sh / (float)rh - 0.5f;
                r->cell[i] = clamp01(sample_grid(f->cell, sw, sh, fx, fy));
                r->edge[i] = clamp01(sample_grid(f->edge, sw, sh, fx, fy));
            }
        }
    }

    /* Depth reads the scene's own spread. A frame that arrived as a grid is
     * measured on that grid, so a room is equally deep whether the client drew
     * it twelve times or a hundred and ninety-two; a preloaded retina has no
     * other source, so it is measured on the retina itself. Contours below are
     * always read at the retina's own acuity: a grown seed genuinely finds
     * more of them. */
    if (f->preloaded) {
        src_n = (int)rcells;
        for (i = 0; i < rcells; i++) {
            mean += r->cell[i];
            edge_mean += r->edge[i];
        }
    } else {
        src_n = sw > 0 && sh > 0 ? sw * sh : 0;
        if (src_n > f->cells) src_n = f->cells;
        for (i = 0; i < (uint32_t)src_n; i++) {
            mean += clamp01(f->cell[i]);
            edge_mean += clamp01(f->edge[i]);
        }
    }
    if (src_n > 0) {
        mean /= (float)src_n;
        edge_mean /= (float)src_n;
    }
    if (f->preloaded) {
        for (i = 0; i < rcells; i++) {
            float d = r->cell[i] - mean;
            var += d * d;
        }
    } else {
        for (i = 0; i < (uint32_t)src_n; i++) {
            float d = clamp01(f->cell[i]) - mean;
            var += d * d;
        }
    }
    if (src_n > 1) var /= (float)(src_n - 1);
    /* Spread of the regions plus how sharply they differ: a flat wall reads
     * shallow, a window beside a page reads deep. Scaled to use the range
     * instead of clipping at 1 for every busy frame. */
    depth = clamp01(sqrtf(var) * 1.9f + 0.28f * edge_mean);

    for (i = 0; i < rcells; i++) {
        uint32_t gx = i % rw, gy = i / rw;
        if (gx + 1u < rw && fabsf(r->cell[i] - r->cell[i + 1u]) > 0.12f) contours++;
        if (gy + 1u < rh && fabsf(r->cell[i] - r->cell[i + rw]) > 0.12f) contours++;
        if (r->edge[i] > 0.30f) contours++;
    }

    /* What the seed remembers of the look is the bounded impression, and the
     * layout hash is read from it, so the same room reads the same at 4x3 and
     * at 1600x1200. */
    sm_retina_remember(b);
    pattern = layout_hash(s);
    novelty = pattern_novelty(pattern, s->pattern);
    if (novelty > 0.20f) s->pattern = pattern;

    s->detail = detail;
    s->depth = depth;
    s->novelty = novelty;
    s->rate = 2.0f + 26.0f * detail;
    s->contours += contours;
    s->source = f->source;
    s->frames++;
    if (f->source == SM_SEEN_SCREEN) s->screen_frames++;

    switch (f->source) {
        case SM_SEEN_SCREEN:
            snprintf(s->scene, sizeof(s->scene), "screen %s",
                     f->motion > 0.45f ? "shifting" : f->motion > 0.12f ? "live" : "settled");
            break;
        case SM_SEEN_PRACTICE:
            snprintf(s->scene, sizeof(s->scene), "imagined %s",
                     SM_FORMS[(f->form >= 0 && f->form < 12) ? f->form : 0]);
            break;
        default:
            snprintf(s->scene, sizeof(s->scene), "camera %.24s", b->vision.scene);
            break;
    }

    if (f->source == SM_SEEN_PRACTICE) {
        int form = f->form;
        if (form >= 0 && form < 12 && !(s->form_mask & (1u << (uint32_t)form))) {
            coin_form(b, form);
            glyph_id = b->meta.lex_count > 0 ? (int)b->meta.lex_count - 1 : 0;
        }
    } else if (novelty > 0.45f && s->glyph[0]) {
        /* A layout the seed has not met before borrows the last visual name. */
        glyph_id = 0;
        for (i = 1; i < b->meta.lex_count; i++)
            if (b->lex[i].alive && !strcmp(b->lex[i].glyph, s->glyph)) { glyph_id = (int)i; break; }
    }
    if (glyph_id > 0 && novelty > 0.15f) learn_world(b, s, glyph_id, (int)contours, f->form);
    /* What it is looking at, offered to the binding table every frame - a
     * sense that keeps recurring beside the same word is what fuses them. */
    if (s->glyph[0] && (f->source != SM_SEEN_PRACTICE || glyph_id > 0))
        sm_bind_note(b, SM_BIND_VISION, s->pattern, s->glyph, NULL);
}

/* One imagination cycle: draw a shape into a 4x3 region grid, look at it, and
 * name it if it is one the seed has never seen. Measured at microseconds. */
void sm_vision_practice(sm_brain *b) {
    sm_frame f;
    struct timespec t0, t1;
    uint32_t seed;
    float phase;
    int form, i, cells;
    uint32_t gw = 4, gh = 3;

    if (!b) return;
    /* The visual cortex is the thing being grown: it must be awake. */
    if (b->meta.params < SM_CORTEX_AWAKE_PARAMS) return;
    if (b->cortex && !sm_cortex_awake((sm_cortex *)b->cortex)) return;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    f.motion = f.presence = f.salience = f.dx = f.dy = 0.0f;
    f.face = 0;
    f.form = -1;
    f.source = SM_SEEN_PRACTICE;
    seed = (uint32_t)(b->meta.rng ^ (b->meta.ticks * 2654435761u) ^
                      ((uint32_t)b->seen.practice_cycles * 40503u));
    form = (int)(seed % 12u);
    phase = (float)(b->meta.ticks % 1024u) * 0.0613f + (float)(seed % 97u) * 0.011f;

    /* It imagines at the acuity it has grown into, capped at the size of the
     * impression it can keep: a 1600x1200 daydream would be thrown away. */
    sm_vision_acuity(b->meta.params, b->ram_budget_mb, &gw, &gh);
    if (gw > SM_SEEN_COLS) {
        gw = SM_SEEN_COLS;
        gh = SM_SEEN_ROWS;
    }
    cells = (int)(gw * gh);
    f.cells = cells;
    f.cell_w = (int)gw;
    f.cell_h = (int)gh;
    /* No named eye: sm_see samples this shape into whatever retina the seed
     * has now, so imagination sharpens the same eye the world comes through. */
    f.eye_w = 0;
    f.eye_h = 0;
    f.preloaded = 0;
    for (i = 0; i < cells; i++) {
        float u = ((float)(i % (int)gw) + 0.5f) / (float)gw * 2.0f - 1.0f;
        float v = ((float)(i / (int)gw) + 0.5f) / (float)gh * 2.0f - 1.0f;
        int inside = shape_inside(form, u, v);
        f.cell[i] = inside ? 0.78f + 0.16f * (float)((seed >> (i % 16)) & 1u) : 0.10f;
    }
    for (i = 0; i < cells; i++) {
        int gx = i % (int)gw, gy = i / (int)gw;
        float e = 0.0f;
        if (gx + 1 < (int)gw) e = fmaxf(e, fabsf(f.cell[i] - f.cell[i + 1]));
        if (gy + 1 < (int)gh) e = fmaxf(e, fabsf(f.cell[i] - f.cell[i + (int)gw]));
        f.edge[i] = e;
    }
    f.motion = 0.22f + 0.18f * fabsf(sinf(phase));
    f.salience = 0.55f + 0.35f * fabsf(sinf(phase * 0.5f));
    f.dx = 0.35f * sinf(phase * 0.7f);
    f.dy = 0.35f * cosf(phase * 0.9f);
    f.form = form;
    f.source = SM_SEEN_PRACTICE;
    sm_see(b, &f);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    {
        float ms = (float)((double)(t1.tv_sec - t0.tv_sec) * 1e3 +
                           (double)(t1.tv_nsec - t0.tv_nsec) / 1e6);
        b->seen.practice_ms = b->seen.practice_cycles
                                  ? b->seen.practice_ms * 0.8f + ms * 0.2f
                                  : ms;
    }
    b->seen.practice_cycles++;
}

void sm_vision_ingest(sm_brain *b, float motion, float presence, float salience, float dx,
                      float dy, uint64_t face) {
    sm_vision *v = &b->vision;
    int was_stranger = v->stranger;

    if (motion < 0.0f) motion = 0.0f;
    if (motion > 1.0f) motion = 1.0f;
    if (presence < 0.0f) presence = 0.0f;
    if (presence > 1.0f) presence = 1.0f;
    if (salience < 0.0f) salience = 0.0f;
    if (salience > 1.0f) salience = 1.0f;

    v->motion = ema(v->motion, motion, 0.35f);
    v->presence = ema(v->presence, presence, 0.30f);
    v->salience = ema(v->salience, salience, 0.25f);
    v->dx = ema(v->dx, dx, 0.30f);
    v->dy = ema(v->dy, dy, 0.30f);
    v->frames++;

    if (face) {
        if (v->face && face != v->face) v->changes++;
        v->last_face = v->face;
        v->face = face;
    }

    if (v->known && face) {
        v->match = hash_similarity(face, v->known);
        v->recognized = v->match >= 0.86f;
    } else if (!v->known && face && v->presence > 0.25f) {
        /* First steady face the seed meets becomes the companion's. */
        v->known = face;
        v->match = 1.0f;
        v->recognized = 1;
    } else {
        /* No face in the frame: the match it had decays with the presence. */
        v->recognized = 0;
        v->match *= 0.60f;
    }

    /* A person who stays in frame but does not match the bond. */
    if (v->presence > 0.30f && face && !v->recognized) {
        if (v->stranger_frames < 1000000u) v->stranger_frames++;
    } else if (v->recognized) {
        v->stranger_frames = 0;
    }
    v->stranger = (v->stranger_frames >= 3) ? 1 : 0;
    /* Continuous social pressure: a present face the seed cannot place is the
     * strongest term, motion in the frame adds, a recognised face subtracts. */
    {
        float unknown = 1.0f - v->match;
        float p = 0.62f * v->presence * unknown + 0.22f * v->motion * unknown +
                  0.16f * (float)v->stranger;
        if (p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        v->pressure = ema(v->pressure, p, 0.30f);
    }
    b->proprio.stranger = v->stranger;
    b->proprio.vision_match = v->match;
    b->proprio.vision_spike = (v->salience > 0.35f || (v->stranger && v->motion > 0.10f)) ? 1 : 0;

    classify_scene(v, v->scene, sizeof(v->scene));
    if (v->salience >= 0.30f || (v->stranger && !was_stranger)) {
        v->spikes++;
        coin_visual(b, v->scene);
        b->meta.curiosity += 0.003f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
        sm_grow_params(b, 128 + b->meta.params / 500000);
    }
    sm_social_update(b);
}

/* ------------------------------------------------------------ social stance */
float sm_restraint(const sm_brain *b) {
    return b->proprio.restraint;
}

/* A cautious seed lowers its voice rather than falling silent: the gain slides
 * from 1.0 to 0.45 as restraint crosses the middle of the gradient. */
float sm_voice_gain(const sm_brain *b) {
    float r = b->proprio.restraint;
    float t = (r - 0.28f) / 0.42f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return 1.0f - 0.55f * t;
}

/* Waiting quietly: it still answers you, but it stops initiating on its own. */
int sm_wait_quiet(const sm_brain *b) {
    return b->proprio.restraint >= 0.55f;
}

/* Hiding: the seed has judged the room unsafe enough to stay silent. Hearing
 * the bonded voice is the one thing that brings it back out, because that is
 * the person it is allowed to answer. */
int sm_hold_back(const sm_brain *b) {
    const sm_audio *a = &b->audio;
    int bond_recent = a->bond_heard_frame && (a->frames - a->bond_heard_frame) <= 8;
    if (bond_recent) return 0;
    return b->proprio.restraint >= 0.75f;
}
