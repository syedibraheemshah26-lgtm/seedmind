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

/* Visual acuity is a read-out of mass, not a permission: the region grid the
 * eye samples widens as the seed grows, and nothing has to be unlocked.
 *
 *   4x3   (12 cells)  womb, before the cortex wakes
 *   8x6   (48 cells)  childhood, silhouettes and movement
 *   16x12 (192 cells) academy and after, edges and contour detail
 */
/* Acuity is a read-out of mass and nothing else: not of the graduation
 * slider, not of a stage flag. The grid doubles 4 -> 8 -> 16 across the womb,
 * 16 -> 32 -> 64 across childhood, and settles at 128 (eco) or 256 (wide)
 * from the academy on. A 15T seed therefore sees 128x96 even if its owner
 * stretched graduation to 100T. */
void sm_vision_acuity(uint64_t params, uint32_t *w, uint32_t *h) {
    const uint64_t womb = 50000000000ull;      /* 50B */
    const uint64_t child = 2000000000000ull;   /* 2T */
    int step;
    if (params < womb) {
        step = (int)((params * 2ull) / womb);            /* 0..1 */
        if (step > 1) step = 1;
    } else if (params < child) {
        step = 2 + (int)(((params - womb) * 2ull) / (child - womb));   /* 2..3 */
        if (step > 3) step = 3;
    } else {
        step = 5;                                        /* 128x96, eco */
    }
    *w = 4u << step;
    *h = 3u << step;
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
    float detail, mean = 0.0f, var = 0.0f, depth, novelty, edge_mean = 0.0f;
    uint64_t pattern = 0;
    uint32_t gw, gh;
    int sw = 0, sh = 0, cells, src_n, i, contours = 0, glyph_id = 0;

    if (!b || !f) return;
    s = &b->seen;
    detail = adapt_detail(b, f);
    /* The eye is the one the seed has grown into. A client may name it (the
     * server knows whether this machine runs the wide eye); without that it
     * is a read-out of mass. Never a slider, never a stage flag. */
    gw = f->eye_w > 0 ? (uint32_t)f->eye_w : 0u;
    gh = f->eye_h > 0 ? (uint32_t)f->eye_h : 0u;
    if (!gw || !gh || (uint64_t)gw * (uint64_t)gh > (uint64_t)SM_SEEN_MAX)
        sm_vision_acuity(b->meta.params, &gw, &gh);
    source_dims(f, &sw, &sh);

    cells = (int)(gw * gh);

    /* A camera or a screen also feeds the social/face organ. Imagination does
     * not: a synthesised shape must never become, or erode, the companion's
     * face anchor. */
    if (f->source != SM_SEEN_PRACTICE)
        sm_vision_ingest(b, f->motion, f->presence, f->salience, f->dx, f->dy, f->face);

    /* Every frame is read at the eye's own acuity. A smaller grid is
     * upsampled into it, a larger one is sampled down, so the client never
     * has to know what the seed has grown into. */
    for (i = 0; i < cells; i++) {
        if (sw <= 0 || sh <= 0) {
            s->cell[i] = 0.0f;
            s->edge[i] = 0.0f;
        } else {
            float fx = ((float)(i % (int)gw) + 0.5f) * (float)sw / (float)gw - 0.5f;
            float fy = ((float)(i / (int)gw) + 0.5f) * (float)sh / (float)gh - 0.5f;
            s->cell[i] = clamp01(sample_grid(f->cell, sw, sh, fx, fy));
            s->edge[i] = clamp01(sample_grid(f->edge, sw, sh, fx, fy));
        }
    }
    /* Depth reads the scene's own spread, at whatever resolution it was drawn
     * at: a room is equally deep whether the eye samples it twelve times or
     * a hundred and ninety-two. Contours below are read at the eye's own
     * acuity instead, so a grown seed genuinely finds more of them. */
    src_n = sw > 0 && sh > 0 ? sw * sh : 0;
    if (src_n > f->cells) src_n = f->cells;
    for (i = 0; i < src_n; i++) {
        mean += clamp01(f->cell[i]);
        edge_mean += clamp01(f->edge[i]);
    }
    if (src_n > 0) {
        mean /= (float)src_n;
        edge_mean /= (float)src_n;
    }
    for (i = 0; i < src_n; i++) {
        float d = clamp01(f->cell[i]) - mean;
        var += d * d;
    }
    if (src_n > 1) var /= (float)(src_n - 1);
    /* Spread of the regions plus how sharply they differ: a flat wall reads
     * shallow, a window beside a page reads deep. Scaled to use the range
     * instead of clipping at 1 for every busy frame. */
    depth = clamp01(sqrtf(var) * 1.9f + 0.28f * edge_mean);

    for (i = 0; i < cells; i++) {
        int gx = i % (int)gw, gy = i / (int)gw;
        if (gx + 1 < (int)gw && i + 1 < cells &&
            fabsf(s->cell[i] - s->cell[i + 1]) > 0.12f)
            contours++;
        if (gy + 1 < (int)gh && i + (int)gw < cells &&
            fabsf(s->cell[i] - s->cell[i + (int)gw]) > 0.12f)
            contours++;
        if (s->edge[i] > 0.30f) contours++;
    }

    s->grid_w = gw;
    s->grid_h = gh;
    pattern = layout_hash(s);
    novelty = pattern_novelty(pattern, s->pattern);
    if (novelty > 0.20f) s->pattern = pattern;

    s->detail = detail;
    s->cells = (uint32_t)cells;
    s->depth = depth;
    s->novelty = novelty;
    s->rate = 2.0f + 26.0f * detail;
    s->contours += (uint32_t)contours;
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
        for (i = 1; i < (int)b->meta.lex_count; i++)
            if (b->lex[i].alive && !strcmp(b->lex[i].glyph, s->glyph)) { glyph_id = i; break; }
    }
    if (glyph_id > 0 && novelty > 0.15f) learn_world(b, s, glyph_id, contours, f->form);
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

    /* It imagines at the acuity it has grown into, so practice sharpens the
     * same eye the world comes through. */
    sm_vision_acuity(b->meta.params, &gw, &gh);
    cells = (int)(gw * gh);
    f.cells = cells;
    f.cell_w = (int)gw;
    f.cell_h = (int)gh;
    f.eye_w = (int)gw;
    f.eye_h = (int)gh;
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
