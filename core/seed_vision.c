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

/* A grown, attentive seed samples a 4x3 region grid; a young one starts at
 * 2x2 and widens as detail rises. Never a cap, only a read-out. */
static void adapt_grid(float detail, uint32_t *w, uint32_t *h) {
    *w = 2u + (uint32_t)(detail * 2.99f);
    *h = 2u + (uint32_t)(detail * 1.99f);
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
    int cells, i, contours = 0, glyph_id = 0;

    if (!b || !f) return;
    s = &b->seen;
    detail = adapt_detail(b, f);
    adapt_grid(detail, &gw, &gh);

    cells = f->cells;
    if (cells < 0) cells = 0;
    if (cells > SM_SEEN_MAX) cells = SM_SEEN_MAX;
    if (cells > (int)(gw * gh)) cells = (int)(gw * gh);

    /* A camera or a screen also feeds the social/face organ. Imagination does
     * not: a synthesised shape must never become, or erode, the companion's
     * face anchor. */
    if (f->source != SM_SEEN_PRACTICE)
        sm_vision_ingest(b, f->motion, f->presence, f->salience, f->dx, f->dy, f->face);

    for (i = 0; i < cells; i++) {
        s->cell[i] = clamp01(f->cell[i]);
        s->edge[i] = clamp01(f->edge[i]);
        mean += s->cell[i];
        edge_mean += s->edge[i];
    }
    if (cells > 0) {
        mean /= (float)cells;
        edge_mean /= (float)cells;
    }
    for (i = 0; i < cells; i++) {
        float d = s->cell[i] - mean;
        var += d * d;
    }
    if (cells > 1) var /= (float)(cells - 1);
    /* Depth is read from how much the regions disagree, plus how much edge
     * energy the layout carries: a flat wall reads shallow, a busy desktop
     * with layered windows reads deep. */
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

    for (i = 0; i < cells && i < 16; i++)
        pattern = (pattern << 4) | (uint64_t)((int)(s->cell[i] * 15.0f) & 15);
    novelty = pattern_novelty(pattern, s->pattern);
    if (novelty > 0.20f) s->pattern = pattern;

    s->detail = detail;
    s->cells = (uint32_t)cells;
    s->grid_w = gw;
    s->grid_h = gh;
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
    int form, i, gw = 4, gh = 3, cells;

    if (!b) return;
    /* The visual cortex is the thing being grown: it must be awake. */
    if (b->meta.params < SM_CORTEX_AWAKE_PARAMS) return;
    if (b->cortex && !sm_cortex_awake((sm_cortex *)b->cortex)) return;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    memset(&f, 0, sizeof(f));
    seed = (uint32_t)(b->meta.rng ^ (b->meta.ticks * 2654435761u) ^
                      ((uint32_t)b->seen.practice_cycles * 40503u));
    form = (int)(seed % 12u);
    phase = (float)(b->meta.ticks % 1024u) * 0.0613f + (float)(seed % 97u) * 0.011f;

    cells = gw * gh;
    f.cells = cells;
    for (i = 0; i < cells; i++) {
        float u = ((float)(i % gw) + 0.5f) / (float)gw * 2.0f - 1.0f;
        float v = ((float)(i / gw) + 0.5f) / (float)gh * 2.0f - 1.0f;
        int inside = shape_inside(form, u, v);
        f.cell[i] = inside ? 0.78f + 0.16f * (float)((seed >> (i % 16)) & 1u) : 0.10f;
    }
    for (i = 0; i < cells; i++) {
        int gx = i % gw, gy = i / gw;
        float e = 0.0f;
        if (gx + 1 < gw) e = fmaxf(e, fabsf(f.cell[i] - f.cell[i + 1]));
        if (gy + 1 < gh) e = fmaxf(e, fabsf(f.cell[i] - f.cell[i + gw]));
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
