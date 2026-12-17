/* SeedMind — the room, rasterised by the eye that looks at it.
 *
 * The server knows where the lamp is, how wet the soil is and how worn the
 * rug has become; it does not know how to draw. This module does. It fills
 * the live retina from a handful of numbers, with hard geometric edges, a
 * horizon, shadows and a light cone, so a 1600x1200 look costs a few
 * milliseconds of C instead of a Python loop per cell.
 *
 * Nothing here is a photograph and nothing here is a gradient: every shape is
 * a span fill, every outline is one cell wide, and the contour plane is read
 * back from the finished picture. What the dashboard shows is these pixels,
 * which are the same pixels the mind perceived.
 */
#include "seed_core.h"

#include <math.h>
#include <string.h>

static float clampf(float x, float lo, float hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

/* ---- primitives ---------------------------------------------------------
 * All of them write straight into the luminance plane. `put` replaces (an
 * object hides what is behind it), `add` brightens (light falls on things),
 * `dim` darkens (shadow). Coordinates are in cells, clamped to the retina. */
static void rect_put(float *c, int w, int h, int x0, int y0, int x1, int y1, float v) {
    int x, y;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w - 1) x1 = w - 1;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float *row = c + (size_t)y * w;
        for (x = x0; x <= x1; x++) row[x] = clampf(v, 0.0f, 1.0f);
    }
}

static void rect_add(float *c, int w, int h, int x0, int y0, int x1, int y1, float v) {
    int x, y;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w - 1) x1 = w - 1;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float *row = c + (size_t)y * w;
        for (x = x0; x <= x1; x++) row[x] = clampf(row[x] + v, 0.0f, 1.0f);
    }
}

static void rect_dim(float *c, int w, int h, int x0, int y0, int x1, int y1, float v) {
    int x, y;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w - 1) x1 = w - 1;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float *row = c + (size_t)y * w;
        for (x = x0; x <= x1; x++) row[x] = clampf(row[x] - v, 0.0f, 1.0f);
    }
}

/* One-pixel outline around a rectangle: the crisp edge the eye reads as a
 * boundary, and the contour plane picks it up without any extra work. */
static void rect_outline(float *c, int w, int h, int x0, int y0, int x1, int y1, float v) {
    rect_put(c, w, h, x0, y0, x1, y0, v);
    rect_put(c, w, h, x0, y1, x1, y1, v);
    rect_put(c, w, h, x0, y0, x0, y1, v);
    rect_put(c, w, h, x1, y0, x1, y1, v);
}

/* A filled ellipse, row by row: exact spans, so the silhouette is a clean
 * curve rather than a blurred blob. */
static void ell_put(float *c, int w, int h, float cx, float cy, float rx, float ry,
                    float v, float dim_edge) {
    int y, y0, y1;
    if (rx < 0.5f || ry < 0.5f) return;
    y0 = (int)(cy - ry);
    y1 = (int)(cy + ry) + 1;
    if (y0 < 0) y0 = 0;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float dy = ((float)y + 0.5f - cy) / ry;
        float k = 1.0f - dy * dy;
        float half;
        int x, xa, xb;
        if (k <= 0.0f) continue;
        half = rx * sqrtf(k);
        xa = (int)(cx - half);
        xb = (int)(cx + half);
        for (x = xa; x <= xb; x++) {
            float dx = ((float)x + 0.5f - cx) / (half > 0.5f ? half : 0.5f);
            float edge = fabsf(dx) > 0.82f || fabsf(dy) > 0.82f ? dim_edge : 0.0f;
            c[(size_t)y * w + x] = clampf(v - edge, 0.0f, 1.0f);
        }
    }
}

/* A ring inside an ellipse: the rim of a cup, the band of a rug. */
static void ell_ring(float *c, int w, int h, float cx, float cy, float rx, float ry,
                     float inner, float v) {
    int y, y0, y1;
    if (rx < 1.0f || ry < 1.0f) return;
    y0 = (int)(cy - ry);
    y1 = (int)(cy + ry) + 1;
    if (y0 < 0) y0 = 0;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float dy = ((float)y + 0.5f - cy) / ry;
        float k = 1.0f - dy * dy;
        float half, inx;
        int x, xa, xb;
        if (k <= 0.0f) continue;
        half = rx * sqrtf(k);
        inx = rx * inner * sqrtf(k);
        xa = (int)(cx - half);
        xb = (int)(cx + half);
        for (x = xa; x <= xb; x++) {
            float dx = (float)x + 0.5f - cx;
            if (fabsf(dx) >= inx) c[(size_t)y * w + x] = clampf(v, 0.0f, 1.0f);
        }
    }
}

/* The contact shadow under a thing: a flat, hard-edged ellipse. It is what
 * makes an object sit on the floor instead of float in front of it. */
static void contact_shadow(float *c, int w, int h, float cx, float cy, float rx) {
    int y, y0, y1;
    y0 = (int)(cy - rx * 0.28f);
    y1 = (int)(cy + rx * 0.28f) + 1;
    if (y0 < 0) y0 = 0;
    if (y1 > h - 1) y1 = h - 1;
    for (y = y0; y <= y1; y++) {
        float dy = ((float)y + 0.5f - cy) / (rx * 0.28f + 0.5f);
        float k = 1.0f - dy * dy;
        int xa, xb, x;
        if (k <= 0.0f) continue;
        xa = (int)(cx - rx * sqrtf(k));
        xb = (int)(cx + rx * sqrtf(k));
        if (xa < 0) xa = 0;
        if (xb > w - 1) xb = w - 1;
        for (x = xa; x <= xb; x++)
            c[(size_t)y * w + x] = clampf(c[(size_t)y * w + x] - 0.10f, 0.0f, 1.0f);
    }
}

/* ---- the room ----------------------------------------------------------- */
static void draw_background(float *c, int w, int h, const sm_scene *sc) {
    int horizon = (int)(h * 0.44f);
    int x, y, step;
    float wall = 0.10f + 0.30f * sc->light + 0.12f * sc->sky;
    float floor_v = 0.05f + 0.20f * sc->light;
    for (y = 0; y < h; y++) {
        float v = y < horizon ? wall : floor_v;
        float *row = c + (size_t)y * w;
        for (x = 0; x < w; x++) row[x] = clampf(v, 0.0f, 1.0f);
    }
    /* The skirting board: two crisp rows where wall meets floor. */
    rect_put(c, w, h, 0, horizon - 1, w - 1, horizon, wall * 0.55f);
    /* Floorboards run away from the eye: horizontal lines that get further
     * apart toward the bottom of the frame, which reads as depth. */
    step = h / 14;
    if (step < 2) step = 2;
    for (y = horizon + step; y < h; y += step)
        rect_dim(c, w, h, 0, y, w - 1, y, 0.035f);
    /* Wall seams, vertical and evenly spaced. */
    step = w / 8;
    if (step < 4) step = 4;
    for (x = step; x < w; x += step)
        rect_dim(c, w, h, x, 0, x, horizon - 2, 0.03f);
    /* A window when there is sky to see: a bright rectangle with a frame and
     * one cross bar, the strongest depth cue in the room. */
    if (sc->sky > 0.35f) {
        int x0 = (int)(w * 0.60f), x1 = (int)(w * 0.90f);
        int y0 = (int)(h * 0.10f), y1 = (int)(h * 0.32f);
        float sky = 0.24f + 0.55f * sc->sky;
        rect_put(c, w, h, x0, y0, x1, y1, sky);
        rect_outline(c, w, h, x0, y0, x1, y1, 0.10f);
        rect_put(c, w, h, (x0 + x1) / 2, y0, (x0 + x1) / 2, y1, 0.10f);
        rect_put(c, w, h, x0, (y0 + y1) / 2, x1, (y0 + y1) / 2, 0.10f);
    }
}

/* ---- things -------------------------------------------------------------
 * Each kind has its own silhouette and its own material habits. The state of
 * the thing changes the picture: wet things carry specular dashes, worn ones
 * scuff marks, a half-built one is only drawn as far as it has been made. */
static void draw_thing(float *c, int w, int h, const sm_scene_thing *t) {
    float cx = t->x * (float)(w - 1);
    float cy = t->y * (float)(h - 1);
    float scale = (float)w / 256.0f;
    float unit = (0.20f + 0.55f * t->size) * (float)w * 0.5f;
    float lum = clampf(t->lum, 0.02f, 1.0f);
    int i, x0, x1, y0, y1;

    if (t->kind != SM_SCENE_LAMP) contact_shadow(c, w, h, cx, cy + unit * 0.55f, unit * 0.95f);

    switch (t->kind) {
        case SM_SCENE_LAMP: {
            /* A standing lamp: a thin pole, a shade, and a cone of light laid
             * on the floor in three hard bands. */
            int pole = (int)(2.0f * scale) + 1;
            int shade_h = (int)(unit * 0.34f) + 2;
            rect_put(c, w, h, (int)cx - pole, (int)cy, (int)cx + pole, (int)(cy + unit * 1.5f),
                     0.16f);
            for (i = 0; i < shade_h; i++) {
                int half = (int)(unit * (0.20f + 0.30f * (float)i / (float)shade_h));
                rect_put(c, w, h, (int)cx - half, (int)cy - shade_h + i, (int)cx + half,
                         (int)cy - shade_h + i, lum);
            }
            rect_outline(c, w, h, (int)cx - (int)(unit * 0.5f), (int)cy - shade_h,
                         (int)cx + (int)(unit * 0.5f), (int)cy, 0.10f);
            for (i = 1; i <= 3; i++) {
                int half = (int)(unit * (0.35f + 0.55f * (float)i / 3.0f));
                int yb = (int)(cy + unit * (0.9f + 0.25f * (float)i));
                rect_add(c, w, h, (int)cx - half, yb, (int)cx + half, yb + 1,
                         0.10f * lum * (1.0f - 0.22f * (float)i));
            }
            break;
        }
        case SM_SCENE_RUG: {
            /* A flat woven thing: three concentric bands and a border, all
             * hard-edged, lying on the floor. */
            ell_put(c, w, h, cx, cy, unit * 1.35f, unit * 0.62f, lum * 0.62f, 0.06f);
            ell_ring(c, w, h, cx, cy, unit * 1.35f, unit * 0.62f, 0.82f, lum * 0.48f);
            ell_ring(c, w, h, cx, cy, unit * 1.35f, unit * 0.62f, 0.52f, lum * 0.72f);
            break;
        }
        case SM_SCENE_TABLE: {
            int top_h = (int)(unit * 0.16f) + 2;
            int leg = (int)(unit * 0.07f) + 1;
            x0 = (int)(cx - unit * 1.15f);
            x1 = (int)(cx + unit * 1.15f);
            rect_put(c, w, h, x0, (int)cy - top_h, x1, (int)cy, lum);
            rect_outline(c, w, h, x0, (int)cy - top_h, x1, (int)cy, 0.10f);
            rect_put(c, w, h, x0 + (int)(unit * 0.10f), (int)cy, x0 + (int)(unit * 0.10f) + leg,
                     (int)(cy + unit * 0.85f), lum * 0.55f);
            rect_put(c, w, h, x1 - (int)(unit * 0.10f) - leg, (int)cy,
                     x1 - (int)(unit * 0.10f), (int)(cy + unit * 0.85f), lum * 0.55f);
            break;
        }
        case SM_SCENE_CUP: {
            int rim = (int)(cy - unit * 0.55f);
            ell_put(c, w, h, cx, cy, unit * 0.34f, unit * 0.42f, lum, 0.08f);
            ell_ring(c, w, h, cx, cy, unit * 0.34f, unit * 0.42f, 0.72f, lum * 1.10f);
            rect_put(c, w, h, (int)cx - (int)(unit * 0.34f), rim,
                     (int)cx + (int)(unit * 0.34f), rim + 1, lum * 0.55f);
            /* The handle: three short spans out to the right. */
            rect_put(c, w, h, (int)(cx + unit * 0.34f), (int)(cy - unit * 0.22f),
                     (int)(cx + unit * 0.52f), (int)(cy - unit * 0.18f), lum * 0.85f);
            rect_put(c, w, h, (int)(cx + unit * 0.48f), (int)(cy - unit * 0.22f),
                     (int)(cx + unit * 0.52f), (int)(cy + unit * 0.18f), lum * 0.85f);
            rect_put(c, w, h, (int)(cx + unit * 0.34f), (int)(cy + unit * 0.16f),
                     (int)(cx + unit * 0.52f), (int)(cy + unit * 0.20f), lum * 0.85f);
            break;
        }
        case SM_SCENE_SOIL: {
            ell_put(c, w, h, cx, cy, unit * 1.20f, unit * 0.34f, lum * 0.55f, 0.05f);
            for (i = 0; i < 5; i++) {
                float fx = cx + unit * (0.20f * (float)(i - 2));
                ell_put(c, w, h, fx, cy + unit * 0.05f * (float)((i * 7) % 3), 1.5f * scale,
                        1.0f * scale, lum * 0.85f, 0.0f);
            }
            break;
        }
        case SM_SCENE_CAN: {
            x0 = (int)(cx - unit * 0.40f);
            x1 = (int)(cx + unit * 0.40f);
            y0 = (int)(cy - unit * 0.50f);
            y1 = (int)(cy + unit * 0.30f);
            rect_put(c, w, h, x0, y0, x1, y1, lum * 0.70f);
            rect_outline(c, w, h, x0, y0, x1, y1, 0.10f);
            rect_put(c, w, h, x1, y0 + (int)(unit * 0.10f), x1 + (int)(unit * 0.40f),
                     y0 + (int)(unit * 0.18f), lum * 0.70f);
            rect_put(c, w, h, x0, y0 - (int)(unit * 0.12f), x1, y0 - 1, lum * 0.55f);
            break;
        }
        case SM_SCENE_TREE: {
            float grow = clampf(t->grow, 0.0f, 1.0f);
            float cr = unit * (0.55f + 0.55f * grow);
            int trunk = (int)(unit * 0.10f) + 1;
            rect_put(c, w, h, (int)cx - trunk, (int)cy, (int)cx + trunk,
                     (int)(cy + unit * 1.10f), lum * 0.45f);
            ell_put(c, w, h, cx, cy - cr * 0.85f, cr, cr * 0.92f, lum, 0.10f);
            ell_put(c, w, h, cx - cr * 0.55f, cy - cr * 0.35f, cr * 0.62f, cr * 0.60f, lum * 0.92f,
                    0.08f);
            ell_put(c, w, h, cx + cr * 0.58f, cy - cr * 0.42f, cr * 0.66f, cr * 0.62f, lum * 0.88f,
                    0.08f);
            break;
        }
        case SM_SCENE_BENCH: {
            x0 = (int)(cx - unit * 1.45f);
            x1 = (int)(cx + unit * 1.45f);
            rect_put(c, w, h, x0, (int)cy, x1, (int)(cy + unit * 0.20f), lum);
            rect_outline(c, w, h, x0, (int)cy, x1, (int)(cy + unit * 0.20f), 0.10f);
            rect_put(c, w, h, x0 + (int)(unit * 0.10f), (int)(cy + unit * 0.20f),
                     x0 + (int)(unit * 0.24f), (int)(cy + unit * 1.05f), lum * 0.50f);
            rect_put(c, w, h, x1 - (int)(unit * 0.24f), (int)(cy + unit * 0.20f),
                     x1 - (int)(unit * 0.10f), (int)(cy + unit * 1.05f), lum * 0.50f);
            break;
        }
        case SM_SCENE_VICE: {
            x0 = (int)(cx - unit * 0.60f);
            x1 = (int)(cx + unit * 0.60f);
            rect_put(c, w, h, x0, (int)(cy - unit * 0.30f), x1, (int)(cy + unit * 0.30f), lum * 0.60f);
            rect_outline(c, w, h, x0, (int)(cy - unit * 0.30f), x1, (int)(cy + unit * 0.30f), 0.10f);
            rect_put(c, w, h, x0, (int)cy, x1, (int)cy + 1, 0.12f);
            rect_put(c, w, h, x0 - (int)(unit * 0.30f), (int)(cy + unit * 0.42f),
                     x1 + (int)(unit * 0.30f), (int)(cy + unit * 0.50f), lum * 0.80f);
            break;
        }
        case SM_SCENE_TIMBER: {
            int row;
            int len = (int)(unit * 1.40f);
            for (row = -(int)(unit * 0.18f); row <= (int)(unit * 0.18f); row++) {
                int shift = (int)((float)row * 0.55f);
                rect_put(c, w, h, (int)cx - len + shift, (int)cy + row,
                         (int)cx + len + shift, (int)cy + row, lum * 0.85f);
            }
            rect_put(c, w, h, (int)cx - len, (int)(cy - unit * 0.18f),
                     (int)cx + len, (int)(cy - unit * 0.18f), 0.10f);
            break;
        }
        case SM_SCENE_BOOK: {
            x0 = (int)(cx - unit * 0.62f);
            x1 = (int)(cx + unit * 0.62f);
            y0 = (int)(cy - unit * 0.30f);
            y1 = (int)(cy + unit * 0.30f);
            rect_put(c, w, h, x0, y0, x1, y1, lum * 0.75f);
            rect_outline(c, w, h, x0, y0, x1, y1, 0.10f);
            rect_put(c, w, h, (int)cx, y0, (int)cx, y1, 0.12f);
            for (i = 1; i <= 3; i++)
                rect_put(c, w, h, x0 + 2, y0 + i * (y1 - y0) / 4, x1 - 2,
                         y0 + i * (y1 - y0) / 4, lum * 0.55f);
            break;
        }
        case SM_SCENE_LENS: {
            ell_put(c, w, h, cx, cy, unit * 0.55f, unit * 0.55f, lum * 0.55f, 0.0f);
            ell_ring(c, w, h, cx, cy, unit * 0.55f, unit * 0.55f, 0.78f, lum);
            ell_put(c, w, h, cx - unit * 0.16f, cy - unit * 0.16f, unit * 0.12f, unit * 0.12f,
                    clampf(lum + 0.45f, 0.0f, 1.0f), 0.0f);
            break;
        }
        case SM_SCENE_STONE: {
            /* A faceted octagon: a silhouette and one lit face. */
            ell_put(c, w, h, cx, cy, unit * 0.72f, unit * 0.46f, lum * 0.62f, 0.12f);
            rect_put(c, w, h, (int)(cx - unit * 0.62f), (int)cy, (int)(cx - unit * 0.10f),
                     (int)(cy + unit * 0.06f), lum * 0.85f);
            rect_put(c, w, h, (int)(cx - unit * 0.62f), (int)(cy - unit * 0.30f),
                     (int)(cx + unit * 0.10f), (int)(cy - unit * 0.26f), lum * 0.95f);
            break;
        }
        default: {
            x0 = (int)(cx - unit * 0.70f);
            x1 = (int)(cx + unit * 0.70f);
            y0 = (int)(cy - unit * 0.40f);
            y1 = (int)(cy + unit * 0.40f);
            rect_put(c, w, h, x0, y0, x1, y1, lum * 0.70f);
            rect_outline(c, w, h, x0, y0, x1, y1, 0.10f);
            break;
        }
    }

    /* Wet: the surface catches the light in a few hard specular dashes, and
     * the body reads darker where the water lies. */
    if (t->wet > 0.25f) {
        int n = 1 + (int)(t->wet * 4.0f);
        rect_dim(c, w, h, (int)(cx - unit * 0.9f), (int)(cy - unit * 0.5f),
                 (int)(cx + unit * 0.9f), (int)(cy + unit * 0.6f), 0.05f * t->wet);
        for (i = 0; i < n; i++) {
            float fx = cx - unit * 0.6f + unit * 0.42f * (float)i;
            rect_add(c, w, h, (int)fx, (int)(cy - unit * (0.34f - 0.06f * (float)i)),
                     (int)fx + (int)(unit * 0.22f), (int)(cy - unit * (0.30f - 0.06f * (float)i)),
                     0.18f);
        }
    }
    /* Worn: scuffs where it is used, lighter than the body and hard-edged. */
    if (t->wear > 0.05f) {
        int n = 1 + (int)(t->wear * 3.0f);
        for (i = 0; i < n; i++) {
            float fx = cx + unit * (0.30f * (float)((i % 3) - 1));
            float fy = cy + unit * (0.18f * (float)(i % 2));
            rect_add(c, w, h, (int)fx, (int)fy, (int)fx + (int)(unit * 0.18f),
                     (int)fy + (int)(unit * 0.06f), 0.07f);
        }
    }
    /* Made: a thing that is only part built is only part drawn. */
    if (t->built > 0.02f && t->built < 0.995f) {
        int cut = (int)(cx - unit * 1.5f + unit * 3.0f * t->built);
        rect_dim(c, w, h, cut, (int)(cy - unit * 1.6f), (int)(cx + unit * 1.6f),
                 (int)(cy + unit * 1.6f), 0.42f);
    }
}

static void draw_person(float *c, int w, int h, float x, float y, float tall) {
    float cx = x * (float)(w - 1);
    float cy = y * (float)(h - 1);
    float body = tall * (float)h * 0.22f;
    float half = body * 0.30f;
    float head = body * 0.24f;
    contact_shadow(c, w, h, cx, cy + body * 0.55f, half * 1.4f);
    rect_put(c, w, h, (int)(cx - half), (int)(cy - body * 0.15f), (int)(cx + half),
             (int)(cy + body * 0.55f), 0.14f);
    rect_outline(c, w, h, (int)(cx - half), (int)(cy - body * 0.15f), (int)(cx + half),
                 (int)(cy + body * 0.55f), 0.08f);
    ell_put(c, w, h, cx, cy - body * 0.15f - head, head, head, 0.20f, 0.06f);
}

/* The contour plane, read back from the finished picture: the difference to
 * the next cell right and down. One pass, no second rasteriser. */
static void read_contours(sm_retina *r) {
    uint32_t x, y;
    for (y = 0; y < r->h; y++) {
        for (x = 0; x < r->w; x++) {
            uint32_t i = y * r->w + x;
            float v = r->cell[i];
            float rt = x + 1u < r->w ? r->cell[i + 1u] : v;
            float dn = y + 1u < r->h ? r->cell[i + r->w] : v;
            float e = fabsf(v - rt) + fabsf(v - dn);
            r->edge[i] = clampf(e, 0.0f, 1.0f);
        }
    }
}

int sm_scene_draw(sm_brain *b, const sm_scene *sc) {
    uint32_t rw, rh;
    int i;
    if (!b || !sc) return -1;
    sm_vision_acuity(b->meta.params, b->ram_budget_mb, &rw, &rh);
    if (sm_retina_ensure(b, rw, rh) != 0) return -1;
    rw = b->retina.w;
    rh = b->retina.h;
    draw_background(b->retina.cell, (int)rw, (int)rh, sc);
    for (i = 0; i < sc->n_things && i < SM_SCENE_MAX; i++)
        draw_thing(b->retina.cell, (int)rw, (int)rh, &sc->things[i]);
    for (i = 0; i < sc->n_people && i < 4; i++)
        draw_person(b->retina.cell, (int)rw, (int)rh, sc->people_x[i], sc->people_y[i],
                    sc->people_h[i] > 0.0f ? sc->people_h[i] : 0.8f);
    read_contours(&b->retina);
    return 0;
}
