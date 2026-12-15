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
