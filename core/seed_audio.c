/* SeedMind — direct hearing and a self-synthesised voice.
 *
 * Raw PCM is never transcribed. A frame is decomposed into harmonic bands, a
 * pitch contour, emphasis and cadence, and those features are compiled
 * straight into Mentalese glyphs plus an emotional phase. The same glyphs
 * drive a small formant synthesiser so the seed's voice carries its own mood,
 * age and warmth instead of a flat TTS stream.
 */
#include "seed_core.h"

#include <math.h>
#include <stdlib.h>

#define SM_VOICE_RATE 16000
#define SM_ANALYZE_WIN 1024
#define SM_PITCH_WIN 512
#define SM_MIN_HZ 70.0f
#define SM_MAX_HZ 6000.0f

/* --------------------------------------------------------------- base64 */
static int b64_val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

int sm_b64_decode(const char *in, size_t n, unsigned char *out, size_t cap) {
    size_t i, o = 0;
    int quad[4], qn = 0;
    for (i = 0; i < n; i++) {
        int c = (unsigned char)in[i];
        int v;
        if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        v = b64_val(c);
        if (v < 0) continue;
        quad[qn++] = v;
        if (qn == 4) {
            unsigned long triple = ((unsigned long)quad[0] << 18) | ((unsigned long)quad[1] << 12) |
                                   ((unsigned long)quad[2] << 6) | (unsigned long)quad[3];
            if (o < cap) out[o++] = (unsigned char)((triple >> 16) & 0xFF);
            if (o < cap) out[o++] = (unsigned char)((triple >> 8) & 0xFF);
            if (o < cap) out[o++] = (unsigned char)(triple & 0xFF);
            qn = 0;
        }
    }
    if (qn == 2) {
        unsigned long pair = ((unsigned long)quad[0] << 6) | (unsigned long)quad[1];
        if (o < cap) out[o++] = (unsigned char)((pair >> 4) & 0xFF);
    } else if (qn == 3) {
        unsigned long tri = ((unsigned long)quad[0] << 12) | ((unsigned long)quad[1] << 6) |
                            (unsigned long)quad[2];
        if (o < cap) out[o++] = (unsigned char)((tri >> 10) & 0xFF);
        if (o < cap) out[o++] = (unsigned char)((tri >> 2) & 0xFF);
    }
    return (int)o;
}

int sm_b64_encode(const unsigned char *in, size_t n, char *out, size_t cap) {
    static const char *tab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i, o = 0;
    for (i = 0; i + 2 < n; i += 3) {
        unsigned long t = ((unsigned long)in[i] << 16) | ((unsigned long)in[i + 1] << 8) | in[i + 2];
        if (o + 5 > cap) break;
        out[o++] = tab[(t >> 18) & 63];
        out[o++] = tab[(t >> 12) & 63];
        out[o++] = tab[(t >> 6) & 63];
        out[o++] = tab[t & 63];
    }
    if (i < n) {
        unsigned long t = (unsigned long)in[i] << 16;
        int rem = (int)(n - i);
        if (rem == 2) t |= (unsigned long)in[i + 1] << 8;
        if (o + 4 > cap) return (int)o;
        out[o++] = tab[(t >> 18) & 63];
        out[o++] = tab[(t >> 12) & 63];
        out[o++] = rem == 2 ? tab[(t >> 6) & 63] : '=';
        out[o++] = '=';
    }
    if (o < cap) out[o] = '\0';
    return (int)o;
}

/* -------------------------------------------------------------- features */
static float cos_sim(const float *a, const float *b, int n) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na < 1e-9f || nb < 1e-9f) return 0.0f;
    return dot / sqrtf(na * nb);
}

/* Goertzel power at one frequency: cheap enough for 16 bands on a laptop. */
static float goertzel(const float *x, int n, float hz, int rate) {
    float w = 6.2831853f * hz / (float)rate;
    float coeff = 2.0f * cosf(w);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        s0 = x[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    return s1 * s1 + s2 * s2 - coeff * s1 * s2;
}

/* Normalised autocorrelation pitch over 60..640 Hz. The top of the range is
 * above adult speech on purpose: a coo or a babble sits at 420-560 Hz, and a
 * range that stopped at 500 could not tell one from a shrill adult. */
static float pitch_of(const float *x, int n, int rate) {
    int lo = (int)((float)rate / 640.0f);
    int hi = (int)((float)rate / 60.0f);
    float best = 0.0f;
    int best_lag = 0, lag, i;
    if (hi >= n) hi = n - 1;
    if (lo < 2) lo = 2;
    for (lag = lo; lag <= hi; lag++) {
        float s = 0.0f, e1 = 0.0f, e2 = 0.0f;
        for (i = 0; i + lag < n; i++) {
            s += x[i] * x[i + lag];
            e1 += x[i] * x[i];
            e2 += x[i + lag] * x[i + lag];
        }
        if (e1 < 1e-9f || e2 < 1e-9f) continue;
        /* A lag longer than half the window compares a few samples against
         * the rest, and its normalised score is noise. Skipping those keeps
         * the detector honest at both ends of its range. */
        if (lag * 2 > n) break;
        s = s / sqrtf(e1 * e2);
        if (s > best) {
            best = s;
            best_lag = lag;
        }
    }
    if (best < 0.28f || best_lag <= 0) return 0.0f;
    /* A periodic signal correlates just as well at every multiple of its
     * period, so the global maximum is as likely to land on 2x or 3x the
     * period as on the period itself - which is how a 500 Hz coo used to be
     * read as 70 Hz. The first lag that is nearly as good as the best is the
     * true period. */
    for (lag = lo; lag <= hi; lag++) {
        float s = 0.0f, e1 = 0.0f, e2 = 0.0f;
        for (i = 0; i + lag < n; i++) {
            s += x[i] * x[i + lag];
            e1 += x[i] * x[i];
            e2 += x[i + lag] * x[i + lag];
        }
        if (e1 < 1e-9f || e2 < 1e-9f) continue;
        if (lag * 2 > n) break;
        s = s / sqrtf(e1 * e2);
        if (s >= 0.92f * best) return (float)rate / (float)lag;
    }
    return (float)rate / (float)best_lag;
}

static uint64_t timbre_hash(const float *band) {
    uint64_t h = 0;
    int i;
    for (i = 0; i < SM_AUDIO_BANDS; i++) {
        int q = (int)(sqrtf(band[i]) * 15.0f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        h = (h << 4) | (uint64_t)(q & 15);
    }
    return h;
}

/* Coos and caahs. An infant or a peer answers in a high register (420-560
 * Hz) with a wide glide and a quick, even rhythm - a shape adult speech does
 * not take. Recognising it is a fact about the acoustics, so the general
 * stream learns it like any other contour; the bond voiceprint is untouched. */
#define SM_INFANT_LO 420.0f
#define SM_INFANT_HI 560.0f

static void classify_contour(sm_audio *a) {
    int coo = 0;
    if (a->pitch >= SM_INFANT_LO && a->pitch <= SM_INFANT_HI) {
        if (a->excitement > 0.16f || a->cadence > 1.4f) coo = 1;
    }
    a->infant = 0.80f * a->infant + 0.20f * (coo ? 1.0f : 0.0f);
    if (coo) {
        a->infant_frames++;
        /* A wide glide with a fast rhythm is babble; a single held contour
         * is a coo. */
        a->contour = (a->excitement > 0.45f && a->cadence > 1.8f) ? SM_CONTOUR_BABBLE
                                                                  : SM_CONTOUR_COO;
    } else if (a->pitch > 0.0f) {
        a->contour = SM_CONTOUR_SPEECH;
    }
}

static void classify_prosody(sm_audio *a) {
    const char *warm = a->warmth > 0.55f ? "warm" : "cool";
    const char *force = a->stress > 1.25f ? "emphatic" : "soft";
    const char *pace = a->cadence > 2.4f ? "quick" : a->cadence < 1.0f ? "slow" : "steady";
    const char *tone = a->fatigue > 0.35f ? "tired" : a->excitement > 0.35f ? "bright" : "calm";
    const char *voice;
    classify_contour(a);
    voice = a->contour == SM_CONTOUR_COO ? "coo"
          : a->contour == SM_CONTOUR_BABBLE ? "babble" : NULL;
    if (voice)
        snprintf(a->prosody, sizeof(a->prosody), "infant %s %s %s %s", voice, warm, force, pace);
    else
        snprintf(a->prosody, sizeof(a->prosody), "%s %s %s %s", warm, force, pace, tone);
}

/* A heard utterance becomes a symbol. One coin per prosody class, so the
 * lexicon grows with genuine acoustic discoveries rather than noise. */
static uint32_t coin_acoustic(sm_brain *b, const char *prosody) {
    char gloss[SM_GLOSS_CAP];
    int i;
    snprintf(gloss, sizeof(gloss), "sound %s voice", prosody);
    for (i = 1; i < (int)b->meta.lex_count; i++) {
        if (b->lex[i].alive && !strcmp(b->lex[i].gloss, gloss)) {
            snprintf(b->audio.glyph, sizeof(b->audio.glyph), "%s", b->lex[i].glyph);
            return (uint32_t)i;
        }
    }
    if (b->audio.coins >= 64) return 0;
    if (sm_lex_coin(b, gloss, 0, NULL, 0) > 0) {
        b->audio.coins++;
        snprintf(b->audio.glyph, sizeof(b->audio.glyph), "%s",
                 b->lex[b->meta.lex_count - 1].glyph);
        return b->meta.lex_count - 1;
    }
    return 0;
}

static void band_normalise(float *band) {
    float total = 0.0f;
    int i;
    for (i = 0; i < SM_AUDIO_BANDS; i++) total += band[i];
    if (total < 1e-6f) total = 1e-6f;
    for (i = 0; i < SM_AUDIO_BANDS; i++) band[i] /= total;
}

void sm_audio_set_voiceprint(sm_brain *b, uint64_t fp) {
    b->audio.voiceprint = fp;
}

uint64_t sm_audio_timbre(const sm_brain *b) {
    return b->audio.timbre;
}

/* The personal voiceprint is installed from bond_state.json, so a restart or a
 * second device never has to re-learn the companion's voice. */
void sm_audio_bond_enroll(sm_brain *b, const float *band, int n, uint64_t print) {
    sm_audio *a = &b->audio;
    float total = 0.0f;
    int i, k = n < SM_AUDIO_BANDS ? n : SM_AUDIO_BANDS;
    if (!band || k <= 0) return;
    for (i = 0; i < k; i++) {
        a->bond_band[i] = band[i] > 0.0f ? band[i] : 0.0f;
        total += a->bond_band[i];
    }
    if (total < 1e-6f) return;
    for (i = 0; i < k; i++) a->bond_band[i] /= total;
    a->bond_norm = 1.0f;
    a->bond_print = print ? print : timbre_hash(a->bond_band);
    a->bond_locked = 1;
    a->bond_frames = 0;
    a->bond_heard_frame = 0;
    memcpy(a->profile, a->bond_band, sizeof(a->profile));
    a->profile_norm = 1.0f;
    a->learned = 1;
    a->voiceprint = a->bond_print;
}

void sm_audio_bond_clear(sm_brain *b) {
    sm_audio *a = &b->audio;
    memset(a->bond_band, 0, sizeof(a->bond_band));
    a->bond_norm = 0.0f;
    a->bond_print = 0;
    a->bond_locked = 0;
    a->bond_frames = 0;
    a->bond_heard_frame = 0;
    memset(a->profile, 0, sizeof(a->profile));
    a->profile_norm = 0.0f;
    a->learned = 0;
    a->voiceprint = 0;
}

void sm_audio_ingest(sm_brain *b, const int16_t *pcm, int n, int rate) {
    sm_audio_ingest_src(b, pcm, n, rate, SM_SRC_MIC);
}

static void audio_analyse(sm_brain *b, const int16_t *pcm, int n, int rate, int source);

/* Every live frame re-runs the social judgement; training audio does not,
 * because the seed must not become wary of its own babble. */
/* Full duplex: mid-utterance, a voice it attends to makes the tract yield,
 * absorb that sound's glyph and weave it into what is left to say. Its own
 * babble (general) can never interrupt it. */
static void maybe_interject(sm_brain *b, sm_audio *a, uint32_t id) {
    float urge;
    if (!b->tract.active || id == 0) return;
    if (b->tract.clock - b->tract.last_yield_at < 0.60f) return;
    /* Whether to join a conversation is an urge, not a gate: attention to the
     * speaker, its own curiosity and how unguarded it feels all push the same
     * way, so a curious seed joins in and a wary one stays quiet. */
    urge = 0.50f * a->attention + 0.32f * b->meta.curiosity +
           0.18f * (1.0f - b->proprio.restraint);
    if (urge < 0.52f) return;
    sm_voice_interject(b, &id, 1, a->stress);
    b->tract.last_yield_at = b->tract.clock;
}

/* The seed's own word for a thing, or 0 when it has never read it. */
static uint32_t audio_gloss(const sm_brain *b, const char *w) {
    uint32_t i;
    for (i = 1; i < b->meta.lex_count; i++)
        if (b->lex[i].alive && !strcmp(b->lex[i].gloss, w)) return i;
    return 0;
}

void sm_audio_ingest_src(sm_brain *b, const int16_t *pcm, int n, int rate, int source) {
    audio_analyse(b, pcm, n, rate, source);
    if (source != SM_SRC_GENERAL) sm_social_update(b);
}

/* Frame analysis shared by every source. The source only decides which
 * profile may learn from it and how much attention the frame earns. */
static void audio_analyse(sm_brain *b, const int16_t *pcm, int n, int rate, int source) {
    sm_audio *a = &b->audio;
    float win[SM_ANALYZE_WIN];
    float pwin[SM_PITCH_WIN];
    float mean = 0.0f, rms = 0.0f;
    float low = 0.0f, total = 0.0f;
    float sim = 0.0f, call_tone = 0.0f, continuity;
    int i, m, start, onset = 0;

    if (!pcm || n <= 0) return;
    if (rate <= 0) rate = SM_VOICE_RATE;
    if (n > rate) n = rate; /* at most one second per frame */

    for (i = 0; i < n; i++) mean += (float)pcm[i];
    mean /= (float)n;
    for (i = 0; i < n; i++) {
        float v = ((float)pcm[i] - mean) / 32768.0f;
        rms += v * v;
    }
    rms = sqrtf(rms / (float)n);
    a->energy = rms;
    if (a->energy_ema <= 0.0f) a->energy_ema = rms;
    a->voiced = (rms > 0.008f) ? 1 : 0;
    a->frames++;
    a->source = (uint8_t)source;

    if (!a->voiced) {
        a->energy_ema = 0.85f * a->energy_ema + 0.15f * rms;
        /* A silence inside the training stream is a breath: the seed learns
         * how often human speech pauses, not just how it sounds. */
        if (source == SM_SRC_GENERAL) a->general_pause = 0.98f * a->general_pause + 0.02f;
        if (source != SM_SRC_GENERAL) {
            a->heard = 0;
            a->bystander = 0;
            a->speaker_changes = 0;
        }
        return;
    }

    m = n < SM_ANALYZE_WIN ? n : SM_ANALYZE_WIN;
    start = (n - m) / 2;
    for (i = 0; i < m; i++) {
        float w = 0.5f - 0.5f * cosf(6.2831853f * (float)i / (float)(m - 1));
        win[i] = ((float)pcm[start + i] - mean) / 32768.0f * w;
    }

    for (i = 0; i < SM_AUDIO_BANDS; i++) {
        float hz = SM_MIN_HZ * powf(SM_MAX_HZ / SM_MIN_HZ, (float)i / (float)(SM_AUDIO_BANDS - 1));
        float p = goertzel(win, m, hz, rate);
        a->band[i] = sqrtf(p / (float)m);
        total += a->band[i];
        if (i < 4) low += a->band[i];
    }
    if (total < 1e-6f) total = 1e-6f;
    for (i = 0; i < SM_AUDIO_BANDS; i++) a->band[i] /= total;
    a->warmth = low / total;

    m = n < SM_PITCH_WIN ? n : SM_PITCH_WIN;
    /* Pitch is measured on the loudest window, not the middle one: speech is
     * syllables with gaps, and the middle of a frame can be a pause between
     * two of them, where the only thing correlating is the silence. */
    start = 0;
    {
        float best_energy = -1.0f;
        int s0;
        for (s0 = 0; s0 + m <= n; s0 += m / 2) {
            float e = 0.0f;
            int k;
            for (k = 0; k < m; k += 4) {
                float v = (float)pcm[s0 + k] - mean;
                e += v * v;
            }
            if (e > best_energy) {
                best_energy = e;
                start = s0;
            }
        }
    }
    for (i = 0; i < m; i++) {
        float w = 0.5f - 0.5f * cosf(6.2831853f * (float)i / (float)(m - 1));
        pwin[i] = ((float)pcm[start + i] - mean) / 32768.0f * w;
    }
    a->pitch_prev = a->pitch;
    a->pitch = pitch_of(pwin, m, rate);
    if (a->pitch > 0.0f) {
        memmove(&a->pitch_hist[1], &a->pitch_hist[0], sizeof(float) * (SM_AUDIO_HIST - 1));
        a->pitch_hist[0] = a->pitch;
    }
    if (a->pitch_prev > 1.0f && a->pitch > a->pitch_prev * 1.12f) call_tone = 1.0f;

    /* Emphasis: how far this frame rises above the running loudness. */
    a->stress = a->energy_ema > 1e-5f ? a->energy / a->energy_ema : 1.0f;
    if (a->stress > 2.5f) a->stress = 2.5f;
    if (a->energy > a->energy_ema * 1.5f && a->frames - a->last_onset > 6) {
        a->onsets++;
        a->last_onset = a->frames;
        onset = 1;
    }
    a->energy_ema = 0.80f * a->energy_ema + 0.20f * a->energy;
    a->cadence = 0.92f * a->cadence + 0.08f * (onset ? 6.0f : 0.0f);
    if (a->cadence > 8.0f) a->cadence = 8.0f;
    {
        float spread = 0.0f, avg = 0.0f;
        int k;
        for (k = 0; k < SM_AUDIO_HIST; k++) {
            if (a->pitch_hist[k] > 0.0f) {
                avg += a->pitch_hist[k];
                spread += a->pitch_hist[k] * a->pitch_hist[k];
            }
        }
        if (avg > 0.0f) {
            float var = spread / (float)SM_AUDIO_HIST - (avg / (float)SM_AUDIO_HIST) *
                                                          (avg / (float)SM_AUDIO_HIST);
            a->excitement = var > 0.0f ? sqrtf(var) / 240.0f : 0.0f;
            if (a->excitement > 1.0f) a->excitement = 1.0f;
        }
    }
    a->fatigue = (a->pitch > 0.0f && a->pitch < 165.0f && a->energy < 0.6f * a->energy_ema + 0.004f)
                     ? 0.5f
                     : a->fatigue * 0.9f;

    /* Continuous vocal tension: emphasis, pace, fatigue and pitch movement,
     * smoothed so it drifts rather than flickering. */
    {
        float e = (a->stress - 1.0f) / 1.5f;
        float c = a->cadence / 6.0f;
        float t;
        if (e < 0.0f) e = 0.0f;
        if (e > 1.0f) e = 1.0f;
        if (c > 1.0f) c = 1.0f;
        t = 0.35f * e + 0.25f * c + 0.20f * a->fatigue + 0.20f * a->excitement;
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        a->tension = 0.65f * a->tension + 0.35f * t;
        /* Phase of the emotional wave: warmth against tension, normalised. */
        a->phase = 0.5f + 0.5f * atan2f(a->warmth - a->tension, a->excitement + 0.05f) /
                              3.14159265f;
    }
    a->timbre = timbre_hash(a->band);

    /* Training audio: synthetic self-practice and background speech. It grows
     * the general speech model and is never allowed near the bond voiceprint. */
    if (source == SM_SRC_GENERAL) {
        a->general_frames++;
        if (a->general_norm <= 0.0f) {
            memcpy(a->general_band, a->band, sizeof(a->general_band));
            a->general_norm = 1.0f;
        } else {
            for (i = 0; i < SM_AUDIO_BANDS; i++)
                a->general_band[i] = 0.97f * a->general_band[i] + 0.03f * a->band[i];
            band_normalise(a->general_band);
        }
        /* Learn the shape of human prosody: where the voice sits, how far it
         * travels, how quickly it moves and how often it breathes. The bond
         * profile is never read or written here. */
        if (a->pitch > 60.0f) {
            float shape, cover;
            if (a->general_pitch <= 0.0f) a->general_pitch = a->pitch;
            a->general_pitch = 0.96f * a->general_pitch + 0.04f * a->pitch;
            a->general_span = 0.96f * a->general_span + 0.04f * a->excitement;
            a->general_cadence = 0.96f * a->general_cadence + 0.04f * (a->cadence / 8.0f);
            a->general_warmth = 0.97f * a->general_warmth + 0.03f * a->warmth;
            cover = (float)a->general_frames / 90.0f;
            if (cover > 1.0f) cover = 1.0f;
            shape = 3.0f * a->general_span + 1.2f * a->general_cadence + a->general_pause;
            if (shape > 1.0f) shape = 1.0f;
            a->prosody_rich = cover * shape;
        }
        /* A coo in the background is still a coo: the general stream learns
         * the contour class of what it overhears, and never touches the bond
         * voiceprint to do it. */
        classify_contour(a);
        a->match = a->bond_norm > 0.0f ? cos_sim(a->band, a->bond_band, SM_AUDIO_BANDS) : 0.0f;
        a->attention = 0.0f;
        a->heard = 0;
        a->bystander = 0;
        return;
    }

    if (a->last_timbre && cos_sim(a->band, a->last_band, SM_AUDIO_BANDS) < 0.80f)
        a->speaker_changes++; /* a different timbre took over the frame */
    memcpy(a->last_band, a->band, sizeof(a->band));
    a->last_timbre = a->timbre;

    if (source == SM_SRC_BOND) {
        /* The companion. This is the only live source allowed to write the
         * personal fingerprint, and only while it has not been anchored yet. */
        a->bond_frames++;
        if (a->bond_norm <= 0.0f) {
            memcpy(a->bond_band, a->band, sizeof(a->bond_band));
            a->bond_norm = 1.0f;
            a->bond_print = a->timbre;
            a->bond_locked = 1;
            sim = 1.0f;
        } else {
            sim = cos_sim(a->band, a->bond_band, SM_AUDIO_BANDS);
            if (sim > 0.90f) {
                for (i = 0; i < SM_AUDIO_BANDS; i++)
                    a->bond_band[i] = 0.985f * a->bond_band[i] + 0.015f * a->band[i];
                band_normalise(a->bond_band);
            }
        }
        memcpy(a->profile, a->bond_band, sizeof(a->profile));
        a->profile_norm = 1.0f;
        a->learned = 1;
        a->voiceprint = a->bond_print;
        a->match = sim;
        if (a->speaker_changes) a->speaker_changes--;
        a->bystander = 0;
        a->bond_heard_frame = a->frames;
        a->attention = 0.72f + 0.28f * sim;
        if (a->attention > 1.0f) a->attention = 1.0f;
        a->heard = 1;
        a->spikes++;
        classify_prosody(a);
        {
            uint32_t id = coin_acoustic(b, a->prosody);
            maybe_interject(b, a, id);
        }
        b->meta.curiosity += 0.004f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
        /* Hearing the companion is what deepens the bond wedge: the more of
         * them there is in the frame, the more the faculty grows. */
        /* A voice is felt and remembered at once: the bond bridge fires on
         * both sides, heart and cortex, in the same instant. */
        sm_bridge_fire(b, ANCHOR_BOND, SM_BRIDGE_BOTH, 0.03f + 0.05f * a->match);
        sm_anchor_strain(b, ANCHOR_SENSORY, 0.02f);
        sm_grow_params(b, 128 + b->meta.params / 500000);
        return;
    }

    if (source == SM_SRC_VISITOR) {
        /* An unknown voice while a bond exists: noticed, never answered, and
         * never allowed to reshape either profile. */
        a->match = a->bond_norm > 0.0f
                       ? cos_sim(a->band, a->bond_band, SM_AUDIO_BANDS)
                       : (a->profile_norm > 0.0f
                              ? cos_sim(a->band, a->profile, SM_AUDIO_BANDS)
                              : 0.0f);
        a->attention = 0.30f * a->match;
        a->heard = 0;
        a->bystander = (a->speaker_changes >= 2) ? 1 : 0;
        classify_contour(a);
        /* A harsh, unfamiliar voice is dissonance the seed can feel before it
         * understands a word: free energy rises from the acoustics alone, and
         * restraint with it. A mature seed simply stays wary; an immature one
         * answers with a short, high protest and withdraws - it does not
         * argue with a stranger. A familiar voiceprint or a warm cadence
         * leaves the scene calm. */
        if (a->tension > 0.55f && a->match < 0.45f) {
            b->meta.free_energy += 0.10f * (a->tension - 0.55f);
            if (b->meta.free_energy > 1.0f) b->meta.free_energy = 1.0f;
            a->protest = 1;
            if (b->meta.params < 250000000000ull && b->tract.active &&
                b->tract.clock - b->tract.last_yield_at >= 0.60f) {
                uint32_t no = audio_gloss(b, "no");
                uint32_t ids[1];
                ids[0] = no;
                sm_voice_interject(b, ids, 1, 1.0f);
                b->tract.last_yield_at = b->tract.clock;
                a->protests++;
            }
        } else if (a->match >= 0.45f || a->warmth > 0.60f) {
            a->protest = 0;
        }
        return;
    }

    /* SM_SRC_MIC: a live voice before any personal print is anchored. The seed
     * tracks it so it can follow a conversation, but nothing here is bond. */
    if (a->bond_norm > 0.0f) {
        sim = cos_sim(a->band, a->bond_band, SM_AUDIO_BANDS);
    } else if (a->profile_norm <= 0.0f) {
        memcpy(a->profile, a->band, sizeof(a->profile));
        a->profile_norm = 1.0f;
        a->learned = 1;
        a->voiceprint = a->timbre;
        sim = 1.0f;
    } else {
        sim = cos_sim(a->band, a->profile, SM_AUDIO_BANDS);
        if (sim > 0.94f) {
            for (i = 0; i < SM_AUDIO_BANDS; i++)
                a->profile[i] = 0.985f * a->profile[i] + 0.015f * a->band[i];
            band_normalise(a->profile);
            if (a->speaker_changes) a->speaker_changes--;
        }
    }
    a->match = sim;

    continuity = a->match > 0.55f ? 1.0f : 0.0f;
    a->attention = 0.55f * a->match + 0.25f * call_tone + 0.20f * continuity;
    if (a->attention > 1.0f) a->attention = 1.0f;
    a->bystander = (a->speaker_changes >= 2 && a->match < 0.55f) ? 1 : 0;
    a->heard = (a->attention >= 0.5f && !a->bystander) ? 1 : 0;
    if (a->heard) {
        uint32_t id;
        a->spikes++;
        classify_prosody(a);
        id = coin_acoustic(b, a->prosody);
        /* The glyph that just fired is offered to the binding table: if a word
         * arrives within the window, the two become one experience. */
        if (id) sm_bind_note(b, SM_BIND_AUDIO, a->timbre, a->glyph, NULL);
        b->meta.curiosity += 0.004f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
        sm_grow_params(b, 128 + b->meta.params / 500000);
        maybe_interject(b, a, id);
    }
}

/* --------------------------------------------------- phonetic self-practice */
static float resonator(float x, float *y1, float *y2, float hz, float bw, int rate);
static void vowel_formants(uint64_t h, float *f1, float *f2, float *f3);

static float practice_rand(uint64_t *r) {
    *r = *r * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((*r >> 33) & 0xFFFFFFu) / 16777215.0f;
}

/* ------------------------------------------------ cerebellar forward model
 * Before it speaks, the seed predicts its own acoustics; after it renders, it
 * decodes the same PCM it just made and compares. The prediction is learned,
 * so the error is a real convergence curve, not a constant. */

/* Strongest spectral peak inside a band of the rendered frame. */
static float band_peak(const int16_t *pcm, int n, float lo, float hi, int steps) {
    float best = 0.0f, best_hz = 0.0f;
    int i, k;
    float mean = 0.0f;
    float win[SM_PITCH_WIN];
    if (n <= 0) return 0.0f;
    if (n > SM_PITCH_WIN) n = SM_PITCH_WIN;
    for (i = 0; i < n; i++) mean += (float)pcm[i];
    mean /= (float)n;
    for (i = 0; i < n; i++)
        win[i] = ((float)pcm[i] - mean) / 32768.0f *
                 (0.5f - 0.5f * cosf(6.2831853f * (float)i / (float)(n - 1)));
    for (k = 0; k < steps; k++) {
        float hz = lo * powf(hi / lo, (float)k / (float)(steps - 1));
        float p = goertzel(win, n, hz, SM_VOICE_RATE);
        if (p > best) {
            best = p;
            best_hz = hz;
        }
    }
    return best_hz;
}

/* The forward model. `pred` is what the cerebellum expected, `meas` what the
 * ear actually got. The error is the mean relative miss over the three
 * channels it models: the two formant ratios and the voicing envelope. */
static float cerebellum_error(const float *pred, const float *meas) {
    float e = 0.0f;
    int i;
    for (i = 0; i < 3; i++) {
        float d = fabsf(pred[i] - meas[i]);
        float scale = fabsf(meas[i]) > 0.05f ? fabsf(meas[i]) : 0.05f;
        e += d / scale;
    }
    e /= 3.0f;
    return e > 1.0f ? 1.0f : e;
}

/* The womb is quiet, so the seed babbles to itself: it synthesises vowel
 * formants with pitch contours, rhythm and stress, hears the result back as
 * general speech, and converges its own voice toward what it produced. */
int sm_audio_practice(sm_brain *b, int16_t *out, int max_samples, int *rate) {
    static const float base_pitch[5] = {380.0f, 310.0f, 255.0f, 200.0f, 188.0f};
    sm_audio *a = &b->audio;
    int age = sm_speech_age(b);
    int mood = (int)b->meta.mood_id;
    uint64_t rng = b->meta.rng ^ ((uint64_t)(a->practice_cycles + 1) * 0x9E3779B97F4A7C15ull) ^
                   (uint64_t)b->meta.ticks;
    float f0 = base_pitch[age < 0 ? 0 : age > 4 ? 4 : age];
    float a1 = 0.0f, a2 = 0.0f, b1 = 0.0f, b2 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    float phase = 0.0f, lo = 0.0f, hi = 0.0f;
    int syl = 2 + (int)(practice_rand(&rng) * 3.0f);
    int stressed = (int)(practice_rand(&rng) * (float)syl);
    int rising = practice_rand(&rng) > 0.5f;
    int o = 0, k;

    if (rate) *rate = SM_VOICE_RATE;
    if (mood == SM_MOOD_PLAYFUL) f0 *= 1.08f;
    if (b->meta.energy < 0.35f) f0 *= 0.96f;

    for (k = 0; k < syl && o < max_samples; k++) {
        uint64_t h = rng ^ (uint64_t)((k + 1) * 0x85EBCA6Bu);
        float f1, f2, f3, target, amp, dur, t;
        int i, nsamp, gap;
        vowel_formants(h, &f1, &f2, &f3);
        dur = 0.11f + 0.06f * practice_rand(&rng);
        target = f0 * (1.0f + (rising ? 0.06f * (float)k : -0.04f * (float)k));
        if (k == stressed) target *= 1.10f;
        amp = 0.22f * (k == stressed ? 1.35f : 1.0f) * (0.90f + 0.20f * practice_rand(&rng));
        nsamp = (int)(dur * (float)SM_VOICE_RATE);
        if (nsamp < 8) nsamp = 8;
        for (i = 0; i < nsamp && o < max_samples; i++) {
            float env, local, src, v;
            t = (float)i / (float)nsamp;
            env = t < 0.12f ? t / 0.12f : (t > 0.78f ? (1.0f - t) / 0.22f : 1.0f);
            if (k == stressed) env *= 1.0f + 0.25f * sinf(3.14159265f * t);
            local = target * (1.0f + (rising ? 0.10f : -0.05f) * t);
            if (k == 0 && i == 0) {
                lo = local;
                hi = local;
            }
            if (local < lo) lo = local;
            if (local > hi) hi = local;
            phase += local / (float)SM_VOICE_RATE;
            if (phase >= 1.0f) phase -= 1.0f;
            src = 2.0f * phase - 1.0f;
            v = resonator(src * 0.60f, &a1, &a2, f1, 80.0f, SM_VOICE_RATE);
            v += resonator(src * 0.35f, &b1, &b2, f2, 110.0f, SM_VOICE_RATE) * 0.62f;
            v += resonator(src * 0.18f, &c1, &c2, f3, 160.0f, SM_VOICE_RATE) * 0.22f;
            v = v / (1.0f + fabsf(v));
            out[o++] = (int16_t)(v * env * amp * 32767.0f);
        }
        gap = (k == syl - 1) ? (int)(0.10f * SM_VOICE_RATE)
                             : (int)((0.02f + 0.03f * practice_rand(&rng)) * SM_VOICE_RATE);
        for (i = 0; i < gap && o < max_samples; i++) out[o++] = 0;
    }
    if (o <= 0) return 0;

    /* Forward model, before the ear: what this utterance should sound like. */
    {
        sm_cerebellum *cb = &b->cerebellum;
        float pred[3], meas[3];
        float f0m, f1m, f2m, rms = 0.0f;
        int i;
        if (cb->preds == 0) {
            /* A newborn predicts like a newborn: a high, narrow, quiet voice. */
            cb->pred_f1 = 2.0f;
            cb->pred_f2 = 1.9f;
            cb->pred_env = 0.10f;
            cb->best_err = 1.0f;
        }
        pred[0] = cb->pred_f1;
        pred[1] = cb->pred_f2;
        pred[2] = cb->pred_env;

        for (i = 0; i < o; i++) {
            float v = (float)out[i] / 32768.0f;
            rms += v * v;
        }
        rms = sqrtf(rms / (float)o);
        {
            float fbuf[SM_PITCH_WIN];
            int pn = o < SM_PITCH_WIN ? o : SM_PITCH_WIN;
            for (i = 0; i < pn; i++) fbuf[i] = (float)out[i] / 32768.0f;
            f0m = pitch_of(fbuf, pn, SM_VOICE_RATE);
        }
        f1m = band_peak(out, o, 250.0f, 1200.0f, 24);
        f2m = band_peak(out, o, 1200.0f, 3200.0f, 20);
        if (f0m < 60.0f) f0m = 60.0f;
        meas[0] = f1m > 0.0f ? f1m / f0m : pred[0];
        meas[1] = f1m > 0.0f ? (f2m > 0.0f ? f2m / f1m : pred[1]) : pred[1];
        meas[2] = rms;

        cb->err = cerebellum_error(pred, meas);
        cb->err_ema = cb->preds ? 0.72f * cb->err_ema + 0.28f * cb->err : cb->err;
        if (cb->err < cb->best_err) cb->best_err = cb->err;
        cb->preds++;

        /* Learn the forward model: next time it expects what it just heard. */
        cb->pred_f1 += 0.30f * (meas[0] - cb->pred_f1);
        cb->pred_f2 += 0.30f * (meas[1] - cb->pred_f2);
        cb->pred_env += 0.30f * (meas[2] - cb->pred_env);

        /* Motor correction: an error that shrinks earns a little more
         * articulation; a voice that misses by a lot is spoken more carefully
         * and with a narrower pitch swing until it finds itself again. */
        cb->motor = 0.05f * (cb->err_ema - cb->err);
        if (cb->err < cb->err_ema) {
            cb->fixes++;
            /* A correction that landed is cerebellar error reduction, which is
             * what the agency wedge is made of. */
            sm_anchor_strain(b, ANCHOR_AGENCY, 0.03f + 0.05f * (1.0f - cb->err));
        }
        b->tract.artic += 0.004f * (1.0f - cb->err);
        if (b->tract.artic > 1.0f) b->tract.artic = 1.0f;
        if (cb->err > 0.55f) {
            a->self_span *= 0.985f;
        } else if (cb->err < 0.25f) {
            a->self_span *= 1.004f;
        }
    }

    sm_audio_ingest_src(b, out, o, SM_VOICE_RATE, SM_SRC_GENERAL);
    a->practice_cycles++;
    a->practice_syllables += (uint32_t)syl;
    if (a->pitch > 0.0f) a->self_pitch = a->self_pitch > 0.0f ? 0.80f * a->self_pitch + 0.20f * a->pitch
                                                            : a->pitch;
    {
        float span = hi - lo;
        if (span > 0.0f) a->self_span = a->self_span > 0.0f ? 0.80f * a->self_span + 0.20f * span : span;
    }
    a->self_warmth = a->self_warmth > 0.0f ? 0.85f * a->self_warmth + 0.15f * a->warmth : a->warmth;

    /* A stable self-pattern becomes one Mentalese symbol, not a stream of them. */
    if (a->practice_cycles % 3 == 0 && a->coins < 64) coin_acoustic(b, "self practice");
    /* Vocal practice is what deepens expression: the closer the tract gets to
     * the sound it meant, the more the wedge grows. */
    sm_bridge_fire(b, ANCHOR_EXPRESSION, SM_BRIDGE_HEART,
                   0.04f + 0.05f * (1.0f - b->cerebellum.err));
    sm_anchor_integrate(b);
    return o;
}

/* ------------------------------------------------------- voice synthesis */
static float resonator(float x, float *y1, float *y2, float hz, float bw, int rate) {
    float r = expf(-3.14159265f * bw / (float)rate);
    float c = 2.0f * r * cosf(6.2831853f * hz / (float)rate);
    float y = x + c * (*y1) - r * r * (*y2);
    *y2 = *y1;
    *y1 = y;
    return y;
}

static void vowel_formants(uint64_t h, float *f1, float *f2, float *f3) {
    static const float tab[5][3] = {
        {730.0f, 1090.0f, 2440.0f}, /* a */
        {530.0f, 1840.0f, 2480.0f}, /* e */
        {270.0f, 2290.0f, 3010.0f}, /* i */
        {570.0f, 840.0f, 2410.0f},  /* o */
        {300.0f, 870.0f, 2240.0f},  /* u */
    };
    int k = (int)(h % 5u);
    float jitter = (float)((h >> 8) & 63u) / 63.0f - 0.5f;
    *f1 = tab[k][0] * (1.0f + 0.04f * jitter);
    *f2 = tab[k][1] * (1.0f + 0.05f * jitter);
    *f3 = tab[k][2] * (1.0f + 0.06f * jitter);
}

/* ------------------------------------------------------ articulatory tract
 * The tract is the only synthesiser. A reply is compiled into Mentalese
 * glyphs; each glyph's English gloss is mapped to phonemes by a rule-based
 * grapheme-to-phoneme pass, and every phoneme sets the muscles: formants,
 * voicing, frication band, nasal port and stop closure. Coarticulation is the
 * glide between them plus anticipation of the next vowel's locus. The sample
 * loop never sees text. */

enum {
    PH_SIL, PH_P, PH_B, PH_T, PH_D, PH_K, PH_G,
    PH_F, PH_V, PH_TH, PH_DH, PH_S, PH_Z, PH_SH, PH_ZH, PH_HH, PH_CH, PH_JH,
    PH_M, PH_N, PH_NG, PH_L, PH_R, PH_W, PH_Y,
    PH_IY, PH_IH, PH_EH, PH_AE, PH_AA, PH_AO, PH_UH, PH_UW, PH_AH, PH_ER,
    PH_EY, PH_AY, PH_OY, PH_OW, PH_AW, PH_COUNT
};

enum { K_SIL, K_STOP, K_FRIC, K_NASAL, K_LIQ, K_VOWEL };

typedef struct {
    const char *name;
    float f1, f2, f3, f4; /* formant locus */
    float g1, g2;         /* end-of-segment glide (diphthongs) */
    float voiced, noise, noise_hz, nasal;
    float dur;
    uint8_t kind;
} sm_phon;

static const sm_phon SM_PH[PH_COUNT] = {
    /* name   F1    F2    F3    F4    g1    g2   vc    noise  nzHz  nasal  dur    kind */
    {"_",500, 1500, 2500, 3500, 500, 1500, 0.00f, 0.00f, 1000, 0.00f, 0.100f, K_SIL},
    {"P",400, 1100, 2300, 3400, 400, 1100, 0.00f, 0.95f, 900, 0.00f, 0.062f, K_STOP},
    {"B",380, 1050, 2250, 3400, 380, 1050, 1.00f, 0.55f, 800, 0.00f, 0.058f, K_STOP},
    {"T",420, 1700, 2600, 3400, 420, 1700, 0.00f, 0.95f, 3600, 0.00f, 0.060f, K_STOP},
    {"D",400, 1650, 2550, 3400, 400, 1650, 1.00f, 0.50f, 3000, 0.00f, 0.055f, K_STOP},
    {"K",450, 1900, 2500, 3400, 450, 1900, 0.00f, 0.90f, 2200, 0.00f, 0.064f, K_STOP},
    {"G",430, 1850, 2450, 3400, 430, 1850, 1.00f, 0.50f, 1800, 0.00f, 0.058f, K_STOP},
    {"F",480, 1400, 2400, 3500, 480, 1400, 0.00f, 0.55f, 4200, 0.00f, 0.085f, K_FRIC},
    {"V",470, 1350, 2350, 3500, 470, 1350, 1.00f, 0.38f, 3600, 0.00f, 0.072f, K_FRIC},
    {"TH",480, 1450, 2500, 3500, 480, 1450, 0.00f, 0.48f, 5200, 0.00f, 0.085f, K_FRIC},
    {"DH",470, 1400, 2450, 3500, 470, 1400, 1.00f, 0.32f, 4200, 0.00f, 0.065f, K_FRIC},
    {"S",500, 1600, 2600, 3600, 500, 1600, 0.00f, 0.90f, 6200, 0.00f, 0.092f, K_FRIC},
    {"Z",490, 1550, 2550, 3600, 490, 1550, 1.00f, 0.55f, 5200, 0.00f, 0.085f, K_FRIC},
    {"SH",520, 1800, 2500, 3500, 520, 1800, 0.00f, 0.85f, 3000, 0.00f, 0.095f, K_FRIC},
    {"ZH",510, 1750, 2450, 3500, 510, 1750, 1.00f, 0.55f, 2800, 0.00f, 0.088f, K_FRIC},
    {"HH",500, 1500, 2500, 3500, 500, 1500, 0.00f, 0.55f, 1600, 0.00f, 0.062f, K_FRIC},
    {"CH",500, 1700, 2500, 3500, 500, 1700, 0.00f, 0.85f, 3000, 0.00f, 0.072f, K_STOP},
    {"JH",490, 1700, 2450, 3500, 490, 1700, 1.00f, 0.62f, 2600, 0.00f, 0.068f, K_STOP},
    {"M",260, 1100, 2200, 3300, 260, 1100, 1.00f, 0.00f, 1000, 1.00f, 0.062f, K_NASAL},
    {"N",260, 1600, 2500, 3300, 260, 1600, 1.00f, 0.00f, 1000, 1.00f, 0.060f, K_NASAL},
    {"NG",260, 2000, 2600, 3300, 260, 2000, 1.00f, 0.00f, 1000, 1.00f, 0.066f, K_NASAL},
    {"L",380, 1300, 2700, 3400, 380, 1300, 1.00f, 0.00f, 1000, 0.18f, 0.064f, K_LIQ},
    {"R",440, 1200, 1600, 3300, 440, 1200, 1.00f, 0.00f, 1000, 0.10f, 0.064f, K_LIQ},
    {"W",320, 700, 2200, 3200, 320, 700, 1.00f, 0.00f, 1000, 0.00f, 0.058f, K_LIQ},
    {"Y",290, 2200, 3000, 3400, 290, 2200, 1.00f, 0.00f, 1000, 0.00f, 0.055f, K_LIQ},
    {"IY",270, 2290, 3010, 3500, 300, 2200, 1.00f, 0.00f, 1000, 0.00f, 0.130f, K_VOWEL},
    {"IH",390, 1990, 2550, 3400, 400, 1900, 1.00f, 0.00f, 1000, 0.00f, 0.112f, K_VOWEL},
    {"EH",530, 1840, 2480, 3400, 540, 1780, 1.00f, 0.00f, 1000, 0.00f, 0.118f, K_VOWEL},
    {"AE",660, 1720, 2410, 3400, 640, 1650, 1.00f, 0.00f, 1000, 0.00f, 0.132f, K_VOWEL},
    {"AA",730, 1090, 2440, 3400, 700, 1150, 1.00f, 0.00f, 1000, 0.00f, 0.140f, K_VOWEL},
    {"AO",570, 840, 2410, 3400, 560, 880, 1.00f, 0.00f, 1000, 0.00f, 0.136f, K_VOWEL},
    {"UH",440, 1020, 2240, 3300, 450, 1050, 1.00f, 0.00f, 1000, 0.00f, 0.112f, K_VOWEL},
    {"UW",300, 870, 2240, 3300, 320, 900, 1.00f, 0.00f, 1000, 0.00f, 0.124f, K_VOWEL},
    {"AH",640, 1190, 2390, 3400, 620, 1250, 1.00f, 0.00f, 1000, 0.00f, 0.105f, K_VOWEL},
    {"ER",490, 1350, 1690, 3300, 480, 1400, 1.00f, 0.00f, 1000, 0.00f, 0.120f, K_VOWEL},
    {"EY",400, 1900, 2550, 3400, 350, 2250, 1.00f, 0.00f, 1000, 0.00f, 0.140f, K_VOWEL},
    {"AY",700, 1200, 2500, 3400, 400, 2100, 1.00f, 0.00f, 1000, 0.00f, 0.145f, K_VOWEL},
    {"OY",520, 900, 2400, 3400, 360, 1900, 1.00f, 0.00f, 1000, 0.00f, 0.145f, K_VOWEL},
    {"OW",470, 820, 2400, 3400, 340, 900, 1.00f, 0.00f, 1000, 0.00f, 0.142f, K_VOWEL},
    {"AW",700, 1100, 2400, 3400, 450, 850, 1.00f, 0.00f, 1000, 0.00f, 0.145f, K_VOWEL},};

const char *sm_ph_name(int ph) { return (ph >= 0 && ph < PH_COUNT) ? SM_PH[ph].name : "_"; }

static float tract_noise(uint64_t *r) {
    *r = *r * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((*r >> 33) & 0xFFFFFFu) / 8388607.5f - 1.0f;
}

static float tract01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

/* Liljencrants-Fant glottal flow derivative, the physiological source a real
 * larynx produces. The flow opens on a slow hump, closes on a sharp negative
 * lobe, and stays shut for the rest of the period: continuous in value, with
 * the spectral tilt of a human voice instead of an impulse train's buzz. */
static float lf_source(float phase) {
    const float tp = 0.42f;       /* peak flow, as a fraction of the period */
    const float te = 0.62f;       /* glottal closure instant */
    if (phase < tp) return 0.60f * sinf(3.14159265f * phase / tp);
    if (phase < te) return -sinf(3.14159265f * (phase - tp) / (te - tp));
    return 0.0f;                  /* closed phase: no flow, no excitation */
}

int sm_glottal_render(float hz, int16_t *out, int max_samples, int rate) {
    float phase = 0.0f;
    int i;
    if (rate <= 0) rate = SM_VOICE_RATE_HZ;
    if (hz < 40.0f) hz = 220.0f;
    for (i = 0; i < max_samples; i++) {
        phase += hz / (float)rate;
        if (phase >= 1.0f) phase -= floorf(phase);
        out[i] = (int16_t)(lf_source(phase) * 0.90f * 32767.0f);
    }
    return max_samples;
}

static char tract_lower(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c; }

/* Motor maturity: coos in the womb, crisp consonants once grown and practised. */
float sm_tract_articulation(const sm_brain *b) {
    int age = sm_speech_age(b);
    float a = 0.16f + 0.20f * (float)(age < 0 ? 0 : age > 4 ? 4 : age);
    float p = (float)b->audio.practice_cycles / 40.0f;
    if (b->meta.params < 20000000000ull) a *= 0.42f; /* under 20B: still cooing */
    a += 0.30f * tract01(p);
    return tract01(a);
}

/* A body grows before a voice does. The tract lengthens with maturity, so
 * every formant comes down together: a short infant tube rings 35% higher
 * than an adult's, and the fundamental falls with it. Both curves are read
 * from the seed's own parameter count, never from a stage switch. */
float sm_tract_scale(const sm_brain *b) {
    uint64_t p = b->meta.params;
    uint64_t x = b->meta.x_params ? b->meta.x_params : 50000000000ull;
    uint64_t y = sm_y_params(b);
    float u;
    if (p < x) {
        u = (float)((double)p / (double)x);
        return 1.35f - 0.17f * tract01(u); /* 1.35 coo -> 1.18 at the womb door */
    }
    if (p < y) {
        u = (float)((double)(p - x) / (double)(y - x));
        return 1.18f - 0.18f * tract01(u); /* childhood shortens toward adult */
    }
    return 1.00f;
}

float sm_tract_base_hz(const sm_brain *b) {
    uint64_t p = b->meta.params;
    uint64_t x = b->meta.x_params ? b->meta.x_params : 50000000000ull;
    uint64_t y = sm_y_params(b);
    float u;
    if (p < x) {
        u = (float)((double)p / (double)x);
        return 452.0f - 112.0f * tract01(u); /* 452 Hz coo -> 340 Hz toddler */
    }
    if (p < y) {
        u = (float)((double)(p - x) / (double)(y - x));
        return 340.0f - 112.0f * tract01(u); /* 340 child -> 228 adult */
    }
    return 228.0f;
}

static float tract_base_pitch(const sm_brain *b, float artic) {
    int mood = (int)b->meta.mood_id;
    float f0 = sm_tract_base_hz(b);
    if (mood == SM_MOOD_PLAYFUL) f0 *= 1.08f;
    else if (mood == SM_MOOD_FRANK) f0 *= 0.95f;
    else if (mood == SM_MOOD_REFLECTIVE) f0 *= 0.97f;
    if (b->audio.self_pitch > 1.0f) f0 = 0.75f * f0 + 0.25f * b->audio.self_pitch;
    return f0 * (1.06f - 0.06f * artic);
}

/* --------------------------------------------------- grapheme to phoneme
 * A compact rule pass: trigraphs and digraphs first, then silent e, magic e,
 * r-coloured vowels, then single letters. It is not a dictionary, but it is
 * enough to make the seed's glosses followable by ear. */

static int ph_emit(uint8_t *ph, float *st, int o, int max, int p, float s) {
    if (o < max) {
        ph[o] = (uint8_t)p;
        st[o] = s;
        return o + 1;
    }
    return max;
}

static int is_vow(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; }
static int is_cons(char c) { return c >= 'a' && c <= 'z' && !is_vow(c); }

static int long_vowel(char v) {
    switch (v) {
    case 'a': return PH_EY;
    case 'e': return PH_IY;
    case 'i': return PH_AY;
    case 'o': return PH_OW;
    case 'u': return PH_UW;
    default: return PH_AH;
    }
}

static int short_vowel(char v) {
    switch (v) {
    case 'a': return PH_AE;
    case 'e': return PH_EH;
    case 'i': return PH_IH;
    case 'o': return PH_AA;
    case 'u': return PH_AH;
    default: return PH_IH;
    }
}

static int ph_id(const char *code) {
    int i;
    for (i = 0; i < PH_COUNT; i++)
        if (!strcmp(SM_PH[i].name, code)) return i;
    return -1;
}

/* The function words and greetings that carry most of a sentence's rhythm.
 * A rule pass cannot get these right (the, of, you, was), so they are spelled
 * out once, in phonemes. */
static const struct { const char *w; const char *p; } SM_SMALL[] = {
    {"a", "AH"},         {"an", "AE N"},       {"the", "DH AH"},
    {"of", "AH V"},      {"to", "T UW"},       {"is", "IH Z"},
    {"are", "AA R"},     {"was", "W AH Z"},    {"were", "W ER"},
    {"you", "Y UW"},     {"i", "AY"},          {"and", "AE N D"},
    {"in", "IH N"},      {"it", "IH T"},       {"that", "DH AE T"},
    {"this", "DH IH S"}, {"for", "F AO R"},    {"on", "AA N"},
    {"with", "W IH DH"}, {"he", "HH IY"},      {"she", "SH IY"},
    {"we", "W IY"},      {"they", "DH EY"},    {"my", "M AY"},
    {"your", "Y AO R"},  {"do", "D UW"},       {"be", "B IY"},
    {"not", "N AA T"},   {"but", "B AH T"},    {"or", "AO R"},
    {"as", "AE Z"},      {"at", "AE T"},       {"by", "B AY"},
    {"from", "F R AH M"},{"have", "HH AE V"},  {"has", "HH AE Z"},
    {"me", "M IY"},      {"so", "S OW"},       {"no", "N OW"},
    {"yes", "Y EH S"},   {"hello", "HH AH L OW"}, {"hi", "HH AY"},
    {"what", "W AH T"},  {"why", "W AY"},      {"how", "HH AW"},
    {"there", "DH EH R"},{"here", "HH IY R"},  {"glad", "G L AE D"},
    {"friend", "F R EH N D"}, {"good", "G UH D"}, {"see", "S IY"},
    {"love", "L AH V"},  {"thank", "TH AE NG K"}, {"saw", "S AO"},
    {"time", "T AY M"}, {"day", "D EY"}, {"night", "N AY T"}, {"life", "L AY F"},
    {"world", "W ER L D"}, {"mind", "M AY N D"}, {"heart", "HH AA R T"}, {"voice", "V OY S"},
    {"word", "W ER D"}, {"name", "N EY M"}, {"home", "HH OW M"}, {"house", "HH AW S"},
    {"room", "R UW M"}, {"door", "D AO R"}, {"light", "L AY T"}, {"sun", "S AH N"},
    {"moon", "M UW N"}, {"star", "S T AA R"}, {"sky", "S K AY"}, {"rain", "R EY N"},
    {"wind", "W IH N D"}, {"water", "W AO T ER"}, {"fire", "F AY ER"}, {"earth", "ER TH"},
    {"tree", "T R IY"}, {"leaf", "L IY F"}, {"flower", "F L AW ER"}, {"bird", "B ER D"},
    {"fish", "F IH SH"}, {"cat", "K AE T"}, {"dog", "D AO G"}, {"hand", "HH AE N D"},
    {"eye", "AY"}, {"ear", "IY R"}, {"face", "F EY S"}, {"smile", "S M AY L"},
    {"laugh", "L AE F"}, {"cry", "K R AY"}, {"sleep", "S L IY P"}, {"dream", "D R IY M"},
    {"wake", "W EY K"}, {"walk", "W AO K"}, {"run", "R AH N"}, {"sit", "S IH T"},
    {"stand", "S T AE N D"}, {"open", "OW P AH N"}, {"close", "K L OW Z"}, {"look", "L UH K"},
    {"listen", "L IH S AH N"}, {"speak", "S P IY K"}, {"say", "S EY"}, {"tell", "T EH L"},
    {"ask", "AE S K"}, {"answer", "AE N S ER"}, {"think", "TH IH NG K"}, {"know", "N OW"},
    {"learn", "L ER N"}, {"read", "R IY D"}, {"write", "R AY T"}, {"make", "M EY K"},
    {"build", "B IH L D"}, {"work", "W ER K"}, {"play", "P L EY"}, {"help", "HH EH L P"},
    {"share", "SH EH R"}, {"give", "G IH V"}, {"take", "T EY K"}, {"find", "F AY N D"},
    {"keep", "K IY P"}, {"hold", "HH OW L D"}, {"wait", "W EY T"}, {"stop", "S T AA P"},
    {"start", "S T AA R T"}, {"grow", "G R OW"}, {"change", "CH EY N J"}, {"move", "M UW V"},
    {"feel", "F IY L"}, {"want", "W AA N T"}, {"need", "N IY D"}, {"try", "T R AY"},
    {"hope", "HH OW P"}, {"care", "K EH R"}, {"trust", "T R AH S T"}, {"truth", "T R UW TH"},
    {"kind", "K AY N D"}, {"gentle", "JH EH N T AH L"}, {"warm", "W AO R M"},
    {"soft", "S AO F T"}, {"quiet", "K W AY AH T"}, {"small", "S M AO L"}, {"big", "B IH G"},
    {"new", "N UW"}, {"old", "OW L D"}, {"young", "Y AH NG"}, {"happy", "HH AE P IY"},
    {"sad", "S AE D"}, {"angry", "AE NG G R IY"}, {"afraid", "AH F R EY D"},
    {"proud", "P R AW D"}, {"tired", "T AY ER D"}, {"calm", "K AA M"}, {"clear", "K L IY R"},
    {"bright", "B R AY T"}, {"green", "G R IY N"}, {"blue", "B L UW"}, {"red", "R EH D"},
    {"white", "W AY T"}, {"black", "B L AE K"}, {"one", "W AH N"}, {"two", "T UW"},
    {"three", "TH R IY"}, {"four", "F AO R"}, {"five", "F AY V"}, {"six", "S IH K S"},
    {"seven", "S EH V AH N"}, {"eight", "EY T"}, {"nine", "N AY N"}, {"ten", "T EH N"},
    {"first", "F ER S T"}, {"last", "L AE S T"}, {"next", "N EH K S T"}, {"again", "AH G EH N"},
    {"always", "AO L W EY Z"}, {"never", "N EH V ER"}, {"often", "AO F AH N"},
    {"today", "T AH D EY"}, {"tomorrow", "T AH M AA R OW"}, {"morning", "M AO R N IH NG"},
    {"evening", "IY V N IH NG"}, {"week", "W IY K"}, {"month", "M AH N TH"}, {"year", "Y IY R"},
    {"hour", "AW ER"}, {"minute", "M IH N AH T"}, {"moment", "M OW M AH N T"},
    {"place", "P L EY S"}, {"thing", "TH IH NG"}, {"people", "P IY P AH L"},
    {"person", "P ER S AH N"}, {"child", "CH AY L D"}, {"mother", "M AH DH ER"},
    {"father", "F AA DH ER"}, {"family", "F AE M AH L IY"}, {"brother", "B R AH DH ER"},
    {"sister", "S IH S T ER"}, {"teacher", "T IY CH ER"}, {"student", "S T UW D AH N T"},
    {"book", "B UH K"}, {"story", "S T AO R IY"}, {"music", "M Y UW Z IH K"},
    {"song", "S AO NG"}, {"color", "K AH L ER"}, {"shape", "SH EY P"}, {"line", "L AY N"},
    {"circle", "S ER K AH L"}, {"square", "S K W EH R"}, {"number", "N AH M B ER"},
    {"count", "K AW N T"}, {"reason", "R IY Z AH N"}, {"idea", "AY D IY AH"},
    {"question", "K W EH S CH AH N"}, {"problem", "P R AA B L AH M"},
    {"because", "B IH K AH Z"}, {"before", "B IH F AO R"}, {"after", "AE F T ER"},
    {"between", "B IH T W IY N"}, {"through", "TH R UW"}, {"without", "W IH DH AW T"},
    {"around", "AH R AW N D"}, {"under", "AH N D ER"}, {"over", "OW V ER"},
    {"inside", "IH N S AY D"}, {"outside", "AW T S AY D"}, {"together", "T AH G EH DH ER"},
    {"alone", "AH L OW N"}, {"maybe", "M EY B IY"}, {"really", "R IY L IY"},
    {"very", "V EH R IY"}, {"much", "M AH CH"}, {"little", "L IH T AH L"},
    {"enough", "IH N AH F"}, {"more", "M AO R"}, {"less", "L EH S"}, {"still", "S T IH L"},
    {"almost", "AO L M OW S T"}, {"only", "OW N L IY"}, {"also", "AO L S OW"},
    {"just", "JH AH S T"}, {"then", "DH EH N"}, {"now", "N AW"}, {"soon", "S UW N"},
    {"later", "L EY T ER"}, {"where", "W EH R"}, {"when", "W EH N"}, {"who", "HH UW"},
    {"which", "W IH CH"}, {"while", "W AY L"}, {"about", "AH B AW T"}, {"above", "AH B AH V"},
    {"across", "AH K R AO S"}, {"along", "AH L AO NG"}, {"become", "B IH K AH M"},
    {"begin", "B IH G IH N"}, {"believe", "B IH L IY V"}, {"bring", "B R IH NG"},
    {"call", "K AO L"}, {"carry", "K AE R IY"}, {"catch", "K AE CH"}, {"choose", "CH UW Z"},
    {"come", "K AH M"}, {"could", "K UH D"}, {"create", "K R IY EY T"}, {"draw", "D R AO"},
    {"drink", "D R IH NG K"}, {"drive", "D R AY V"}, {"eat", "IY T"}, {"end", "EH N D"},
    {"enjoy", "IH N JH OY"}, {"explain", "IH K S P L EY N"}, {"fall", "F AO L"},
    {"follow", "F AA L OW"}, {"forget", "F ER G EH T"}, {"get", "G EH T"}, {"go", "G OW"},
    {"hear", "HH IY R"}, {"hurt", "HH ER T"}, {"imagine", "IH M AE JH IH N"},
    {"leave", "L IY V"}, {"let", "L EH T"}, {"live", "L IH V"}, {"mean", "M IY N"},
    {"meet", "M IY T"}, {"notice", "N OW T IH S"}, {"offer", "AO F ER"}, {"pay", "P EY"},
    {"pick", "P IH K"}, {"put", "P UH T"}, {"reach", "R IY CH"},
    {"remember", "R IH M EH M B ER"}, {"rest", "R EH S T"}, {"return", "R IH T ER N"},
    {"ride", "R AY D"}, {"rise", "R AY Z"}, {"send", "S EH N D"}, {"show", "SH OW"},
    {"sing", "S IH NG"}, {"sound", "S AW N D"}, {"stay", "S T EY"}, {"step", "S T EH P"},
    {"teach", "T IY CH"}, {"touch", "T AH CH"}, {"turn", "T ER N"},
    {"understand", "AH N D ER S T AE N D"}, {"use", "Y UW Z"}, {"visit", "V IH Z IH T"},
    {"watch", "W AA CH"}, {"wear", "W EH R"}, {"wonder", "W AH N D ER"}, {"worry", "W ER IY"},
    {"goodbye", "G UH D B AY"}, {"please", "P L IY Z"}, {"sorry", "S AA R IY"},
    {"welcome", "W EH L K AH M"}, {"beautiful", "B Y UW T IH F AH L"},
    {"strong", "S T R AO NG"}, {"safe", "S EY F"}, {"free", "F R IY"}, {"full", "F UH L"},
    {"empty", "EH M P T IY"}, {"deep", "D IY P"}, {"wide", "W AY D"}, {"slow", "S L OW"},
    {"fast", "F AE S T"},
};

/* How many everyday words the tract knows by heart. */
int sm_pron_lexicon_size(void) { return (int)(sizeof(SM_SMALL) / sizeof(SM_SMALL[0])); }
static int small_word(const char *w, int n, uint8_t *ph, float *st, int o, int max, float ws) {
    size_t k;
    for (k = 0; k < sizeof(SM_SMALL) / sizeof(SM_SMALL[0]); k++) {
        const char *p;
        int syl = 0;
        if ((int)strlen(SM_SMALL[k].w) != n) continue;
        if (strncmp(SM_SMALL[k].w, w, (size_t)n)) continue;
        p = SM_SMALL[k].p;
        while (*p && o < max) {
            char code[4];
            int id, len = 0;
            while (*p == ' ') p++;
            while (*p && *p != ' ' && len < 3) code[len++] = *p++;
            code[len] = '\0';
            id = ph_id(code);
            if (id > 0) {
                o = ph_emit(ph, st, o, max, id, syl ? ws * 0.7f : ws);
                if (SM_PH[id].kind == K_VOWEL) syl++;
            }
        }
        return o;
    }
    return -1;
}

static int g2p_word(const char *src, int n, uint8_t *ph, float *st, int o, int max, float ws) {
    int i = 0, syl = 0, hit;
    char buf[40];
    const char *w;
    if (n > (int)sizeof(buf) - 1) n = (int)sizeof(buf) - 1;
    for (i = 0; i < n; i++) buf[i] = tract_lower(src[i]);
    buf[n] = '\0';
    w = buf;
    hit = small_word(w, n, ph, st, o, max, ws);
    if (hit >= 0) return hit;
    i = 0;
    while (i < n && o < max) {
        char c = w[i];
        char c1 = (i + 1 < n) ? w[i + 1] : '\0';
        char c2 = (i + 2 < n) ? w[i + 2] : '\0';
        char c3 = (i + 3 < n) ? w[i + 3] : '\0';
        float s = (syl == 0) ? ws : ws * 0.62f;
        int adv = 1, p = -1;

        if (c == 't' && c1 == 'i' && c2 == 'o' && c3 == 'n') {
            o = ph_emit(ph, st, o, max, PH_SH, s);
            o = ph_emit(ph, st, o, max, PH_AH, s * 0.6f);
            p = PH_N; adv = 4;
        } else if (c == 's' && c1 == 'i' && c2 == 'o' && c3 == 'n') {
            o = ph_emit(ph, st, o, max, PH_ZH, s);
            o = ph_emit(ph, st, o, max, PH_AH, s * 0.6f);
            p = PH_N; adv = 4;
        } else if (c == 't' && c1 == 'u' && c2 == 'r' && c3 == 'e') {
            o = ph_emit(ph, st, o, max, PH_CH, s);
            p = PH_ER; adv = 4;
        } else if (c == 't' && c1 == 'c' && c2 == 'h') {
            p = PH_CH; adv = 3;
        } else if (c == 'd' && c1 == 'g' && c2 == 'e') {
            p = PH_JH; adv = 3;
        } else if (c == 'e' && c1 == 'i' && c2 == 'g' && c3 == 'h') {
            p = PH_EY; adv = 4;
        } else if (c == 'i' && c1 == 'g' && c2 == 'h') {
            p = PH_AY; adv = 3;
        } else if ((c == 'a' || c == 'o') && c1 == 'u' && c2 == 'g' && c3 == 'h') {
            p = PH_AO; adv = 4;
        } else if (c == 'c' && c1 == 'k') {
            p = PH_K; adv = 2;
        } else if (c == 's' && c1 == 'h') {
            p = PH_SH; adv = 2;
        } else if (c == 'c' && c1 == 'h') {
            p = PH_CH; adv = 2;
        } else if (c == 't' && c1 == 'h') {
            p = (n <= 4 && c == 't' && i == 0) ? PH_DH : PH_TH;
            adv = 2;
        } else if (c == 'p' && c1 == 'h') {
            p = PH_F; adv = 2;
        } else if (c == 'w' && c1 == 'h') {
            p = PH_W; adv = 2;
        } else if (c == 'n' && c1 == 'g') {
            if (c2 == 'e') {
                o = ph_emit(ph, st, o, max, PH_N, s);
                p = PH_JH; adv = 3;
            } else {
                p = PH_NG; adv = 2;
            }
        } else if (c == 'q' && c1 == 'u') {
            o = ph_emit(ph, st, o, max, PH_K, s);
            p = PH_W; adv = 2;
        } else if (i == 0 && c == 'k' && c1 == 'n') {
            p = PH_N; adv = 2;
        } else if (i == 0 && c == 'w' && c1 == 'r') {
            p = PH_R; adv = 2;
        } else if (c == 'g' && c1 == 'h') {
            adv = 2; /* silent */
        } else if (c == 'e' && c1 == 'e') {
            p = PH_IY; adv = 2;
        } else if (c == 'e' && c1 == 'a' && c2 == 'r') {
            o = ph_emit(ph, st, o, max, PH_IY, s);
            p = PH_R; adv = 3;
        } else if (c == 'e' && c1 == 'a') {
            p = (c2 == 'd' || c2 == 't') ? PH_EH : PH_IY;
            adv = 2;
        } else if (c == 'a' && (c1 == 'i' || c1 == 'y')) {
            p = PH_EY; adv = 2;
        } else if (c == 'o' && c1 == 'a') {
            p = PH_OW; adv = 2;
        } else if (c == 'o' && c1 == 'o') {
            p = PH_UW; adv = 2;
        } else if (c == 'o' && c1 == 'u') {
            p = (i + 2 == n) ? PH_UW : PH_AW; /* you, soup vs. out, house */
            adv = 2;
        } else if (c == 'o' && c1 == 'w') {
            p = PH_OW; adv = 2;
        } else if (c == 'o' && (c1 == 'i' || c1 == 'y')) {
            p = PH_OY; adv = 2;
        } else if (c == 'a' && (c1 == 'u' || c1 == 'w')) {
            p = PH_AO; adv = 2;
        } else if (c == 'e' && c1 == 'i') {
            p = PH_EY; adv = 2;
        } else if (c == 'i' && c1 == 'e') {
            p = PH_IY; adv = 2;
        } else if (c == 'u' && (c1 == 'e' || c1 == 'i')) {
            p = PH_UW; adv = 2;
        } else if (c == 'a' && c1 == 'r') {
            o = ph_emit(ph, st, o, max, PH_AA, s);
            p = PH_R; adv = 2;
        } else if ((c == 'e' || c == 'i' || c == 'u') && c1 == 'r') {
            p = PH_ER; adv = 2;
        } else if (c == 'o' && c1 == 'r') {
            o = ph_emit(ph, st, o, max, PH_AO, s);
            p = PH_R; adv = 2;
        } else if (c == 'e' && i == n - 1 && n > 2) {
            adv = 1; /* silent final e */
        } else if (is_vow(c) && is_cons(c1) && c1 != 'r' && c1 != 'w' && c1 != 'y' && c2 == 'e' &&
                   i + 3 == n) {
            p = long_vowel(c);
            adv = 1;
        } else if (is_vow(c)) {
            p = short_vowel(c);
            adv = 1;
        } else if (c == 'y') {
            if (i == 0) p = PH_Y;
            else if (i == n - 1) p = PH_IY;
            else p = PH_IH;
            adv = 1;
        } else if (c == 'b') {
            p = PH_B;
        } else if (c == 'c') {
            p = (c1 == 'e' || c1 == 'i' || c1 == 'y') ? PH_S : PH_K;
        } else if (c == 'd') {
            p = PH_D;
        } else if (c == 'f') {
            p = PH_F;
        } else if (c == 'g') {
            p = (c1 == 'e' || c1 == 'i' || c1 == 'y') ? PH_JH : PH_G;
        } else if (c == 'h') {
            p = PH_HH;
        } else if (c == 'j') {
            p = PH_JH;
        } else if (c == 'k') {
            p = PH_K;
        } else if (c == 'l') {
            p = PH_L;
        } else if (c == 'm') {
            p = PH_M;
        } else if (c == 'n') {
            p = PH_N;
        } else if (c == 'p') {
            p = PH_P;
        } else if (c == 'q') {
            p = PH_K;
        } else if (c == 'r') {
            p = PH_R;
        } else if (c == 's') {
            p = PH_S;
        } else if (c == 't') {
            p = PH_T;
        } else if (c == 'v') {
            p = PH_V;
        } else if (c == 'w') {
            p = PH_W;
        } else if (c == 'x') {
            o = ph_emit(ph, st, o, max, PH_K, s);
            p = PH_S;
        } else if (c == 'z') {
            p = PH_Z;
        }
        if (p >= 0) {
            if (SM_PH[p].kind == K_VOWEL || SM_PH[p].kind == K_NASAL || SM_PH[p].kind == K_LIQ)
                syl++;
            o = ph_emit(ph, st, o, max, p, s);
        }
        i += adv;
    }
    return o;
}

/* One glyph's English gloss -> the phoneme queue of the current word. */
static void compile_gloss(sm_brain *b, sm_tract *t, uint32_t id, float stress) {
    char text[SM_GLOSS_CAP];
    int i = 0, o = 0, len;
    sm_point pt;
    float th, r;

    if (id > 0 && id < b->meta.lex_count) {
        snprintf(text, sizeof(text), "%s", b->lex[id].gloss);
        pt = b->lex[id].pos;
        th = b->lex[id].phase * 6.2831853f;
        stress *= 0.75f + 0.50f * b->lex[id].energy;
    } else {
        snprintf(text, sizeof(text), "ah");
        sm_point_from_hash(0x5EED5EEDu + id, &pt);
        th = 1.7f;
    }
    r = sm_norm(&pt);
    t->pros_f0 = tract_base_pitch(b, t->artic) * (1.0f + 0.28f * (r - 0.5f)) *
                 (1.0f + 0.05f * sinf(th));
    t->pros_breath = tract01(0.05f + 0.30f * (1.0f - t->artic) + 0.10f * fabsf(sinf(th)) +
                             0.15f * (1.0f - b->meta.harmony));
    t->pros_pace = 1.0f + 0.16f * cosf(th) - 0.10f * t->artic;

    t->n_ph = 0;
    t->ph_at = 0;
    len = (int)strlen(text);
    while (i < len && o < SM_PH_MAX) {
        int start, wlen;
        while (i < len && !((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z')))
            i++;
        start = i;
        while (i < len && ((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z')))
            i++;
        wlen = i - start;
        if (wlen <= 0) continue;
        if (o > 0) o = ph_emit(t->ph, t->ph_stress, o, SM_PH_MAX, PH_SIL, 0.0f);
        o = g2p_word(text + start, wlen, t->ph, t->ph_stress, o, SM_PH_MAX, stress);
    }
    if (o == 0) o = ph_emit(t->ph, t->ph_stress, 0, SM_PH_MAX, PH_AH, stress);
    t->n_ph = (uint16_t)o;
}
/* ------------------------------------------------------------ sequencing */

static const sm_phon *next_vowel(const sm_tract *t) {
    int i;
    for (i = t->ph_at; i < (int)t->n_ph && i < t->ph_at + 8; i++)
        if (SM_PH[t->ph[i]].kind == K_VOWEL) return &SM_PH[t->ph[i]];
    return NULL;
}

/* Phoneme -> muscle targets, with anticipation of the following vowel. */
static void phon_targets(sm_brain *b, sm_tract *t, uint8_t ph, float stress) {
    const sm_phon *P = &SM_PH[ph];
    const sm_phon *N = (P->kind == K_VOWEL) ? NULL : next_vowel(t);
    float art = t->artic, blend = 0.30f + 0.30f * art;
    float f1 = P->f1, f2 = P->f2, f3 = P->f3, f4 = P->f4;
    float prog = t->n_plan ? (float)t->at / (float)t->n_plan : 0.0f;
    float f0;

    if (N) {
        f1 = (1.0f - blend) * P->f1 + blend * N->f1;
        f2 = (1.0f - blend) * P->f2 + blend * N->f2;
        f3 = (1.0f - blend) * P->f3 + blend * N->f3;
        f4 = (1.0f - blend) * P->f4 + blend * N->f4;
    }
    /* The table holds adult loci. A shorter tract rings every formant higher,
     * so one multiplier moves the whole voice from infant to grown-up. */
    t->t_f1 = f1 * t->scale;
    t->t_f2 = f2 * t->scale;
    t->t_f3 = f3 * t->scale;
    t->t_f4 = f4 * t->scale;
    t->g1 = ((P->kind == K_VOWEL) ? P->g1 : f1) * t->scale;
    t->g2 = ((P->kind == K_VOWEL) ? P->g2 : f2) * t->scale;

    /* Its own voice borrows the shape of the human prosody it has heard:
     * a wider heard range widens its emphasis, a quicker cadence tightens its
     * rhythm, and its centre drifts toward the pitch of human speech. */
    {
        float rich = b->audio.prosody_rich;
        float emphasis = 0.24f + 0.12f * rich;
        float centre = 1.0f;
        if (rich > 0.0f && b->audio.general_pitch > 60.0f) {
            float want = b->audio.general_pitch / (t->pros_f0 > 1.0f ? t->pros_f0 : 1.0f);
            if (want < 0.70f) want = 0.70f;
            if (want > 1.40f) want = 1.40f;
            centre = 1.0f + 0.35f * rich * (want - 1.0f);
        }
        f0 = t->pros_f0 * centre * (0.88f + emphasis * stress);
    }
    if (t->question && t->at + 1 >= t->n_plan) f0 *= 1.16f; /* rising question tail */
    else f0 *= 1.0f - 0.10f * prog;                        /* statement falls */
    t->t_f0 = f0;

    t->t_voicing = P->voiced * (0.60f + 0.40f * art);
    t->t_noise = P->noise * (0.28f + 0.72f * art); /* soft consonants in the womb */
    t->t_noise_hz = P->noise_hz;
    t->t_nasal = P->nasal;
    t->t_breath = t->pros_breath;
    t->t_amp = (P->kind == K_VOWEL ? 0.34f : 0.29f) * (0.82f + 0.30f * stress);
    t->kind = P->kind;
    t->voiced_ph = P->voiced > 0.5f ? 1 : 0;
    t->cur_ph = ph;
    /* Segment lengths stay near their human values at every age: a coo is
     * slower through its glides and gaps, not through stretched vowels. */
    t->seg_len = P->dur * (0.94f + 0.06f * art) * t->pros_pace *
                 (0.72f + 0.28f * stress) * (1.0f - 0.06f * b->audio.prosody_rich);
    if (ph == PH_SIL) t->seg_len = t->word_gap; /* silence is the breath between words */
}

static void tract_next(sm_brain *b, sm_tract *t) {
    int guard = 0;
    while (t->ph_at >= t->n_ph && guard++ < 64) {
        uint32_t id;
        float stress;
        if (t->at >= t->n_plan) {
            t->active = 0;
            t->phonating = 0;
            return;
        }
        id = t->plan[t->at];
        stress = t->stress[t->at];
        t->at++;
        t->words++;
        if (id >= b->meta.lex_count) id = 0;
        compile_gloss(b, t, id, stress);
        t->glyphs++;
    }
    if (t->ph_at >= t->n_ph) {
        t->active = 0;
        t->phonating = 0;
        return;
    }
    {
        uint8_t ph = t->ph[t->ph_at];
        float stress = t->ph_stress[t->ph_at];
        t->ph_at++;
        phon_targets(b, t, ph, stress);
        t->phonemes++;
        if (SM_PH[ph].kind == K_VOWEL) t->syllables++;
    }
    t->seg_t = 0.0f;
    t->phonating = 1;
}

/* The phoneme string a reply compiles to, for the UI and for tests. */
int sm_voice_ipa(sm_brain *b, const char *text, char *out, int cap) {
    int ids[64], n, i, k, o = 0;
    uint8_t ph[SM_PH_MAX];
    float st[SM_PH_MAX];
    if (cap <= 0) return 0;
    out[0] = '\0';
    n = (text && text[0]) ? sm_mentalese_encode(b, text, ids, 64) : 0;
    for (i = 0; i < n && o < cap - 8; i++) {
        char gloss[SM_GLOSS_CAP];
        int len, p = 0;
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        snprintf(gloss, sizeof(gloss), "%s", b->lex[ids[i]].gloss);
        len = (int)strlen(gloss);
        while (p < len) {
            int start, wlen, np;
            while (p < len && !((gloss[p] >= 'a' && gloss[p] <= 'z') ||
                                (gloss[p] >= 'A' && gloss[p] <= 'Z')))
                p++;
            start = p;
            while (p < len && ((gloss[p] >= 'a' && gloss[p] <= 'z') ||
                               (gloss[p] >= 'A' && gloss[p] <= 'Z')))
                p++;
            wlen = p - start;
            if (wlen <= 0) continue;
            np = g2p_word(gloss + start, wlen, ph, st, 0, SM_PH_MAX, 1.0f);
            for (k = 0; k < np && o < cap - 8; k++) {
                const char *nm = sm_ph_name(ph[k]);
                int l = (int)strlen(nm);
                if (o && out[o - 1] != ' ') out[o++] = ' ';
                memcpy(out + o, nm, (size_t)l);
                o += l;
                out[o++] = ' ';
            }
        }
    }
    out[o] = '\0';
    return o;
}

void sm_voice_stop(sm_brain *b) {
    float artic = b->tract.artic;
    memset(&b->tract, 0, sizeof(b->tract));
    b->tract.artic = artic;
}

int sm_voice_active(const sm_brain *b) { return b->tract.active ? 1 : 0; }

/* How long the plan will take, measured on a copy of the tract. The server
 * paces speech from this and the tests read it, so the estimate has to be the
 * same arithmetic the sample loop uses. */
static float tract_estimate(sm_brain *b, const sm_tract *src) {
    sm_tract t = *src;
    float total = 0.0f;
    int i, guard = 0;
    t.at = 0;
    t.ph_at = 0;
    t.n_ph = 0;
    t.active = 1;
    t.phonating = 0;
    while (t.at < t.n_plan && guard++ < SM_VOICE_PLAN * 4) {
        int id = (int)t.plan[t.at];
        float stress = t.stress[t.at];
        int p;
        t.at++;
        if (id >= (int)b->meta.lex_count) id = 0;
        compile_gloss(b, &t, (uint32_t)id, stress);
        for (i = 0; i < (int)t.n_ph; i++) {
            phon_targets(b, &t, t.ph[i], t.ph_stress[i]);
            total += t.seg_len + 0.008f + 0.012f * (1.0f - t.artic);
        }
        p = (t.at > 0 && t.at <= SM_VOICE_PLAN) ? (int)t.punct[t.at - 1] : 0;
        if (p > 1) total += 0.280f + 0.070f * (1.0f - t.artic);
        else if (p == 1) total += t.clause_gap;
        else total += t.word_gap;
    }
    return total;
}

/* Which words end a clause. Punctuation never reaches the phoneme pass, so it
 * is read here, once, into a pause level per plan glyph. */
static int tract_punctuation(const char *text, uint8_t *punct, int cap) {
    int i = 0, k = 0, n = (int)strlen(text);
    while (i < n && k < cap) {
        char c;
        while (i < n && !((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z')))
            i++;
        if (i >= n) break;
        while (i < n && ((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z')))
            i++;
        while (i < n && (text[i] == ' ' || text[i] == '\t')) i++;
        c = i < n ? text[i] : '\0';
        if (c == ',' || c == ';' || c == ':') punct[k] = 1;
        else if (c == '.' || c == '!' || c == '?') punct[k] = 2;
        k++;
    }
    return k;
}

int sm_voice_begin(sm_brain *b, const char *text) {
    sm_tract *t = &b->tract;
    int ids[64], n = 0, i, o = 0;
    float artic = sm_tract_articulation(b);

    memset(t, 0, sizeof(*t));
    t->artic = artic;
    t->rng = b->meta.rng ^ ((uint64_t)sm_hash64(text, strlen(text)) << 1);
    t->question = (text && strchr(text, '?')) ? 1 : 0;
    if (text && text[0]) n = sm_mentalese_encode(b, text, ids, 64);
    if (n <= 0) {
        for (i = 0; i < (int)b->n_focus && o < 8; i++) ids[o++] = (int)b->focus[i];
        if (o == 0 && b->meta.lex_count > 1) ids[o++] = 1;
        n = o;
        o = 0;
    }
    for (i = 0; i < n && o < SM_VOICE_PLAN; i++) {
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        t->plan[o] = (uint32_t)ids[i];
        t->stress[o] = 1.0f;
        o++;
    }
    if (o == 0) return 0;
    t->n_plan = (uint16_t)o;
    /* The body sets the voice: tract length, chest and pacing all follow it. */
    t->scale = sm_tract_scale(b);
    t->chest_hz = 150.0f * t->scale;
    t->chest_gain = tract01(0.30f - 0.22f * ((t->scale - 1.0f) / 0.35f));
    if (t->chest_gain < 0.05f) t->chest_gain = 0.05f;
    t->word_gap = 0.090f + 0.035f * (1.0f - artic);   /* 90..125 ms between words */
    t->clause_gap = 0.250f + 0.100f * (1.0f - artic); /* 250..350 ms at a comma */
    if (text && text[0]) {
        int pw = tract_punctuation(text, t->punct, SM_VOICE_PLAN);
        if (pw != (int)t->n_plan) memset(t->punct, 0, sizeof(t->punct));
    }
    t->active = 1;
    t->phonating = 0;
    t->gap_len = 0.03f;
    t->f0 = tract_base_pitch(b, artic);
    t->f1 = 500.0f;
    t->f2 = 1500.0f;
    t->f3 = 2500.0f;
    t->f4 = 3400.0f;
    t->breath = 0.2f;
    t->amp = 0.3f;
    t->voicing = 1.0f;
    t->last_yield_at = -10.0f;
    t->plan_ms = tract_estimate(b, t) * 1000.0f; /* seconds -> ms for the UI */
    tract_next(b, t);
    return (int)t->n_plan;
}

/* One 40 ms frame of continuous articulation. */
int sm_voice_frame(sm_brain *b, int16_t *out, int max_samples, int *rate) {
    sm_tract *t = &b->tract;
    const float dt = 1.0f / (float)SM_VOICE_RATE_HZ;
    float gtau = 0.030f - 0.018f * t->artic; /* formant glide 30 -> 12 ms */
    float glide = 1.0f - expf(-dt / gtau);
    float vtau = 0.012f - 0.005f * t->artic;
    float vglide = 1.0f - expf(-dt / vtau);
    float gain = sm_voice_gain(b);
    int n = SM_VOICE_FRAME_SAMPLES, i;

    if (rate) *rate = SM_VOICE_RATE_HZ;
    if (n > max_samples) n = max_samples;
    if (n <= 0) return 0;
    if (!t->active) {
        for (i = 0; i < n; i++) out[i] = 0;
        return 0;
    }
    for (i = 0; i < n; i++) {
        float env = 1.0f, u, voic, nz, amp, src, exc, v, vib, jit, shim, f1t, f2t, band, nzr;
        t->spoken += dt; /* the clock runs through pauses as well as phonemes */
        if (t->yield > 0.0f) {
            t->yield -= dt;
            t->clock += dt;
            out[i] = (int16_t)(tract_noise(&t->rng) * 0.008f * 32767.0f);
            continue;
        }
        if (!t->phonating) {
            t->gap_t += dt;
            if (t->gap_t >= t->gap_len) tract_next(b, t);
            if (!t->phonating) {
                out[i] = (int16_t)(tract_noise(&t->rng) * 0.004f * 32767.0f);
                continue;
            }
        }
        t->seg_t += dt;
        if (t->seg_t >= t->seg_len) {
            t->phonating = 0;
            t->gap_t = 0.0f;
            if (t->ph_at >= t->n_ph) {
                /* The word is over. Breathe between words, rest at punctuation. */
                int p = (t->at > 0 && t->at <= SM_VOICE_PLAN) ? (int)t->punct[t->at - 1] : 0;
                if (p > 1) {
                    t->gap_len = 0.280f + 0.070f * (1.0f - t->artic);
                    t->clause_gaps++;
                } else if (p == 1) {
                    t->gap_len = t->clause_gap;
                    t->clause_gaps++;
                } else {
                    t->gap_len = t->word_gap;
                    t->word_gaps++;
                }
            } else {
                t->gap_len = 0.008f + 0.012f * (1.0f - t->artic);
            }
            out[i] = (int16_t)(tract_noise(&t->rng) * 0.004f * 32767.0f);
            continue;
        }
        u = t->seg_t / t->seg_len;

        /* coarticulation: formants and voicing glide, they never step */
        f1t = t->t_f1 + (t->g1 - t->t_f1) * u;
        f2t = t->t_f2 + (t->g2 - t->t_f2) * u;
        t->f0 += (t->t_f0 - t->f0) * glide;
        t->f1 += (f1t - t->f1) * glide;
        t->f2 += (f2t - t->f2) * glide;
        t->f3 += (t->t_f3 - t->f3) * glide;
        t->f4 += (t->t_f4 - t->f4) * glide;
        t->voicing += (t->t_voicing - t->voicing) * vglide;
        t->noise += (t->t_noise - t->noise) * vglide;
        t->noise_hz += (t->t_noise_hz - t->noise_hz) * vglide;
        t->breath += (t->t_breath - t->breath) * glide;
        t->nasal += (t->t_nasal - t->nasal) * glide;
        t->amp += (t->t_amp - t->amp) * glide;

        voic = t->voicing;
        nz = t->noise;
        amp = t->amp;
        if (t->kind == K_STOP) {
            /* A mature tract closes completely and releases sharply. A cooing
             * one leaks a voiced murmur through the closure and bursts softly. */
            float leak = 0.04f + 0.16f * (1.0f - t->artic);
            if (u < 0.40f) { /* closure */
                voic *= t->voiced_ph ? (0.30f + 0.25f * (1.0f - t->artic)) : 0.0f;
                voic += leak * 0.6f; /* an infant hums through its closures */
                nz = 0.0f;
                amp *= 0.55f;
            } else if (u < 0.58f) { /* release burst */
                voic *= t->voiced_ph ? 0.40f : leak * 2.0f;
                amp *= 1.0f + 0.30f * t->artic;
            } else { /* aspiration into the vowel */
                float r = (u - 0.58f) / 0.42f;
                voic *= 1.0f - 0.5f * r;
                nz *= 0.55f * (1.0f - r);
            }
        } else if (t->kind == K_FRIC) {
            env = u < 0.15f ? u / 0.15f : (u > 0.85f ? (1.0f - u) / 0.15f : 1.0f);
            voic *= 0.85f;
        } else if (t->kind == K_SIL) {
            voic = 0.0f;
            nz = 0.0f;
            amp = 0.0f;
        } else {
            env = u < 0.12f ? u / 0.12f : (u > 0.84f ? (1.0f - u) / 0.16f : 1.0f);
        }
        if (env < 0.0f) env = 0.0f;

        t->clock += dt;
        vib = 1.0f + (0.020f - 0.010f * t->artic) *
                         sinf(6.2831853f * (4.6f + 1.4f * t->artic) * t->clock);
        jit = 1.0f + (0.010f - 0.007f * t->artic) * tract_noise(&t->rng);
        shim = 1.0f + (0.08f - 0.05f * t->artic) * tract_noise(&t->rng);
        t->phase += t->f0 * vib * jit * dt;
        if (t->phase >= 1.0f) t->phase -= floorf(t->phase);
        src = lf_source(t->phase);
        /* lip radiation: mild pre-emphasis lifts F2-F4 back into hearing */
        exc = src - 0.55f * t->src_prev;
        t->src_prev = src;
        src = exc;

        nzr = tract_noise(&t->rng);
        band = resonator(nzr, &t->y1[5], &t->y2[5], t->noise_hz,
                         800.0f + 700.0f * (1.0f - t->artic), SM_VOICE_RATE_HZ);
        exc = (src * voic + band * nz * 1.6f + nzr * t->breath * 0.25f) * 0.02f;

        /* A cascade, not a parallel bank: each formant is a pole in series, so
         * F2 keeps its own peak instead of being buried under F1's. */
        v = resonator(exc, &t->y1[0], &t->y2[0], t->f1,
                      90.0f - 40.0f * t->artic, SM_VOICE_RATE_HZ);
        v = resonator(v, &t->y1[1], &t->y2[1], t->f2,
                      130.0f - 60.0f * t->artic, SM_VOICE_RATE_HZ);
        v = resonator(v, &t->y1[2], &t->y2[2], t->f3,
                      220.0f - 100.0f * t->artic, SM_VOICE_RATE_HZ);
        v = resonator(v, &t->y1[3], &t->y2[3], t->f4,
                      300.0f - 120.0f * t->artic, SM_VOICE_RATE_HZ);
        v += resonator(exc, &t->y1[4], &t->y2[4], 260.0f, 200.0f, SM_VOICE_RATE_HZ) *
             t->nasal * 0.35f;
        /* Subglottal chest: the body under the voice. A grown chest rings;
         * an infant's hardly does. */
        v += resonator(exc, &t->y1[6], &t->y2[6], t->chest_hz, 110.0f, SM_VOICE_RATE_HZ) *
             t->chest_gain;
        v *= 0.70f;
        v = v / (1.0f + fabsf(v));
        v *= env * amp * shim * gain;
        out[i] = (int16_t)(v * 32767.0f);
    }
    t->frames++;
    return n;
}

/* Full duplex: yield, absorb the heard glyph and weave it into what is left. */
void sm_voice_interject(sm_brain *b, const uint32_t *ids, int n, float emphasis) {
    sm_tract *t = &b->tract;
    int i, room;
    if (!t->active || !ids || n <= 0) return;
    t->yield = 0.15f + 0.05f * (float)n;
    t->yields++;
    room = SM_VOICE_PLAN - (int)t->at;
    if (n > room) n = room;
    if (n <= 0) return;
    memmove(&t->plan[t->at + n], &t->plan[t->at],
            (size_t)(t->n_plan - t->at) * sizeof(uint32_t));
    memmove(&t->stress[t->at + n], &t->stress[t->at],
            (size_t)(t->n_plan - t->at) * sizeof(float));
    for (i = 0; i < n; i++) {
        uint32_t id = ids[i];
        if (id >= b->meta.lex_count) id = 0;
        t->plan[t->at + i] = id;
        t->stress[t->at + i] = 0.90f + 0.50f * tract01(emphasis);
        if (id > 0) {
            int d;
            for (d = 0; d < SM_DIM; d++)
                b->pattern[d] = 0.85f * b->pattern[d] + 0.15f * b->lex[id].pos.p[d];
            if (b->n_focus < 8) b->focus[b->n_focus++] = id;
            else {
                memmove(b->focus, b->focus + 1, 7 * sizeof(uint32_t));
                b->focus[7] = id;
            }
        }
    }
    t->n_plan = (uint16_t)(t->n_plan + n);
    t->interjects++;
}

/* Batch wrapper: the same tract, drained into one buffer. */
int sm_audio_synthesize(sm_brain *b, const char *text, int16_t *out, int max_samples, int *rate) {
    int o = 0, n, r = SM_VOICE_RATE_HZ;
    if (rate) *rate = SM_VOICE_RATE_HZ;
    if (max_samples <= 0) return 0;
    if (sm_voice_begin(b, text) <= 0) return 0;
    while (o < max_samples && sm_voice_active(b)) {
        n = sm_voice_frame(b, out + o, max_samples - o, &r);
        if (n <= 0) break;
        o += n;
    }
    sm_voice_stop(b);
    return o;
}
