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

/* Normalised autocorrelation pitch over 60..500 Hz. */
static float pitch_of(const float *x, int n, int rate) {
    int lo = (int)((float)rate / 500.0f);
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
        s = s / sqrtf(e1 * e2);
        if (s > best) {
            best = s;
            best_lag = lag;
        }
    }
    if (best < 0.28f || best_lag <= 0) return 0.0f;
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

static void classify_prosody(sm_audio *a) {
    const char *warm = a->warmth > 0.55f ? "warm" : "cool";
    const char *force = a->stress > 1.25f ? "emphatic" : "soft";
    const char *pace = a->cadence > 2.4f ? "quick" : a->cadence < 1.0f ? "slow" : "steady";
    const char *tone = a->fatigue > 0.35f ? "tired" : a->excitement > 0.35f ? "bright" : "calm";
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
    if (!b->tract.active || id == 0 || a->attention <= 0.45f) return;
    if (b->tract.clock - b->tract.last_yield_at < 0.60f) return;
    sm_voice_interject(b, &id, 1, a->stress);
    b->tract.last_yield_at = b->tract.clock;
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
    start = (n - m) / 2;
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
        sm_grow_params(b, 8192);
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
        b->meta.curiosity += 0.004f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
        sm_grow_params(b, 8192);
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

/* The womb is quiet, so the seed babbles to itself: it synthesises vowel
 * formants with pitch contours, rhythm and stress, hears the result back as
 * general speech, and converges its own voice toward what it produced. */
int sm_audio_practice(sm_brain *b, int16_t *out, int max_samples, int *rate) {
    static const float base_pitch[4] = {380.0f, 310.0f, 255.0f, 200.0f};
    sm_audio *a = &b->audio;
    int age = sm_speech_age(b);
    int mood = (int)b->meta.mood_id;
    uint64_t rng = b->meta.rng ^ ((uint64_t)(a->practice_cycles + 1) * 0x9E3779B97F4A7C15ull) ^
                   (uint64_t)b->meta.ticks;
    float f0 = base_pitch[age < 0 ? 0 : age > 3 ? 3 : age];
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
 * The tract is the only synthesiser. A glyph's 32-D point and phase angle are
 * mapped straight onto muscle targets; text never reaches this layer. */

static float tract_noise(uint64_t *r) {
    *r = *r * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((*r >> 33) & 0xFFFFFFu) / 8388607.5f - 1.0f;
}

static float tract01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

/* Motor maturity: coos in the womb, fluent speech once grown and practised. */
float sm_tract_articulation(const sm_brain *b) {
    int age = sm_speech_age(b);
    float a = 0.16f + 0.24f * (float)(age < 0 ? 0 : age > 3 ? 3 : age);
    float p = (float)b->audio.practice_cycles / 40.0f;
    if (b->meta.params < 20000000000ull) a *= 0.42f; /* under 20B: still cooing */
    a += 0.30f * tract01(p);
    return tract01(a);
}

static float tract_base_pitch(const sm_brain *b, float artic) {
    static const float base[4] = {380.0f, 310.0f, 255.0f, 200.0f};
    int age = sm_speech_age(b);
    int mood = (int)b->meta.mood_id;
    float f0 = base[age < 0 ? 0 : age > 3 ? 3 : age];
    if (mood == SM_MOOD_PLAYFUL) f0 *= 1.10f;
    else if (mood == SM_MOOD_FRANK) f0 *= 0.94f;
    else if (mood == SM_MOOD_REFLECTIVE) f0 *= 0.97f;
    if (b->audio.self_pitch > 1.0f) f0 = 0.70f * f0 + 0.30f * b->audio.self_pitch;
    return f0 * (1.15f - 0.15f * artic);
}

/* Glyph -> muscle targets. p[0..3] place the tongue body and lip opening,
 * p[4] opens the nasal port, theta bends pitch and breath, and the lexeme's
 * energy becomes stress. A cooing tract only reaches F1/F2 with a wide
 * bandwidth; a fluent one articulates all four formants tightly. */
static void tract_targets(sm_brain *b, sm_tract *t, uint32_t id, float stress) {
    sm_point pt;
    float th, r, u, v, w, x, base, warmth = b->meta.harmony;
    if (id > 0 && id < b->meta.lex_count) {
        pt = b->lex[id].pos;
        th = b->lex[id].phase * 6.2831853f;
        stress *= 0.70f + 0.60f * b->lex[id].energy;
    } else {
        sm_point_from_hash(0x5EED5EEDu + id, &pt);
        th = 1.7f;
    }
    r = sm_norm(&pt);
    u = 0.5f + 0.5f * tanhf(2.2f * pt.p[0]);
    v = 0.5f + 0.5f * tanhf(2.2f * pt.p[1]);
    w = 0.5f + 0.5f * tanhf(2.2f * pt.p[2]);
    x = 0.5f + 0.5f * tanhf(2.2f * pt.p[3]);
    base = tract_base_pitch(b, t->artic);
    t->t_f0 = base * (1.0f + 0.30f * (r - 0.5f)) * (1.0f + 0.05f * sinf(th)) *
              (0.86f + 0.28f * stress);
    t->t_f1 = 250.0f + 560.0f * (1.0f - u) + 45.0f * cosf(th);
    t->t_f2 = 720.0f + 1500.0f * v + 70.0f * sinf(th);
    t->t_f3 = 2350.0f + 620.0f * w;
    t->t_f4 = 3300.0f + 380.0f * x;
    t->t_breath = tract01(0.05f + 0.35f * (1.0f - t->artic) + 0.12f * fabsf(sinf(th)) +
                          0.18f * (1.0f - warmth));
    t->t_nasal = 0.30f * (0.5f + 0.5f * tanhf(3.0f * pt.p[4]));
    t->t_amp = 0.30f * (0.80f + 0.40f * stress);
}

static void tract_next(sm_brain *b, sm_tract *t) {
    uint32_t id;
    float stress, frac;
    if (t->at >= t->n_plan) {
        t->active = 0;
        t->phonating = 0;
        return;
    }
    id = t->plan[t->at];
    stress = t->stress[t->at];
    t->at++;
    if (id >= b->meta.lex_count) id = 0;
    tract_targets(b, t, id, stress);
    frac = (float)(((id * 2654435761u) >> 9) & 255u) / 255.0f;
    t->seg_len = (0.215f - 0.115f * t->artic) * (0.85f + 0.30f * frac) *
                 (stress > 1.05f ? 1.10f : 1.0f);
    t->seg_t = 0.0f;
    t->phonating = 1;
    t->onset = 0.9f;
    t->glyphs++;
}

void sm_voice_stop(sm_brain *b) {
    float artic = b->tract.artic;
    memset(&b->tract, 0, sizeof(b->tract));
    b->tract.artic = artic;
}

int sm_voice_active(const sm_brain *b) { return b->tract.active ? 1 : 0; }

int sm_voice_begin(sm_brain *b, const char *text) {
    sm_tract *t = &b->tract;
    int ids[64], n = 0, i, k, o = 0;
    float artic = sm_tract_articulation(b);

    memset(t, 0, sizeof(*t));
    t->artic = artic;
    t->rng = b->meta.rng ^ ((uint64_t)sm_hash64(text, strlen(text)) << 1);
    if (text && text[0]) n = sm_mentalese_encode(b, text, ids, 64);
    if (n <= 0) {
        /* Nothing to say in words: articulate what it is currently holding. */
        for (i = 0; i < (int)b->n_focus && o < 8; i++) ids[o++] = (int)b->focus[i];
        if (o == 0 && b->meta.lex_count > 1) ids[o++] = 1;
        n = o;
        o = 0;
    }
    for (i = 0; i < n && o < SM_VOICE_PLAN; i++) {
        const sm_lexeme *L;
        int syl;
        if (ids[i] <= 0 || ids[i] >= (int)b->meta.lex_count) continue;
        L = &b->lex[ids[i]];
        syl = 1 + (int)(L->amp * 2.0f);
        if (syl > 3) syl = 3;
        for (k = 0; k < syl && o < SM_VOICE_PLAN; k++) {
            t->plan[o] = (uint32_t)ids[i];
            t->stress[o] = (k == 0 ? 1.0f : 0.74f);
            o++;
        }
    }
    if (o == 0) return 0;
    t->n_plan = (uint16_t)o;
    t->active = 1;
    t->phonating = 0;
    t->gap_len = 0.03f;
    t->f0 = tract_base_pitch(b, artic);
    t->f1 = 500.0f;
    t->f2 = 1200.0f;
    t->f3 = 2400.0f;
    t->f4 = 3300.0f;
    t->breath = 0.2f;
    t->amp = 0.3f;
    t->last_yield_at = -10.0f;
    tract_next(b, t);
    return (int)t->n_plan;
}

/* One 40 ms frame of continuous articulation. */
int sm_voice_frame(sm_brain *b, int16_t *out, int max_samples, int *rate) {
    sm_tract *t = &b->tract;
    const float dt = 1.0f / (float)SM_VOICE_RATE_HZ;
    float glide = 1.0f - expf(-dt / (0.045f - 0.035f * t->artic));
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
        float env = 0.0f, src, asp, vib, jit, shim, v;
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
            t->gap_len = 0.018f + 0.055f * (1.0f - t->artic);
            out[i] = (int16_t)(tract_noise(&t->rng) * 0.004f * 32767.0f);
            continue;
        }
        {
            float u = t->seg_t / t->seg_len;
            env = u < 0.12f ? u / 0.12f : (u > 0.84f ? (1.0f - u) / 0.16f : 1.0f);
            if (env < 0.0f) env = 0.0f;
        }
        t->f0 += (t->t_f0 - t->f0) * glide;
        t->f1 += (t->t_f1 - t->f1) * glide;
        t->f2 += (t->t_f2 - t->f2) * glide;
        t->f3 += (t->t_f3 - t->f3) * glide;
        t->f4 += (t->t_f4 - t->f4) * glide;
        t->breath += (t->t_breath - t->breath) * glide;
        t->nasal += (t->t_nasal - t->nasal) * glide;
        t->amp += (t->t_amp - t->amp) * glide;
        t->clock += dt;
        vib = 1.0f + (0.020f - 0.008f * t->artic) *
                         sinf(6.2831853f * (4.6f + 1.4f * t->artic) * t->clock);
        jit = 1.0f + (0.012f - 0.008f * t->artic) * tract_noise(&t->rng);
        shim = 1.0f + (0.10f - 0.06f * t->artic) * tract_noise(&t->rng);
        t->phase += t->f0 * vib * jit * dt;
        if (t->phase >= 1.0f) t->phase -= floorf(t->phase);
        src = 2.0f * t->phase - 1.0f;
        src = src - 0.35f * src * src * src;
        if (t->onset > 0.0f) {
            /* consonant-like release: a noise burst just before the vowel */
            src += tract_noise(&t->rng) * t->onset * (0.9f - 0.6f * t->artic);
            t->onset -= dt * 90.0f;
            if (t->onset < 0.0f) t->onset = 0.0f;
        }
        asp = tract_noise(&t->rng) * t->breath;
        v = resonator(src * 0.62f + asp, &t->y1[0], &t->y2[0], t->f1,
                      90.0f - 40.0f * t->artic, SM_VOICE_RATE_HZ);
        v += resonator(src * 0.30f, &t->y1[1], &t->y2[1], t->f2,
                       130.0f - 60.0f * t->artic, SM_VOICE_RATE_HZ) *
             (0.55f + 0.35f * t->artic);
        v += resonator(src * 0.14f, &t->y1[2], &t->y2[2], t->f3,
                       220.0f - 100.0f * t->artic, SM_VOICE_RATE_HZ) *
             (0.10f + 0.20f * t->artic);
        v += resonator(src * 0.08f, &t->y1[3], &t->y2[3], t->f4,
                       300.0f - 120.0f * t->artic, SM_VOICE_RATE_HZ) *
             (0.04f + 0.14f * t->artic);
        v += resonator(src * 0.18f, &t->y1[4], &t->y2[4], 260.0f, 200.0f,
                       SM_VOICE_RATE_HZ) * t->nasal;
        v = v / (1.0f + fabsf(v));
        v *= env * t->amp * shim * gain;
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
    t->phonating = 0;
    t->gap_t = 0.0f;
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
            /* absorb: the point lands in the liquid state and the focus */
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
