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
static void coin_acoustic(sm_brain *b, const char *prosody) {
    char gloss[SM_GLOSS_CAP];
    int i;
    snprintf(gloss, sizeof(gloss), "sound %s voice", prosody);
    for (i = 1; i < (int)b->meta.lex_count; i++) {
        if (b->lex[i].alive && !strcmp(b->lex[i].gloss, gloss)) {
            snprintf(b->audio.glyph, sizeof(b->audio.glyph), "%s", b->lex[i].glyph);
            return;
        }
    }
    if (b->audio.coins >= 64) return;
    if (sm_lex_coin(b, gloss, 0, NULL, 0) > 0) {
        b->audio.coins++;
        snprintf(b->audio.glyph, sizeof(b->audio.glyph), "%s",
                 b->lex[b->meta.lex_count - 1].glyph);
    }
}

void sm_audio_set_voiceprint(sm_brain *b, uint64_t fp) {
    b->audio.voiceprint = fp;
}

uint64_t sm_audio_timbre(const sm_brain *b) {
    return b->audio.timbre;
}

void sm_audio_ingest(sm_brain *b, const int16_t *pcm, int n, int rate) {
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

    if (!a->voiced) {
        a->energy_ema = 0.85f * a->energy_ema + 0.15f * rms;
        a->heard = 0;
        a->bystander = 0;
        a->speaker_changes = 0;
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

    a->timbre = timbre_hash(a->band);
    if (a->last_timbre && cos_sim(a->band, a->last_band, SM_AUDIO_BANDS) < 0.80f)
        a->speaker_changes++; /* a different timbre took over the frame */
    memcpy(a->last_band, a->band, sizeof(a->band));
    a->last_timbre = a->timbre;

    if (a->profile_norm <= 0.0f) {
        /* First clear voice becomes the companion's timbre fingerprint. */
        for (i = 0; i < SM_AUDIO_BANDS; i++) a->profile[i] = a->band[i];
        a->profile_norm = 1.0f;
        a->learned = 1;
        a->match = 1.0f;
        a->voiceprint = a->timbre;
    } else {
        sim = cos_sim(a->band, a->profile, SM_AUDIO_BANDS);
        a->match = sim;
        if (sim > 0.94f) {
            for (i = 0; i < SM_AUDIO_BANDS; i++)
                a->profile[i] = 0.985f * a->profile[i] + 0.015f * a->band[i];
            if (a->speaker_changes) a->speaker_changes--; /* the companion is back */
        }
    }

    continuity = a->match > 0.55f ? 1.0f : 0.0f;
    a->attention = 0.55f * a->match + 0.25f * call_tone + 0.20f * continuity;
    if (a->attention > 1.0f) a->attention = 1.0f;
    a->bystander = (a->speaker_changes >= 2 && a->match < 0.55f) ? 1 : 0;
    a->heard = (a->attention >= 0.5f && !a->bystander) ? 1 : 0;
    if (a->heard) {
        a->spikes++;
        classify_prosody(a);
        coin_acoustic(b, a->prosody);
        b->meta.curiosity += 0.004f;
        if (b->meta.curiosity > 1.0f) b->meta.curiosity = 1.0f;
        sm_grow_params(b, 8192);
    }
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

/* Speak `text` as the seed's own voice: age sets the register, mood bends the
 * contour, harmony decides how warm and breathy it sounds. */
int sm_audio_synthesize(sm_brain *b, const char *text, int16_t *out, int max_samples, int *rate) {
    static const float base_pitch[4] = {380.0f, 310.0f, 255.0f, 200.0f};
    const char *p = text;
    int age = sm_speech_age(b);
    int mood = (int)b->meta.mood_id;
    float f0 = base_pitch[age < 0 ? 0 : age > 3 ? 3 : age];
    float amp = 0.26f, warmth = b->meta.harmony;
    float a1 = 0.0f, a2 = 0.0f, b1 = 0.0f, b2 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    float phase = 0.0f;
    uint64_t rng = b->meta.rng ^ (uint64_t)sm_hash64(text, strlen(text));
    int o = 0;

    if (rate) *rate = SM_VOICE_RATE;
    if (mood == SM_MOOD_PLAYFUL) f0 *= 1.10f;
    else if (mood == SM_MOOD_FRANK) f0 *= 0.94f;
    else if (mood == SM_MOOD_REFLECTIVE) f0 *= 0.97f;
    if (b->meta.energy < 0.35f) amp *= 0.8f;

    while (*p && o < max_samples) {
        char word[48];
        int wn = 0, syl, k;
        int pause = 0;
        while (*p == ' ') p++;
        while (*p && *p != ' ' && wn < 47) {
            char c = *p;
            if (c == '.' || c == '?' || c == '!' || c == ',' || c == ';' || c == ':') pause = 1;
            word[wn++] = c;
            p++;
        }
        word[wn] = '\0';
        if (wn == 0) break;

        syl = 1;
        for (k = 0; k < wn; k++) {
            char c = (char)(word[k] | 0x20);
            if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {
                if (k == 0 || !(word[k - 1] == 'a' || word[k - 1] == 'e' || word[k - 1] == 'i' ||
                                word[k - 1] == 'o' || word[k - 1] == 'u'))
                    syl++;
            }
        }
        if (syl > 4) syl = 4;

        for (k = 0; k < syl && o < max_samples; k++) {
            uint64_t h = sm_hash64(word, (size_t)wn) ^ (uint64_t)(k * 0x9E3779B1u) ^ (rng & 0xFFFFu);
            float f1, f2, f3, dur_s, len, target;
            int i, nsamp;
            vowel_formants(h, &f1, &f2, &f3);
            dur_s = (age == 0 ? 0.155f : age == 1 ? 0.135f : age == 2 ? 0.115f : 0.100f);
            if (mood == SM_MOOD_FOCUSED) dur_s *= 0.94f;
            len = dur_s * (0.85f + 0.3f * (float)((h >> 20) & 255u) / 255.0f);
            nsamp = (int)(len * (float)SM_VOICE_RATE);
            if (nsamp < 8) nsamp = 8;
            target = f0 * (1.0f + 0.07f * (k == 0 ? 1.0f : 0.0f) - 0.05f * (float)k);
            if (mood == SM_MOOD_PLAYFUL) target *= 1.0f + 0.04f * (float)k;
            for (i = 0; i < nsamp && o < max_samples; i++) {
                float t = (float)i / (float)nsamp;
                float env = t < 0.12f ? t / 0.12f : (t > 0.75f ? (1.0f - t) / 0.25f : 1.0f);
                float local = target * (1.0f - 0.06f * t);
                float src, v, breath;
                phase += local / (float)SM_VOICE_RATE;
                if (phase >= 1.0f) phase -= 1.0f;
                src = 2.0f * phase - 1.0f;
                if (age == 0) {
                    rng = rng * 6364136223846793005ull + 1ull;
                    breath = ((float)((rng >> 33) & 0xFFFFu) / 32768.0f - 1.0f) * 0.10f;
                } else {
                    breath = 0.0f;
                }
                v = resonator(src * 0.6f + breath, &a1, &a2, f1, 80.0f, SM_VOICE_RATE);
                v += resonator(src * 0.35f, &b1, &b2, f2, 110.0f, SM_VOICE_RATE) *
                     (0.55f + 0.35f * warmth);
                v += resonator(src * 0.18f, &c1, &c2, f3, 160.0f, SM_VOICE_RATE) * 0.22f;
                v = v / (1.0f + fabsf(v));
                out[o++] = (int16_t)(v * env * amp * 32767.0f);
            }
        }
        /* Breath pauses: short between words, longer at punctuation. */
        {
            int gap = pause ? (int)(0.13f * SM_VOICE_RATE) : (int)(0.028f * SM_VOICE_RATE);
            int i;
            for (i = 0; i < gap && o < max_samples; i++) out[o++] = 0;
        }
    }
    return o;
}
