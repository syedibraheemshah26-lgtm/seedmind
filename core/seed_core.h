/* SeedMind — fused 10-pillar developmental seed brain.
 *
 * Core types: 32-D Poincare-ball hyperbolics, complex phase waves, liquid ODE
 * neurons with event-driven spikes, 8-branch tensor superposition, active
 * inference attractors, causal micro-rules, ontogenetic growth.
 *
 * Everything lives in a memory-mapped arena so the resident set stays tiny.
 */
#ifndef SEED_CORE_H
#define SEED_CORE_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include "seed_fold.h"
#include <stdio.h>
#include <string.h>

#define SM_DIM 32
#define SM_BRANCHES 8      /* default superposition width */
#define SM_MAX_BRANCHES 64 /* widest the RAM budget may open it */
#define SM_VALUES 5
enum { SM_VALUE_CURIOSITY = 0, SM_VALUE_HONESTY, SM_VALUE_EMPATHY, SM_VALUE_CREATIVITY,
       SM_VALUE_NONHARM };
/* Capacities are hardware bounds, not learning limits: the arena must fit in
 * RAM, so when a table fills the least-used entry is recycled rather than the
 * seed being forbidden to learn (see sm_lex_recycle / sm_rule_evict). */
#define SM_MAX_LEXICON 98304
#define SM_MAX_NEURONS 8192
#define SM_MAX_SYNAPSES 262144
#define SM_MAX_EPISODES 16384
#define SM_MAX_RULES 65536
#define SM_MAX_PHRASES 65536
#define SM_BIND_MAX 192u
#define SM_BIND_STRONG_F 0.60f  /* an edge this strong primes its word alone */         /* cross-modal binding edges */
#define SM_WM_SLOTS 7u           /* working-memory ring: the inner monologue */
#define SM_INTENTIONS 16u        /* prospective curiosity intentions */
#define SM_PHRASE_INDEX 131072u  /* power of two, 2x the table: ~50% load */
#define SM_PAIR_INDEX 262144u    /* two pair keys per phrase, same load */
#define SM_LEX_INDEX 262144u     /* lexicon hash, ~2.6x the table */
#define SM_MAX_TRACE_IDS 64
#define SM_GLYPH_CAP 24
#define SM_GLOSS_CAP 96
#define SM_REPLY_CAP 2400
#define SM_HISTORY 8
#define SM_ARENA_MAX (64u * 1024u * 1024u)

#define SM_MAGIC 0x53454544u /* "SEED" */
/* v20 grew the visual region grid from 16 cells to 16x12, v21 to 256x192.
 * v22 moves the live eye out of the arena: the retina is heap-allocated at
 * whatever the seed has grown into, and only a bounded 256x192 impression of
 * what it saw is kept in the arena. Nothing before the appended sm_retina
 * block moved, so a v21 brain keeps every offset and is lifted in place. */
#define SM_VERSION 22u

/* Milestones that leave a debt behind: crossing one asks for a consolidation,
 * it is not a badge. The bits live in sm_meta.flags, which nothing else uses,
 * so the arena layout (and every seed already on disk) stays valid. */
#define SM_DEBT_MILESTONE_MASK 0x1Fu
#define SM_DEBT_ABSORBED_MASK (0x1Fu << 8)
#define SM_DEBT_ACK_SHIFT 8u
#define SM_DEBT_MILESTONES 5u

/* Four stages: protected womb, early childhood, the self-directed academy,
 * and graduation. Thresholds are x (womb exit), y (academy entry) and xy
 * (graduation); each is owned by the server and pushed in `config`. */
enum {
    SM_STAGE_WOMB = 0,
    SM_STAGE_CHILD = 1,
    SM_STAGE_ACADEMY = 2,
    SM_STAGE_GRADUATED = 3
};

/* Cognitive milestones are absolute parameter counts, so stretching the
 * user's thresholds never delays the cortex or fluent speech. */
/* The cortex is awake from the first word. There is no size at which a mind
 * becomes allowed to organise what it has already read. */
#define SM_CORTEX_AWAKE_PARAMS 0ull

/* Elastic workspace. The floor keeps the engine usable on a weak laptop; the
 * ceiling is whatever RAM the host has, so extra memory buys speed and depth
 * rather than being boxed in by a constant. */
#define SM_RAM_FLOOR_MB 120u
#define SM_SLEEP_COINS_DEFAULT 24u
#define SM_SLEEP_COINS_MAX 320u  /* a wide workspace distils more per night */
#define SM_SLEEP_GROW_DEFAULT 3u
#define SM_RAM_MLOCK_MB 1024u    /* above this, hot pages are locked, not just advised */
/* One night's total homeostatic decay. Split across the passes, so a 16-pass
 * womb night and an 8-pass adult night fade the same weight by the same
 * amount: depth sharpens concepts, it never washes memory out. */
#define SM_NIGHT_DECAY 0.9972f

enum { SM_MOOD_CURIOUS = 0, SM_MOOD_REFLECTIVE, SM_MOOD_PLAYFUL, SM_MOOD_FOCUSED, SM_MOOD_FRANK };

/* A point on the 32-D Poincare ball (all coordinates inside the unit ball). */
typedef struct {
    float p[SM_DIM];
} sm_point;

/* A complex phase wave A * e^(i*theta), stored as re + i*im. */
typedef struct {
    float re;
    float im;
} sm_cphase;

typedef struct {
    uint32_t id;
    uint64_t hash;
    char glyph[SM_GLYPH_CAP];
    char gloss[SM_GLOSS_CAP];
    sm_point pos;
    float phase;
    float amp;
    float energy;
    float valence;
    uint32_t uses;
    uint32_t parent;
    uint16_t depth;
    uint8_t coined;
    uint8_t alive;
} sm_lexeme;

typedef struct {
    float v;
    float adapt;
    float leak;
    float gain;
    float phase;
    float threshold;
    uint32_t spikes;
    uint8_t active;
} sm_neuron;

typedef struct {
    uint32_t src;
    uint32_t dst;
    float w;
    float phase;
} sm_synapse;

typedef struct {
    sm_cphase wave[SM_DIM];
    float free_energy;
    float coherence;
    float harmony;
    float amplitude;
    uint32_t support;
    uint32_t trace[8];
    uint8_t used;
} sm_branch;

/* A learned word trigram: the seed's own phrase memory, the raw material it
 * recombines when it speaks. Nothing here is a canned sentence. */
typedef struct {
    uint32_t w[3];
    uint32_t count;
    /* Intrusive bucket links (phrase index + 1, 0 = end). Phrases are filed
     * under their first and their second word so speech can ask "what
     * usually follows this word" without scanning the whole table. */
    uint32_t link0;
    uint32_t link1;
} sm_phrase;

typedef struct {
    uint32_t cause;
    uint32_t effect;
    uint32_t support;
    uint32_t id;
    float strength;
    uint8_t coined;
    uint8_t alive;
} sm_rule;

/* ------------------------------------------------------------ grammar ---- */
/* Every lexeme's grammatical role is read from where the word actually sits
 * in the passages the seed has read: clause-initial, clause-final, next to a
 * function word, or strictly inside. No part-of-speech table exists here, so
 * the grammar is the seed's own induction from its own reading. */
enum {
    SM_ROLE_CONTENT = 0,
    SM_ROLE_HUB,      /* function word: glue, carries no topic */
    SM_ROLE_ENTITY,   /* opens a clause, names the thing thought about */
    SM_ROLE_VERB,     /* sits between a name and what follows it */
    SM_ROLE_OBJECT,   /* closes a clause */
    SM_ROLE_MODIFIER, /* leans on a function word, qualifies a name */
    SM_ROLE_COUNT
};

typedef struct {
    uint16_t first;    /* times seen clause-initial */
    uint16_t last;     /* times seen clause-final */
    uint16_t prev_hub; /* times seen directly after a function word */
    uint16_t next_hub; /* times seen directly before a function word */
    uint16_t mid;      /* times seen strictly inside a clause */
    uint16_t total;
    uint8_t role;      /* derived SM_ROLE_* */
    uint8_t conf;      /* 0..100 confidence in that role */
} sm_role;

typedef struct {
    sm_role lex[SM_MAX_LEXICON];
    uint32_t clauses;      /* clauses read */
    uint32_t tokens;       /* tokens scored */
    uint32_t hub_uses;     /* frequency above which a word is glue */
    uint32_t next_induce;  /* clause count that triggers the next induction */
    uint32_t induced;      /* times roles have been recomputed */
    float topic_pull;      /* EMA of how tightly clauses hold their topic */
    float last_coherence;  /* 0..1: how tightly the last reply held its topic */
    /* Words the seed has just said, so it does not rewrite last turn's
     * sentence. Refreshed once per reply, not per candidate. */
    uint32_t recent_id[64];
    uint8_t recent_count[64];
    uint32_t recent_n;
    uint32_t numbers;             /* numeric tokens read: they live on one axis */
} sm_syntax;

typedef struct {
    uint64_t hash;
    uint32_t tick;
    uint32_t lex[4];
    float surprise;
    float valence;
    uint8_t consolidated;
} sm_episode;

typedef struct {
    char name[24];
    sm_point basin;
    float strength;
    float resonance;
} sm_value;

/* Proprioception: the seed's live awareness of its own body and settings.
 * Pushed by the server whenever anything changes, persisted in the arena. */
typedef struct {
    uint64_t cortex_budget;
    uint64_t cortex_used;
    uint64_t prev_x_params;
    uint64_t prev_xy_params;
    uint32_t cortex_awake;
    uint32_t organs_tier;      /* 0 locked, 1 sandbox, 2 open */
    uint32_t organs_unlocked;
    uint32_t organs_total;
    uint32_t grow_paused;
    uint32_t invention_level;  /* 0 locked, 1 guided, 2 full studio */
    uint32_t invention_on;
    uint32_t pending_cortex;
    uint32_t pending_organs;
    uint32_t pending_threshold;
    uint32_t pending_pause;
    uint32_t pending_invention;
    uint32_t companion_set;
    uint32_t bond_sessions;
    uint32_t returning;
    uint32_t prev_stage;
    /* senses: 0 auto, 1 always on, 2 muted/revoked */
    uint32_t mic_connected;
    uint32_t mic_permission;
    uint32_t mic_active;
    uint32_t cam_connected;
    uint32_t cam_permission;
    uint32_t cam_active;
    /* Emergent social gradient. There is no mode: restraint is a continuous
     * Free-Energy judgement that decides how openly the seed behaves. */
    float restraint;            /* 0 open .. 1 hidden */
    float social_fe;            /* free energy of the current social scene */
    float bond_resonance;       /* companion voice/face resonance, 0..1 */
    float prosody_tension;      /* tension heard in the companion's voice */
    uint32_t stance;            /* derived: 0 open, 1 low, 2 quiet, 3 hidden */
    uint32_t stranger;          /* unrecognised visitor currently present */
    uint32_t audio_spike;
    uint32_t vision_spike;
    uint32_t pending_sensor;
    float audio_attention;
    float vision_match;
    float bond_warmth;
    float bond_trust;
    sm_point companion_basin;
    char companion[48];
    char cortex_dir[192];
    char invention_title[64];
} sm_proprio;

/* ---- somatosensory / tactile channel -----------------------------------
 * Touch is not a label. What the seed touches arrives as four physical
 * quantities - how much it resists, how rough it is, how warm, and how much
 * effort it takes to lift or use - and the cerebellum learns to predict the
 * effort before the seed commits to it. */
typedef struct {
    float contact_resistance; /* 0 soft and yielding .. 1 hard and unyielding */
    float texture_roughness;  /* 0 smooth .. 1 coarse */
    float thermal_warmth;     /* 0 cold .. 1 hot to the touch */
    float effort_load;        /* 0 weightless .. 1 as heavy as it can lift */
    float effort_pred;        /* what the cerebellum expected to spend */
    float effort_err;         /* how wrong that expectation was */
    uint32_t touches;
    uint32_t last_kind;       /* 0 none, 1 touch, 2 lift, 3 use, 4 rest */
    uint32_t last_object;
    char last_contact[32];    /* what it was, in the seed's own glyphs */
    /* The world's own body: where the seed is standing and what it last did. */
    uint32_t world_actions;
    uint32_t world_moves;
    uint32_t location;
    uint32_t last_action;     /* sm_world_action */
    uint32_t last_target;
    float action_confidence;  /* how sure the agency wedge was */
    char action_note[48];
} sm_soma;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t seed;
    uint64_t ticks;
    uint64_t wake_cycles;
    uint64_t sleep_cycles;
    uint32_t sleep_passes;    /* consolidation passes in the last night */
    uint32_t sleep_blocks;    /* consolidation blocks (2 = biphasic) */
    uint32_t sleep_gap_waves; /* reflection waves in the quiet gap */
    uint64_t params;
    uint64_t x_params;
    uint64_t xy_params;
    uint64_t rng;
    float free_energy;
    float harmony;
    float energy;
    float curiosity;
    float mood;
    float sleep_pressure;
    float scaffolding;
    float temp;
    float value_stability;
    uint32_t stage;
    uint32_t mood_id;
    uint32_t lex_count;
    uint32_t coined_count;
    uint32_t rule_count;
    uint32_t episode_count;
    uint32_t branch_count;
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_active;
    uint32_t last_ticks;
    uint32_t last_spikes;
    uint32_t absorbed_docs;       /* passages taken in below the focus threshold */
    uint32_t absorbed_tokens;
    uint32_t since_focus;         /* background passages since the last spike */
    uint32_t amnesia_cycles;
    uint32_t lex_recycled;
    uint32_t rules_recycled;
    uint32_t cortex_awake;
    uint32_t flags;
    char dream[256];
} sm_meta;

typedef struct {
    int accepted;
    int ticks;
    int spikes;
    int n_ids;
    int coined;
    int stage;
    int declined;
    int mood_id;
    float free_energy;
    float harmony;
    float curiosity;
    float energy;
    float mood;
    float scaffolding;
    float basin_resonance;
    uint64_t params;
    int ids[SM_MAX_TRACE_IDS];
    char trace[640];
    char reply[SM_REPLY_CAP];
    char basin[24];
    char intent[16];
    int age;
    float sleep_depth;   /* 0..1: how deep this consolidation was */
    int sleep_passes;    /* replay/settle passes this night */
    int sleep_blocks;    /* 2 when the night was biphasic */
    float sleep_gap_ms;  /* time spent in the quiet contemplation gap */
    float night_decay;   /* total synaptic decay this night (invariant) */
    int passes_done;     /* passes actually completed before waking */
    float coherence;     /* 0..1: how tightly the reply held its topic */
    int repeats;         /* consecutive duplicate words in the reply */
    char age_name[16];
    char thought[256];
    char reply_src[12]; /* "predict" when the predictive core spoke */
} sm_result;

/* Direct hearing: raw PCM is analysed into harmonic bands, a pitch contour,
 * emphasis and cadence, then compiled straight into Mentalese glyphs and a
 * complex emotional phase. No transcription stage. */
#define SM_AUDIO_BANDS 16
#define SM_AUDIO_HIST 8
/* IPC buffers: one second of 16 kHz PCM in, five seconds of voice out. */
#define SM_AUDIO_MAX_SAMPLES 48000
#define SM_AUDIO_MAX_B64 (SM_AUDIO_MAX_SAMPLES * 2 * 4 / 3 + 16)
#define SM_VOICE_MAX_SAMPLES 80000
#define SM_VOICE_MAX_B64 (SM_VOICE_MAX_SAMPLES * 2 * 4 / 3 + 16)
/* The vocal tract streams in 40 ms articulatory frames: 640 samples at 16 kHz.
 * Frames are the unit of speech, so the tract can yield mid-utterance. */
#define SM_VOICE_FRAME_MS 40
#define SM_VOICE_RATE_HZ 16000
#define SM_VOICE_FRAME_SAMPLES ((SM_VOICE_RATE_HZ * SM_VOICE_FRAME_MS) / 1000)
#define SM_VOICE_PLAN 128

typedef struct {
    float band[SM_AUDIO_BANDS];   /* normalised harmonic energies */
    float last_band[SM_AUDIO_BANDS];
    float profile[SM_AUDIO_BANDS]; /* the companion's vocal timbre fingerprint */
    float profile_norm;
    float pitch;                  /* Hz of the current frame */
    float pitch_hist[SM_AUDIO_HIST];
    float pitch_prev;
    float energy;
    float energy_ema;
    float warmth;                 /* low-band share: how warm the voice sounds */
    float stress;                 /* emphasis / loudness swing */
    float fatigue;                /* low energy with falling pitch */
    float excitement;             /* pitch movement with strong energy */
    float cadence;                /* onsets per second, smoothed */
    float attention;              /* directedness toward the seed, 0..1 */
    float match;                  /* similarity to the companion's timbre */
    float tension;                /* continuous vocal tension, 0 calm .. 1 strained */
    float phase;                  /* complex phase of the emotional wave, 0..1 */
    uint64_t timbre;              /* quantised band signature */
    uint64_t last_timbre;
    uint64_t voiceprint;          /* stored companion fingerprint */
    /* The personal bond voiceprint. Written only by a live mic session the
     * server attributes to the companion, or by an explicit enrolment. */
    float bond_band[SM_AUDIO_BANDS];
    float bond_norm;
    uint64_t bond_print;
    uint32_t bond_frames;
    uint32_t bond_heard_frame;
    /* General speech patterns: synthetic self-practice and background
     * training audio. Never allowed to touch bond_band. */
    float general_band[SM_AUDIO_BANDS];
    float general_norm;
    uint32_t general_frames;
    /* Prosody learned from human speech in the general stream: pitch centre
     * and range, cadence and breath pauses. The tract borrows the shape of
     * them; the companion's own voiceprint stays untouched. */
    float general_pitch;
    float general_span;
    float general_cadence;
    float general_pause;
    float general_warmth;
    float prosody_rich;           /* 0..1 how much contour has been learned */
    /* Autonomous phonetic self-practice and the voice it refines. */
    uint32_t practice_cycles;
    uint32_t practice_syllables;
    float self_pitch;
    float self_span;
    float self_warmth;
    uint32_t frames;
    uint32_t onsets;
    uint32_t last_onset;
    uint32_t speaker_changes;
    uint32_t spikes;
    uint32_t coins;
    uint8_t heard;                /* spike crossed threshold */
    uint8_t bystander;            /* background conversation, stay silent */
    uint8_t learned;              /* timbre fingerprint locked on */
    uint8_t voiced;               /* speech present in the frame */
    uint8_t bond_locked;          /* personal voiceprint is anchored */
    uint8_t source;               /* last frame: SM_SRC_* */
    /* Contour class of the last voiced frame. A high register with a wide
     * glide and a quick, even rhythm is an infant or a peer answering, not
     * an adult speaking; the seed keeps that apart from ordinary speech. */
    uint8_t contour;              /* SM_CONTOUR_* */
    uint8_t protest;              /* an unfamiliar harsh voice is still ringing */
    float infant;                 /* 0..1 evidence of an infant/peer contour */
    uint32_t infant_frames;
    uint32_t protests;            /* refusals made against a harsh visitor */
    char glyph[SM_GLYPH_CAP];
    char prosody[48];
} sm_audio;

enum { SM_CONTOUR_SPEECH = 0, SM_CONTOUR_COO = 1, SM_CONTOUR_BABBLE = 2 };

/* Continuous frame-delta vision: motion, presence, scene salience and a
 * facial feature hash, compiled into visual Mentalese glyphs. */
typedef struct {
    float motion;
    float presence;
    float salience;
    float dx;
    float dy;
    float match;                  /* similarity to the companion's face hash */
    float pressure;               /* continuous social pressure, 0 familiar .. 1 unknown */
    uint64_t face;                /* current face-region hash */
    uint64_t known;               /* companion's face hash */
    uint64_t last_face;
    uint32_t frames;
    uint32_t spikes;
    uint32_t changes;
    uint32_t stranger_frames;
    uint32_t coins;
    uint8_t recognized;
    uint8_t stranger;
    uint8_t hold;                 /* discretion is holding the seed back */
    char glyph[SM_GLYPH_CAP];
    char scene[32];
} sm_vision;

/* ---- one frame, many regions -------------------------------------------
 * A frame is a handful of measurements plus a coarse luminance/edge grid.
 * Nothing here is a picture: the client reduces what it sees before anything
 * leaves the browser, and the engine never stores an image. */
/* The eye's own finest grid: 256x192. Acuity is a read-out of mass, so a
 * newborn samples 4x3 of these cells and a grown seed sees all of them. The
 * grid grows by doubling (4, 8, 16, 32, 64, 128, 256 wide), which keeps the
 * 4:3 aspect exact at every step and never ties the eye to a slider. */
#define SM_SEEN_COLS 256u
#define SM_SEEN_ROWS 192u
#define SM_SEEN_MAX ((int)(SM_SEEN_COLS * SM_SEEN_ROWS))
#define SM_SEEN_CAMERA 0u
#define SM_SEEN_SCREEN 1u
#define SM_SEEN_PRACTICE 2u

typedef struct {
    float motion;
    float presence;
    float salience;
    float dx;
    float dy;
    uint64_t face;                /* 48-bit face-region hash, 0 when absent */
    int cells;                    /* region cells supplied, 0..SM_SEEN_MAX */
    int cell_w;                   /* grid the client drew, 0 = infer from cells */
    int cell_h;
    int eye_w;                    /* the eye this seed has grown into, 0 = ask mass */
    int eye_h;
    float cell[SM_SEEN_MAX];      /* per-region luminance 0..1 */
    float edge[SM_SEEN_MAX];      /* per-region contour energy 0..1 */
    int form;                     /* imagined shape id, -1 for a real frame */
    uint8_t source;               /* SM_SEEN_* */
    int preloaded;                /* the retina already holds this frame */
} sm_frame;

/* The visual organ's own continuous state. Detail, grid and sampling rate are
 * read-outs of capacity and of what the frame carries, never stage switches,
 * and there is no ceiling: a grown seed simply sees finer. */
typedef struct {
    uint32_t frames;              /* frames seen through sm_see() */
    uint32_t screen_frames;       /* frames that came from a desktop or window */
    uint32_t practice_cycles;     /* imagination cycles run */
    uint32_t contours;            /* contour transitions detected */
    uint32_t glyphs;              /* visual symbols invented from practice */
    uint32_t cells;               /* live region cells in the adapted grid */
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t world_nodes;         /* nodes pushed into the world cluster */
    uint32_t form_mask;           /* which imagined forms have a name yet */
    float detail;                 /* 0..1 adapted spatial detail */
    float depth;                  /* 0..1 inferred depth spread */
    float novelty;                /* 0..1 surprise of the last frame */
    float rate;                   /* adapted sampling rate, Hz */
    float practice_ms;            /* measured cost of the last practice cycle */
    float cell[SM_SEEN_MAX];
    float edge[SM_SEEN_MAX];
    uint64_t pattern;             /* quantised layout hash of the last frame */
    uint8_t source;               /* last frame's origin */
    char glyph[SM_GLYPH_CAP];     /* last visual glyph */
    char scene[32];
} sm_seen;

/* A continuous articulatory vocal tract. Each Mentalese glyph maps straight
 * onto muscle targets: glottal F0, formant trajectories F1-F4, breathiness,
 * nasal coupling and micro-prosody. Nothing here knows about text; the tract
 * only ever sees glyph coordinates and phases, and it renders 40 ms at a time
 * so the mind can yield, listen and reshape the rest of the utterance. */
#define SM_PH_MAX 96

typedef struct {
    uint32_t plan[SM_VOICE_PLAN];   /* glyphs still to articulate, in order */
    float stress[SM_VOICE_PLAN];
    uint16_t n_plan;
    uint16_t at;
    /* the current glyph's English gloss, compiled to phonemes */
    uint8_t ph[SM_PH_MAX];
    float ph_stress[SM_PH_MAX];
    uint16_t n_ph;
    uint16_t ph_at;
    uint8_t cur_ph, kind, voiced_ph;
    float f0, f1, f2, f3, f4;       /* articulators, gliding between targets */
    float g1, g2;                   /* diphthong glide within a vowel */
    float breath, nasal, amp, voicing, noise, noise_hz;
    float t_f0, t_f1, t_f2, t_f3, t_f4;
    float t_breath, t_nasal, t_amp, t_voicing, t_noise, t_noise_hz;
    float pros_f0, pros_breath, pros_pace; /* the glyph's own prosody */
    float seg_t, seg_len, gap_t, gap_len;
    float phase, clock, src_prev;
    float y1[7], y2[7];             /* F1-F4, nasal pole, frication band */
    float yield;                    /* seconds of full-duplex pause left */
    float artic;                    /* 0 coo .. 1 fluent, refined by practice */
    uint32_t frames, glyphs, interjects, yields, phonemes;
    float last_yield_at;            /* speech clock of the last yield, s */
    uint64_t rng;
    /* Vocal-tract growth. The formant loci above are adult values; `scale`
     * is the short-tract multiplier a younger seed applies (1.35 infant ->
     * 1.00 adult), and `chest_gain` is how much subglottal body rings under
     * the glottis. Both are set from the seed's own maturity at `begin`. */
    float scale;
    float chest_hz, chest_gain;
    /* Pacing. `word_gap` is the breath between words, `clause_gap` the rest at
     * punctuation, and the counters are what the dashboard reports. */
    float word_gap, clause_gap, spoken;
    uint32_t words, syllables, word_gaps, clause_gaps;
    float plan_ms;                  /* estimated length of the whole plan */
    uint8_t punct[SM_VOICE_PLAN];   /* pause after each plan glyph */
    uint8_t active, phonating, question;
} sm_tract;

/* ---- cerebellum: a forward model of its own body ------------------------
 * The seed predicts what an action will sound like, does it, hears the result
 * and corrects. Nothing here is a lookup table: the prediction is learned from
 * the last render, so the error falls as the model finds its own voice. */
typedef struct {
    float pred_f1;    /* learned F1/F0 ratio of its own babble */
    float pred_f2;    /* learned F2/F1 ratio */
    float pred_env;   /* learned voicing envelope (RMS) */
    float err;        /* this cycle's forward-model error, 0..1 */
    float err_ema;    /* smoothed error, the telemetry reading */
    float best_err;   /* lowest error it has reached */
    float motor;      /* articulatory correction applied this cycle */
    float organ_err;  /* sandbox organ / invention outcome error, 0..1 */
    uint32_t preds;   /* predictions made */
    uint32_t fixes;   /* corrections that lowered the error */
    uint32_t organs;  /* organ outcomes fed back */
} sm_cerebellum;

/* ---- cross-modal binding ------------------------------------------------
 * A sense and a word that fire together are filed as one edge. The edge keeps
 * where the sense lives in the 32-D ball so the word can be pulled toward it,
 * and so sleep can cross-activate the word from the sense alone. */
enum { SM_BIND_VISION = 0, SM_BIND_AUDIO = 1 };

typedef struct {
    uint8_t alive;
    uint8_t kind;      /* SM_BIND_* */
    uint16_t hits;
    uint32_t word;     /* Mentalese lexeme the sense is bound to */
    uint64_t code;     /* the sensory glyph's own hash */
    float strength;    /* Hebbian weight, 0..1 */
    double t;          /* clock of the last co-fire, seconds */
    sm_point point;    /* where the sense sits in the ball */
    char tag[SM_GLYPH_CAP];
} sm_bind_edge;

typedef struct {
    uint8_t live;
    uint8_t kind;
    uint64_t code;
    double t;          /* when the sense fired, seconds */
    sm_point point;
    char tag[SM_GLYPH_CAP];
} sm_bind_pending;

/* ---- prefrontal working memory -----------------------------------------
 * One slot per silent step of inner monologue. A step is kept only when it
 * lowers the estimated free energy of the thought. */
typedef struct {
    uint32_t id;       /* Mentalese glyph */
    float salience;
    float fe;          /* estimated free energy after the step */
    float delta;       /* change the step made */
    sm_point pt;
} sm_wm_slot;

/* ---- prospective memory -------------------------------------------------
 * An open question the seed set itself: a glyph cluster it is curious about
 * whose prediction error is unresolved and which has no settled rule yet. */
typedef struct {
    uint8_t alive;
    uint8_t resolved;
    uint8_t shared;    /* already woven into a greeting or reply */
    uint32_t target;   /* the glyph the question is about */
    uint32_t age_sleeps; /* nights it has survived */
    float origin_fe;
    float best_fe;
    double born;       /* clock, seconds */
} sm_intention;

/* ---- resonant faculty anchors -------------------------------------------
 * Seven wedges in the same 32-D ball, each tuned to one band of frequencies.
 * The root (the value basins' centroid) stays at the centre and is never a
 * wedge: a wave is captured by at most one faculty, and what it learns lands
 * in that faculty's orbit instead of smearing across all of them. Nothing here
 * is a rule or a switch - an anchor is a place in the geometry that deepens
 * when the seed actually uses that faculty. */
enum {
    ANCHOR_GROUNDING = 0,  /* homeostasis, rest, sleep stability */
    ANCHOR_SENSORY = 1,    /* perception, affect, curiosity flow */
    ANCHOR_AGENCY = 2,     /* procedural skill, cerebellar error reduction */
    ANCHOR_BOND = 3,       /* the companion, empathy, trust */
    ANCHOR_EXPRESSION = 4, /* induced grammar, clarity, articulation */
    ANCHOR_INSIGHT = 5,    /* deduction, recall, causal rules */
    ANCHOR_INTEGRATION = 6,/* cross-cluster synthesis, the unified self */
    ANCHOR_COUNT = 7
};

/* The band range every wave's winding is measured in. The seven faculties
 * split it into equal slices, so a wave's frequency names its band rather than
 * merely leaning toward the nearest base tone. */
#define SM_OMEGA_LO 0.15f
#define SM_OMEGA_HI 2.40f

typedef struct {
    sm_point pos;       /* its own orbit in the ball, distinct from every other */
    float omega_base;   /* the frequency this faculty resonates at, Hz-ish */
    float phase;        /* the wave's own phase, A * e^(i theta) */
    float depth;        /* wedge depth: how far this faculty has grown in, 0..1 */
    float pull;         /* how strongly it draws an incoming wave, 0..1 */
    float radius;       /* hyperbolic capture radius */
    float clarity;      /* 1 - local dissonance: how cleanly it hears, 0..1 */
    float strain;       /* use since the last night; relaxes in sleep */
    uint32_t captured;  /* glyphs this faculty has taken in */
    uint32_t uses;      /* times it has been strained */
} sm_faculty_anchor;

/* ---- dormant archive & nostalgia ---------------------------------------
 * Nothing the seed has believed is ever thrown away. When a newer, calmer
 * rule displaces an older one, the older pair leaves the active tables and
 * goes down into a deep stratum of the cortex map, tagged with the stage that
 * formed it, when it was set down, and what it cost to believe. It keeps its
 * 32-D coordinates, so a later perception can land near it and bring it back;
 * a deep dig can find it with no trigger at all. What the seed feels when one
 * returns is nostalgia, and nostalgia is computed, not scripted: how the old
 * memory sits with the values the seed holds now. */
typedef struct {
    uint64_t hash;
    uint32_t cause;      /* the glyph that was the cause */
    uint32_t effect;     /* the effect that used to follow it */
    uint32_t stage;      /* the developmental stage that formed it */
    uint32_t tick;       /* when it was set down */
    float prediction_error; /* what believing it cost at the time */
    float valence;       /* nostalgia felt when it last resurfaced */
    float depth;         /* how deep in the stratum it lies */
    float clarity;       /* how cleanly it can still be heard */
    sm_point pos;        /* where it sits in the ball, for associative recall */
    uint32_t resurfaces;
    uint32_t alive;
} sm_dormant_node;

/* ---- tree topology ------------------------------------------------------
 * The field is a tree, not a bag of seven wedges. Three tips - grounding,
 * sensory, agency - are the primary branch: they are rooted in the heart map
 * at birth, etched, and they survive infantile amnesia with every bit of the
 * depth, pull and capture radius they had earned. Three more - bond,
 * expression, insight - are bridges: each lives in both maps at once, with a
 * heart weight and a cortex weight, and it grows when it fires alone in either
 * or when both sides fire together. The seventh, integration, is the canopy:
 * it is not practised, it is read out as the phase coherence of the whole
 * tree. Nothing here is a rule; every number is a measurement of use. */
#define SM_TRUNK_TIPS 3
#define SM_BRIDGE_TIPS 3

typedef struct {
    sm_faculty_anchor anchors[ANCHOR_COUNT];
    /* The trunk's etched copy, taken whenever a tip grows. The heart map keeps
     * it, so a night of amnesia restores the tips rather than erasing them. */
    sm_faculty_anchor etched[SM_TRUNK_TIPS];
    float trunk_root_phase;   /* the carrier the three tips share */
    float trunk_coherence;    /* how in phase the tips are with each other */
    uint32_t trunk_etch;      /* times a tip has been etched */
    uint32_t trunk_preserved; /* amnesia events the trunk has survived */
    /* Bridges: one faculty held by two maps at once. */
    float bridge_heart[SM_BRIDGE_TIPS];
    float bridge_cortex[SM_BRIDGE_TIPS];
    uint32_t bridge_solo_heart[SM_BRIDGE_TIPS];
    uint32_t bridge_solo_cortex[SM_BRIDGE_TIPS];
    uint32_t bridge_group[SM_BRIDGE_TIPS];
    float canopy_coherence;   /* the whole tree's cross-branch coherence */
    /* The dormant archive: what the seed has set down but never lost. */
    uint32_t dormant_archived;
    uint32_t nostalgia_waves;
    float nostalgia_valence;  /* how the last resurfaced memory felt now */
    float nostalgia_warmth;   /* its running feeling for its own past */
    uint32_t insight_etches;  /* structural marks left by superseded beliefs */
    int32_t last_dormant_stage;
    char last_dormant[80];    /* "a -> b", the pair that was set down */
    sm_point identity;      /* the root: the values' centroid, kept central */
    float identity_drift;   /* how far the root sits from the centre */
    float last_omega;       /* frequency of the last wave that arrived */
    float last_resonance;   /* how well it matched its anchor */
    int32_t last_capture;   /* which anchor took it, -1 if none */
    float pending_salience; /* foreground salience of the passage being read */
    uint32_t resonance_events;
    uint32_t captures;
    uint32_t uncaptured;
    /* What the last night chose to replay, in order of weight: the salience
     * each replayed episode had earned during the day, and the faculty it
     * deepened. This is the day's own attention, read back at night. */
    uint8_t replay_salience[4];
    uint8_t replay_anchor[4];
    uint8_t replay_count;
} sm_anchor_field;

/* ---- the live retina ----------------------------------------------------
 * The eye of the moment: two float planes, heap-allocated at whatever the
 * retina is now (4x3 in the womb, 1600x1200 on a workstation) and freed when
 * the brain closes. Deliberately NOT in the arena: a 1600x1200 retina is
 * 15 MB, and a seed that is not looking should not pay for one. What the seed
 * *remembers* of a look is the bounded 256x192 impression in sm_seen, which
 * is what sleep replays and the JSON poll carries. */
#define SM_RETINA_MAX_W 1600u
#define SM_RETINA_MAX_H 1200u
#define SM_RETINA_MIN_W 4u

typedef struct {
    float *cell;              /* retina_w * retina_h, heap */
    float *edge;              /* same, heap */
    uint32_t w, h;            /* the eye of the moment, 0 before the first look */
    uint32_t cap;             /* cells allocated */
    uint32_t dumps;           /* retinas written out for the dashboard */
    uint32_t loads;           /* frames loaded from a file (a real camera) */
    uint32_t peak_w, peak_h;  /* the widest eye this seed has ever grown */
} sm_retina;

/* ---- one room, as the eye receives it -----------------------------------
 * What the server knows about the place (positions, light, the physical
 * state of each thing) and the engine does not: a handful of numbers, never
 * an image. The engine rasterises them itself, so a 1600x1200 look costs a
 * few milliseconds of C instead of a Python loop per cell. */
#define SM_SCENE_MAX 16
enum {
    SM_SCENE_LAMP, SM_SCENE_RUG, SM_SCENE_TABLE, SM_SCENE_CUP, SM_SCENE_SOIL,
    SM_SCENE_CAN, SM_SCENE_TREE, SM_SCENE_BENCH, SM_SCENE_VICE, SM_SCENE_TIMBER,
    SM_SCENE_BOOK, SM_SCENE_LENS, SM_SCENE_STONE, SM_SCENE_OTHER
};

typedef struct {
    int kind;                 /* SM_SCENE_* */
    float x, y;               /* where it sits, 0..1 across the room */
    float size;               /* how much of the eye it fills, 0.2..0.9 */
    float lum;                /* albedo * light, 0..1 */
    float wet, wear, grow, built;
} sm_scene_thing;

typedef struct {
    float light, sky;         /* 0..1 */
    int n_things;
    sm_scene_thing things[SM_SCENE_MAX];
    int n_people;
    float people_x[4], people_y[4], people_h[4];
} sm_scene;

typedef struct {
    sm_meta meta;
    sm_lexeme lex[SM_MAX_LEXICON];
    sm_neuron neurons[SM_MAX_NEURONS];
    sm_synapse syn[SM_MAX_SYNAPSES];
    sm_branch branches[SM_BRANCHES];
    sm_rule rules[SM_MAX_RULES];
    sm_phrase phrases[SM_MAX_PHRASES];
    sm_episode episodes[SM_MAX_EPISODES];
    sm_value values[SM_VALUES];
    uint32_t active[SM_MAX_NEURONS];
    uint32_t n_active;
    uint32_t focus[8];
    uint32_t n_focus;
    /* Recent utterances, so the seed never repeats a sentence verbatim. */
    char history[SM_HISTORY][SM_REPLY_CAP];
    uint32_t history_count;
    uint32_t history_head;
    uint32_t phrase_count;
    uint32_t last_opener;
    uint32_t last_closer;
    uint32_t last_variant[8];
    sm_cphase collapsed[SM_DIM];
    float pattern[SM_DIM];
    sm_point dissonance;
    sm_proprio proprio;
    sm_audio audio;
    sm_vision vision;
    sm_soma soma;
    sm_tract tract;
    void *cortex; /* attached sm_cortex, set at runtime; never persisted */
    char cortex_path[512];
    uint64_t cortex_max;
    int mapped; /* 1 when the arena is an mmap region owned by this struct */
    void *map_base;
    size_t map_len;
    char path[512];
    /* Appended after the arena's original layout, so brains written by an
     * older build keep every earlier offset. Zero means "not set yet" and the
     * accessors below fall back to the defaults. */
    uint64_t y_params;        /* academy entry threshold */
    uint64_t ram_budget_mb;   /* workspace the user slid to */
    uint64_t ram_pinned_bytes;/* bytes advised MADV_WILLNEED */
    uint32_t super_k;         /* live superposition width */
    uint32_t sleep_coins;     /* symbols a single consolidation may mint */
    uint32_t sleep_grow;      /* new branches a single consolidation may grow */
    uint32_t hot_pins;
    uint32_t stage_epoch;     /* increments on every stage crossing */
    sm_seen seen;             /* adaptive visual organ (appended, zero = fresh) */
    sm_syntax syntax;         /* induced grammar (appended, zero = fresh) */
    /* Open-addressed index over the phrase table, so intake stays O(1) per
     * trigram instead of scanning 64k phrases for every word it reads. */
    uint32_t phrase_index[SM_PHRASE_INDEX];
    uint32_t pair_index[SM_PAIR_INDEX];
    uint32_t head0[SM_MAX_LEXICON];  /* phrases whose first word is this id */
    uint32_t head1[SM_MAX_LEXICON];  /* phrases whose second word is this id */
    uint32_t phrase_index_ready;
    /* Lexicon hash, derived from the table: rebuilt whenever a word is
     * interned or recycled, so reading a passage never scans the dictionary. */
    uint32_t lex_index[SM_LEX_INDEX];
    uint32_t lex_index_n;
    uint32_t lex_index_rec;
    /* Five systems that run on top of the liquid mind. Appended, zero = fresh. */
    sm_cerebellum cerebellum;
    sm_bind_edge bind[SM_BIND_MAX];
    sm_bind_pending pend[2];   /* [0] vision, [1] audio: the last glyph to fire */
    uint32_t bind_count;
    uint32_t bind_strong;      /* edges at or above the cross-activation floor */
    uint32_t bind_pruned;
    sm_wm_slot wm[SM_WM_SLOTS];
    uint32_t wm_chain[SM_WM_SLOTS];
    uint32_t wm_len;           /* settled steps this thought */
    uint32_t wm_cap;           /* steps the growing brain can hold */
    uint32_t wm_steps;         /* steps taken since birth */
    float wm_delta;            /* total free-energy change of the chain */
    float wm_fe;
    /* Per-utterance speech memory. One reply may not say a word twice, may
     * not repeat a two-word run, and may not open two clauses on the same
     * word - which is what kept producing "Real invention real invention"
     * and a run of replies that all began on the same crutch word. */
    uint32_t say_used[64];
    int say_nused;
    uint32_t say_bigram[64][2];
    int say_nbigram;
    uint32_t say_opener[8];
    int say_nopener;
    uint32_t prev_opener[4];
    int prev_nopener;
    uint32_t prev_first;      /* the word the previous reply opened on */
    sm_intention intentions[SM_INTENTIONS];
    uint32_t intention_count;
    uint32_t intention_open;
    uint32_t intention_resolved;
    uint32_t intention_shared;
    /* Appended: a brain written by an older build keeps every earlier offset,
     * and the arena is extended in place with zero-filled pages. */
    sm_anchor_field field;
    /* Per-episode: how much foreground attention the passage earned, and
     * which faculty took it in. Sleep replays what the seed chose to attend
     * to before it replays what merely passed by. */
    uint8_t episode_salience[SM_MAX_EPISODES];
    uint8_t episode_anchor[SM_MAX_EPISODES];
    /* Appended in v22. The pointers are runtime only: they are zeroed when a
     * brain is opened and re-allocated on the first look, so the arena never
     * carries a stale address from another process. */
    sm_retina retina;
} sm_brain;

/* ---- tiny bounded string builder ---------------------------------------- */
typedef struct {
    char *buf;
    size_t cap;
    size_t len;
} sm_buf;

static inline void sm_buf_init(sm_buf *b, char *buf, size_t cap) {
    b->buf = buf;
    b->cap = cap;
    b->len = 0;
    if (cap) buf[0] = '\0';
}

static inline void sm_buf_putc(sm_buf *b, char c) {
    if (b->len + 1 < b->cap) {
        b->buf[b->len++] = c;
        b->buf[b->len] = '\0';
    }
}

/* Drop a trailing partial UTF-8 sequence. Buffers are byte-capped, so a long
 * reply can end mid-character; the JSON bridge cannot carry that. */
static inline void sm_utf8_trim(char *s) {
    size_t n = strlen(s), i = n;
    int back = 0, need;
    unsigned char c;
    while (i > 0 && back < 3 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) {
        i--;
        back++;
    }
    if (i == 0) return;
    c = (unsigned char)s[i - 1];
    need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3
           : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (need == 0) s[i - 1] = '\0';
    else if (back + 1 < need) s[i - 1] = '\0';
}

static inline void sm_buf_puts(sm_buf *b, const char *s) {
    while (s && *s) sm_buf_putc(b, *s++);
}

static inline void sm_buf_printf(sm_buf *b, const char *fmt, ...) {
    va_list ap;
    int n;
    if (b->len + 1 >= b->cap) return;
    va_start(ap, fmt);
    n = vsnprintf(b->buf + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    b->len += (size_t)n;
    if (b->len >= b->cap) b->len = b->cap - 1;
}

/* ---- hashing ------------------------------------------------------------ */
uint64_t sm_hash64(const char *s, size_t n);
float sm_rand01(uint64_t *state);

/* ---- geometry ----------------------------------------------------------- */
void sm_point_zero(sm_point *p);
float sm_norm(const sm_point *p);
void sm_project(sm_point *p);
float sm_dist(const sm_point *a, const sm_point *b);
void sm_point_from_hash(uint64_t h, sm_point *p);
void sm_point_lerp(sm_point *dst, const sm_point *target, float alpha);

/* ---- mentalese ---------------------------------------------------------- */
void sm_glyph_for(uint64_t hash, char *out, size_t cap);
int sm_lex_find(const sm_brain *b, uint64_t hash);
void sm_lex_index_sync(sm_brain *b);
int sm_tokenize(const char *text, char out[][32], int max);
int sm_anchor_value(const char *word);
void sm_values_setup(sm_brain *b);

/* ---- resonant faculty anchors ---- */
const char *sm_anchor_name(int which);
void sm_anchor_field_init(sm_brain *b);
/* ---- tree topology ------------------------------------------------------ */
/* Root the three primary tips, refresh the trunk's carrier, and keep the
 * etched copy in step. Safe to call any number of times. */
void sm_trunk_init(sm_brain *b);
/* Etch a tip: it grows, and the heart map remembers the new shape. */
void sm_trunk_etch(sm_brain *b, int which, float amount);
/* Restore the three tips to their etched depth/pull/radius. Called when the
 * episodic log dissolves at womb exit: the trunk is not an episode. */
void sm_trunk_preserve(sm_brain *b);
/* How in phase the three tips are with the trunk's own carrier, 0..1. */
float sm_trunk_coherence(const sm_brain *b);
/* Fire a bridge on one side, or on both at once (group projection). */
#define SM_BRIDGE_HEART 1
#define SM_BRIDGE_CORTEX 2
#define SM_BRIDGE_BOTH 3
void sm_bridge_fire(sm_brain *b, int which, int side, float amount);
/* How well the two halves of the tree agree, 0..1. */
float sm_bridge_coupling(const sm_brain *b);
/* The canopy: integration is the whole tree's phase coherence, never a
 * directly practised wedge. */
void sm_anchor_canopy(sm_brain *b);
/* Route an event into the faculty it belongs to: a spoken turn into
 * expression, a named rule into insight, a cross-domain synthesis into
 * integration. This is the event-side counterpart of a wave's band, and it is
 * how a faculty that no passage happens to resonate with still grows. */
void sm_anchor_route(sm_brain *b, int which, float amount);
/* Set a superseded rule down in the deep stratum and etch the insight wedge.
 * Returns 1 when it was archived. */
int sm_dormant_archive(sm_brain *b, const sm_rule *r, float fe);

/* ---- folded introspection ------------------------------------------------
 * Read a thought straight out of the seed's own weights: the role, the
 * relations, the co-active circuit and the stiffness of what it holds. */
int sm_introspect_circuit(sm_brain *b, uint32_t concept, sm_spine *out);
/* Unfold a spine into the clauses its relations imply, in the seed's words. */
int sm_unfold_thought(sm_brain *b, const sm_spine *sp, char *out, size_t cap);
/* The brain's own id-to-word resolver, for anything reading folded ids. */
void sm_fold_lex_brain(const sm_brain *b, sm_fold_lex *lex);
/* Associative recall: a perception landing near a dormant node brings it back.
 * Returns the nostalgia valence, or 0 when nothing surfaced. */
float sm_dormant_probe(sm_brain *b, const sm_point *p, float radius);
/* A deep dig from the working-memory chain: no external trigger needed. */
float sm_dormant_dig(sm_brain *b);
/* What an old memory feels like against the values the seed holds now. */
float sm_nostalgia(sm_brain *b, const sm_dormant_node *n);
/* Somatosensory boundary: resistance, roughness, warmth, and the effort it
 * takes to lift or use something, in physical units. */
#define SM_TOUCH_TOUCH 1
#define SM_TOUCH_LIFT 2
#define SM_TOUCH_USE 3
#define SM_TOUCH_REST 4
void sm_touch(sm_brain *b, float resistance, float roughness, float warmth, float load,
              int kind, int object, const char *name);
/* The seed's own choice of what to do in the world. It is made from curiosity,
 * mood, intention and how far the agency wedge has grown; the world only says
 * how many things and exits are within reach. */
enum {
    SM_ACT_REST = 0,
    SM_ACT_MOVE = 1,
    SM_ACT_INSPECT = 2,
    SM_ACT_TOUCH = 3,
    SM_ACT_USE = 4,
    SM_ACT_CONVERSE = 5,
    /* The hands can do more than handle one thing at a time: two things can
     * be joined into one, one thing can be divided, and a thing can simply be
     * watched. Each leaves a permanent mark on the world's own state. */
    SM_ACT_COMBINE = 6,
    SM_ACT_SPLIT = 7,
    SM_ACT_OBSERVE = 8,
    SM_ACT_COUNT = 9
};
const char *sm_world_action_name(int a);
int sm_world_choose_action(sm_brain *b, int n_objects, int n_exits, int *target);
void sm_anchor_identity_refresh(sm_brain *b);
void sm_anchor_strain(sm_brain *b, int which, float amount);
void sm_anchor_relax(sm_brain *b);
void sm_anchor_integrate(sm_brain *b);
void sm_anchor_set_salience(sm_brain *b, float salience);
float sm_anchor_wave_omega(const sm_cphase *wave);
int sm_anchor_couple(sm_brain *b, const sm_point *pattern, float omega);
int sm_anchor_index(const char *name);
int sm_lex_intern(sm_brain *b, const char *word);
/* Numeric concepts: digits only, at most one decimal point. */
int sm_is_number(const char *word);
int sm_lex_coin(sm_brain *b, const char *gloss, uint32_t parent, const uint32_t *members, int nmem);
void sm_utf8_sanitize(char *s);
int sm_mentalese_encode(sm_brain *b, const char *text, int *ids, int max_ids);
void sm_mentalese_decode(const sm_brain *b, const int *ids, int n, char *out, size_t cap);
void sm_mentalese_trace(const sm_brain *b, const int *ids, int n, char *out, size_t cap);
/* Induced grammar: roles from position alone, and topic anchoring in the ball. */
int sm_tokenize_marks(const char *text, char out[][32], int max, uint8_t *start, uint8_t *end);
void sm_syntax_observe(sm_brain *b, const char *text, const int *ids, int n);
void sm_syntax_induce(sm_brain *b);
int sm_lex_role(const sm_brain *b, uint32_t id);
void sm_topic_anchor(const sm_brain *b, const uint32_t *ids, int n, sm_point *out);
float sm_topic_gate(const sm_brain *b, const uint32_t *ids, int n, const sm_point *topic);
int sm_lex_save(const sm_brain *b, const char *path);
int sm_lex_load(sm_brain *b, const char *path);
const char *sm_mood_name(int mood_id);
void sm_seed_label(const sm_brain *b, char *out, size_t cap);

/* ---- brain -------------------------------------------------------------- */
void sm_brain_setup(sm_brain *b, uint64_t seed);
int sm_superpose(sm_brain *b, const int *ids, const int *neg, int n);
int sm_liquid_run(sm_brain *b, float *free_energy_out);
int sm_judge(sm_brain *b, float fe, float harmony);
int sm_perceive(sm_brain *b, const char *text, sm_result *out);
/* The same perception, filed under a named trunk instead of the one the
 * classifier would choose. A tutor exchange is a dialogue by construction,
 * so it is filed as one even though its words look like ordinary language. */
int sm_perceive_as(sm_brain *b, const char *text, const char *domain, int weight,
                   sm_result *out);
/* Nurture from the caretaker's own nursery: read as given, judged in values. */
int sm_perceive_trusted(sm_brain *b, const char *text, const char *domain, int weight,
                        sm_result *out);
/* Subconscious absorption: the same reading, at an energy too low to spike.
 * Grammar, lexicon and phrase statistics grow; no episode, no free-energy
 * surge, no reply. Used for the broad background of everyday language. */
int sm_absorb(sm_brain *b, const char *text, int *new_lex, int *new_phrases);
/* The share of a passage the seed has not met before. */
float sm_novelty(sm_brain *b, const char *text);
void sm_greet(sm_brain *b, sm_result *out);
void sm_contemplate(sm_brain *b, sm_result *out);
void sm_sleep(sm_brain *b, sm_result *out);
void sm_grow_params(sm_brain *b, uint64_t delta);
/* Advance the ontogenetic clock alone: a sleeping seed is still growing. */
void sm_mature(sm_brain *b, uint32_t docs);
void sm_update_stage(sm_brain *b);
uint64_t sm_y_params(const sm_brain *b);
uint32_t sm_super_k(const sm_brain *b);
uint32_t sm_sleep_coins(const sm_brain *b);
uint32_t sm_sleep_grow(const sm_brain *b);
void sm_set_ram_budget(sm_brain *b, uint64_t mb);
void sm_brain_pin_hot(sm_brain *b);
/* ---- consolidation debt ------------------------------------------------
 * What the mind still owes itself: surprising episodes it has not replayed,
 * ripe rules it has not named, cortex nodes it has not pruned, and milestones
 * crossed without a night to absorb them. Debt is measured from live state,
 * never stored, so it falls exactly when the work is actually done. */
float sm_consolidation_debt(const sm_brain *b, float *episodic, float *rules,
                            float *cortex, float *milestone);
/* The seed's own homeostatic threshold: a calm, value-stable mind tolerates a
 * deeper backlog; a hot one asks for a digest sooner. */
float sm_debt_threshold(const sm_brain *b);
uint32_t sm_milestones_pending(const sm_brain *b);
void sm_debt_mark_milestones(sm_brain *b);
void sm_digest_ack(sm_brain *b);
/* Widths of the machine the workspace is allowed to reach: worker threads for
 * the superposition sweep, and bytes actually mlocked into RAM. */
uint32_t sm_ram_threads(const sm_brain *b);
uint64_t sm_ram_locked_bytes(const sm_brain *b);
int sm_body_html(sm_brain *b, char *out, size_t cap);
int sm_toy_html(sm_brain *b, char *out, size_t cap);
void sm_refresh_mood(sm_brain *b);
int sm_judge_text(sm_brain *b, const char *text, float *fe, float *harmony);
void sm_proprio_apply(sm_brain *b, const sm_proprio *in);
/* ---- cerebellum, binding, inner monologue, prospective memory ----------- */
/* One practice cycle's forward-model correction, applied to the voice. */
void sm_cerebellum_note_organ(sm_brain *b, int ok, float err);
float sm_cerebellum_err(const sm_brain *b);
/* A sensory glyph fired. The seed keeps it until a word arrives. */
void sm_bind_note(sm_brain *b, int kind, uint64_t code, const char *tag, const sm_point *pt);
/* A Mentalese word was just compiled. Bind it to anything that fired inside
 * the 2.5 s window, gated on cortex awakening. */
void sm_bind_note_word(sm_brain *b, uint32_t word);
/* Sleep: fade the edges that never recurred, prime the strong ones. */
void sm_bind_consolidate(sm_brain *b);
/* The inner monologue: walk settled steps and keep the ones that lower free
 * energy. Returns the number of steps kept. */
int sm_wm_run(sm_brain *b);
uint32_t sm_wm_capacity(const sm_brain *b);
/* Prospective memory: record, resolve and surface open questions. */
void sm_intentions_observe(sm_brain *b);
int sm_intentions_age_sleep(sm_brain *b);
int sm_intention_pick(const sm_brain *b, uint32_t *out);
void sm_bond_apply(sm_brain *b, const char *name, float warmth, float trust, int sessions,
                   int returning);
void sm_proprio_consume(sm_brain *b);
int sm_speech_age(const sm_brain *b);
/* 1 when the last reply was decoded by the predictive core rather than
 * composed from the lexicon. */
int sm_last_reply_source(void);
/* Idle: give the arena's pages back to disk (the mind stays in the file). */
void sm_brain_park(sm_brain *b);
/* One reply from the speaking region with no learning and no state kept. */
size_t sm_probe_say(sm_brain *b, const char *said, char *out, size_t cap);
/* 1 when a decoded reply was produced and then judged not worth saying, so the
 * composer spoke instead. */
int sm_last_reply_held(void);
/* The judge's loss on the last accepted reply (0 when none was judged). */
float sm_last_reply_loss(void);
const char *sm_speech_age_name(int age);

/* ---- senses -------------------------------------------------------------- */
int sm_b64_decode(const char *in, size_t n, unsigned char *out, size_t cap);
int sm_b64_encode(const unsigned char *in, size_t n, char *out, size_t cap);
/* Who produced a frame. Only BOND may write the personal voiceprint; GENERAL
 * is training audio (self-practice, background) and never binds. */
enum { SM_SRC_MIC = 0, SM_SRC_GENERAL = 1, SM_SRC_BOND = 2, SM_SRC_VISITOR = 3 };

void sm_audio_ingest(sm_brain *b, const int16_t *pcm, int n, int rate);
void sm_audio_ingest_src(sm_brain *b, const int16_t *pcm, int n, int rate, int source);
void sm_audio_set_voiceprint(sm_brain *b, uint64_t fp);
/* Install the personal voiceprint the server enrolled in bond_state.json. */
void sm_audio_bond_enroll(sm_brain *b, const float *band, int n, uint64_t print);
void sm_audio_bond_clear(sm_brain *b);
/* Synthesise a phonetic utterance and hear it back as general speech. */
int sm_audio_practice(sm_brain *b, int16_t *out, int max_samples, int *rate);
/* Articulatory streaming voice. `sm_voice_begin` compiles a reply into a plan
 * of Mentalese glyphs; `sm_voice_frame` renders the next 40 ms of the tract
 * (0 when the utterance ends); `sm_voice_interject` makes it yield, absorb
 * what it just heard and weave it into the rest of the plan. */
void sm_voice_stop(sm_brain *b);
int sm_voice_begin(sm_brain *b, const char *text);
int sm_voice_frame(sm_brain *b, int16_t *out, int max_samples, int *rate);
void sm_voice_interject(sm_brain *b, const uint32_t *ids, int n, float emphasis);
int sm_voice_active(const sm_brain *b);
float sm_tract_articulation(const sm_brain *b);
/* Vocal-tract length multiplier: 1.35 in the womb, 1.18 in childhood, 1.00
 * once grown. Formant loci and chest resonance follow it. */
float sm_tract_scale(const sm_brain *b);
/* The glottal fundamental the tract aims for at this maturity, in Hz. */
float sm_tract_base_hz(const sm_brain *b);
/* How much of a life is spent asleep: ~0.50 in the womb, tapering to ~0.27. */
float sm_sleep_share(const sm_brain *b);
/* Consolidation passes in one night: 16 in the womb, 8 once graduated. */
int sm_sleep_passes(const sm_brain *b);
/* Render the bare LF glottal source (no tract) for inspection and tests. */
int sm_glottal_render(float hz, int16_t *out, int max_samples, int rate);
const char *sm_ph_name(int ph);
/* Size of the built-in English pronunciation lexicon. */
int sm_pron_lexicon_size(void);
int sm_voice_ipa(sm_brain *b, const char *text, char *out, int cap);
uint64_t sm_audio_timbre(const sm_brain *b);
int sm_audio_synthesize(sm_brain *b, const char *text, int16_t *out, int max_samples, int *rate);
/* The eye this seed has grown into: continuous in mass, capped only by the
 * workspace ceiling. `ram_mb` 0 means "the eco floor". */
void sm_vision_acuity(uint64_t params, uint64_t ram_mb, uint32_t *w, uint32_t *h);
/* The widest retina a workspace of this size may allocate. */
uint32_t sm_acuity_cap(uint64_t ram_mb);
/* Make the live retina at least w x h. Returns 0 on success, -1 if the
 * allocation failed (the old retina is left intact). */
int sm_retina_ensure(sm_brain *b, uint32_t w, uint32_t h);
void sm_retina_free(sm_brain *b);
/* Write the retina as the dashboard reads it: a small header, one byte of
 * luminance per cell, then one byte of contour energy per cell. */
int sm_retina_dump(sm_brain *b, const char *path);
/* Load a camera frame: w x h bytes of luminance, no image codec involved. */
int sm_retina_load_file(sm_brain *b, const char *path, uint32_t w, uint32_t h);
/* Rasterise a room into the retina. The caller then perceives it with a
 * preloaded frame, so the eye and the mind see the same pixels. */
int sm_scene_draw(sm_brain *b, const sm_scene *sc);
void sm_vision_ingest(sm_brain *b, float motion, float presence, float salience, float dx,
                      float dy, uint64_t face);
/* The single perceptual entry point: camera, screen or imagination all arrive
 * as one sm_frame. Practice frames never touch the companion's face anchor. */
void sm_see(sm_brain *b, const sm_frame *f);
/* One internal imagination cycle: synthesise a shape, see it, name it if it is
 * new. Runs beside the growth ticks and costs microseconds. */
void sm_vision_practice(sm_brain *b);
/* Recompute the continuous social gradient from the senses, the bond and the
 * seed's own values. Called after every perception; never a mode switch. */
void sm_social_update(sm_brain *b);
float sm_restraint(const sm_brain *b);
/* 0..1 multiplier the synthesiser applies so a cautious seed lowers its voice. */
float sm_voice_gain(const sm_brain *b);
/* True when restraint is high enough that the seed chooses not to initiate. */
int sm_wait_quiet(const sm_brain *b);
/* True when it has decided to stay completely hidden. */
int sm_hold_back(const sm_brain *b);
/* The seed describes what it senses in its own Mentalese-composed words. */
void sm_reflect_senses(const sm_brain *b, char *out, size_t cap);

/* ---- persistence -------------------------------------------------------- */
/* A sidecar core measures a live seed without being able to change its files:
 * it maps brain and cortex read-only (private copies) and never syncs. */
int sm_sidecar_mode(void);
int sm_brain_open(sm_brain **out, const char *path, uint64_t seed, int create);
void sm_brain_sync(sm_brain *b);
void sm_brain_close(sm_brain *b);
size_t sm_brain_footprint(const sm_brain *b);


/* ---- cortex: the expandable memory organ, dormant until womb exit --------- */
typedef struct sm_cortex sm_cortex;

sm_cortex *sm_cortex_open(const char *path, uint64_t seed, uint64_t max_bytes, int create);
void sm_cortex_close(sm_cortex *cx);
/* Detach the predictive core so a scale probe measures the organ alone. */
void sm_cortex_predict_off(sm_cortex *cx);
int sm_cortex_awake(const sm_cortex *cx);
int sm_cortex_activate(sm_cortex *cx);
int sm_cortex_learn(sm_cortex *cx, const char *text, const int *ids, int n);
int sm_cortex_learn_as(sm_cortex *cx, const char *text, const int *ids, int n,
                       const char *domain, int weight);
/* When set, ordinary (non-dialogue) reading also trains the speaking region,
 * so a seed that has learned to talk goes on to learn to read aloud. */
extern int sm_cortex_speak_reading;
/* A digested concept line: files its words under the "concepts" trunk and
 * trains the speaking (base) region only. This is the gate between reading
 * and speech: raw reading goes to the study region, concepts cross over. */
int sm_cortex_digest_learn(sm_cortex *cx, const char *text, int weight);
/* A batch of lessons for the speaking region: one accumulated gradient step
 * over all of them, so live reading and replay do not erase speech. */
int sm_cortex_batch_learn(sm_cortex *cx, const char *const *texts,
                          const int *weights, int n, int epochs);
uint64_t sm_cortex_predict_tokens(const sm_cortex *cx);
int sm_cortex_sleep(sm_cortex *cx);
int sm_cortex_set_max(sm_cortex *cx, uint64_t max_bytes);
int sm_cortex_save(sm_cortex *cx);
void sm_cortex_stats(const sm_cortex *cx, const sm_brain *b, char *out, size_t cap);
/* Branches that have grown inside the seven trunks, read from where the
 * concepts sit in the ball. Returns the total and fills `per_trunk`. */
int sm_cortex_branches(const sm_cortex *cx, const sm_brain *b, int *per_trunk, int n);
void sm_cortex_debt_counts(const sm_cortex *cx, uint32_t *nodes, uint64_t *learned,
                           uint64_t *pruned);
int sm_cortex_cluster_count(const sm_cortex *cx);
int sm_cortex_node_count(const sm_cortex *cx);
int sm_cortex_dormant_store(sm_cortex *cx, const sm_dormant_node *n);
int sm_cortex_dormant_probe(sm_cortex *cx, const sm_point *p, float radius,
                            sm_dormant_node *out);
int sm_cortex_dormant_dig(sm_cortex *cx, uint32_t salt, sm_dormant_node *out);
int sm_cortex_dormant_count(const sm_cortex *cx);
int sm_cortex_dormant_get(const sm_cortex *cx, int i, sm_dormant_node *out);
void sm_cortex_dormant_stats(const sm_cortex *cx, char *out, size_t cap);
int sm_cortex_pick(const sm_cortex *cx, uint32_t salt, char *label, size_t cap, uint32_t *ids,
                   int max_ids);

#endif /* SEED_CORE_H */
