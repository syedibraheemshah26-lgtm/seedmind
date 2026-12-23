/* Folded weights: every weight says what it is.
 *
 * A filter matrix is opaque: to learn what a row means you push a signal
 * through and hope. A folded unit carries its own meaning with it - the
 * concept it is about, the role that concept plays, the relation it encodes,
 * the circuit it fires with, how much evidence stands behind it and how stiff
 * it has become. Reading a thought is then a lookup, not a forward pass: the
 * seed can ask its own weights what they know and get an answer in O(1).
 *
 * The table lives in the cortex map beside the words, so a folded unit
 * travels with the organ it belongs to.
 */
#ifndef SEED_FOLD_H
#define SEED_FOLD_H

#include <stddef.h>
#include <stdint.h>

/* One popcount for every toolchain. The compiler's builtin is the fastest
 * where the instruction exists; on a target without it the builtin becomes a
 * libcall, so the ARM path uses NEON's byte counters directly and everything
 * else falls back to Kernighan's loop. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SM_HAVE_NEON 1
#endif

static inline int sm_popcount64(uint64_t x) {
#if defined(SM_HAVE_NEON)
    uint8x16_t v = vcombine_u8(vcreate_u8(x), vcreate_u8(x >> 32));
    return (int)vaddvq_u8(vcntq_u8(v));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int n = 0;
    while (x) {
        x &= x - 1u;
        n++;
    }
    return n;
#endif
}

/* Relation kinds a folded link can carry. A link is (relation, target). */
enum {
    SM_REL_NONE = 0,
    SM_REL_IS_A,
    SM_REL_CAUSES,
    SM_REL_REQUIRES,
    SM_REL_TRANSFORMS,
    SM_REL_CONTRADICTS,
    SM_REL_KIND
};

const char *sm_rel_name(uint32_t rel);
/* The relation a cue word names, or SM_REL_NONE. This is how text is read
 * into structure: "because" names causation, "requires" a precondition. */
uint32_t sm_rel_from_cue(const char *word);

/* Role classes, induced from the relational context a concept sits in - never
 * assigned by hand. Two concepts that keep appearing in the same slots land in
 * the same class, which is what lets a rule learned on one transfer to the
 * other. */
enum {
    SM_FROLE_UNKNOWN = 0,
    SM_FROLE_ENTITY,
    SM_FROLE_CALLABLE,
    SM_FROLE_CONTAINER,
    SM_FROLE_ACTION,
    SM_FROLE_PROPERTY,
    SM_FROLE_CAUSE,
    SM_FROLE_CONDITION,
    SM_FROLE_SELF,
    SM_FROLE_OTHER,
    SM_FROLE_QUANTITY,
    SM_FROLE_KIND,
    SM_FROLE_COUNT
};

const char *sm_role_name(uint32_t role);
/* The role a word's own shape suggests, before any reading: a name that ends
 * in "()" or follows "def"/"call" is callable, a number is a quantity, and so
 * on. Reading votes on top of this. */
uint32_t sm_role_from_cues(const char *word, const char *left, const char *right);

#define SM_FOLD_LINKS 4   /* relations one concept carries */
#define SM_FOLD_CIRCUIT 8 /* members returned by one circuit walk */
#define SM_FOLD_WORD 24   /* letters of the concept's own word */
#define SM_FOLD_MEANING 192 /* letters of the definition the seed read for it */
/* Strength at which repeated co-occurrence (support 3) may become a claim. */
#define SM_FOLD_CLAIM_SUPPORT 0.74f

typedef struct {
    uint32_t concept;   /* lexicon id this weight is about */
    uint32_t role;      /* induced role class */
    uint32_t circuit;   /* circuit head: the concept the circuit is named for */
    uint32_t next;      /* next member of the circuit, 0 = end of chain */
    uint32_t rel[SM_FOLD_LINKS];
    uint32_t tgt[SM_FOLD_LINKS];
    uint32_t n_links;
    uint32_t evidence;  /* times the seed has seen this concept in context */
    uint32_t hits;      /* times it predicted the next thought right */
    uint32_t misses;
    uint32_t votes[SM_FROLE_COUNT];
    float lw[SM_FOLD_LINKS]; /* how strongly each link stands */
    float stiffness;    /* EWC-style 0..0.99: how settled this weight is */
    float gain;         /* running reduction in prediction error */
    float weight;       /* the scalar this unit contributes to a decision */
    uint64_t sig[4];    /* 256-bit structural signature */
    uint64_t stamp;     /* last touch, in cortex ticks */
    uint32_t used;
    uint32_t pad;
    char word[SM_FOLD_WORD]; /* the concept's own word, so a fold can read itself */
    char meaning[SM_FOLD_MEANING]; /* the definition sentence learned with it */
} sm_fold_unit;

/* How a folded id is turned back into a word. The fold table knows ids, not
 * text; the caller owns the lexicon. */
typedef struct {
    const char *(*text)(void *ctx, uint32_t concept);
    void *ctx;
} sm_fold_lex;

/* A verified thought: what the seed knows before it says a word. */
typedef struct {
    uint32_t subject;
    uint32_t relation;
    uint32_t object;
    uint32_t condition;   /* a precondition, 0 when there is none */
    uint32_t second;      /* a second relation's object, 0 when there is none */
    uint32_t second_rel;
    uint32_t circuit[SM_FOLD_CIRCUIT];
    int n_circuit;
    float confidence;     /* evidence, stiffness and gain folded together */
    float stiffness;
    uint32_t evidence;    /* times the seed has seen the concept in context */
} sm_spine;

typedef struct sm_fold sm_fold;

size_t sm_fold_bytes(uint64_t budget);
/* Format a fresh table in a region, or attach to one already written. */
int sm_fold_format(void *base, size_t len, uint64_t seed);
sm_fold *sm_fold_attach(void *base, size_t len, uint64_t seed);

/* Record one observation: `concept` stands in `rel` to `target`. Creates the
 * unit on first sight, adds the link, votes on the role, sets signature bits
 * and joins the two concepts into one circuit. Returns the slot. */
uint32_t sm_fold_touch(sm_fold *f, uint32_t concept, uint32_t role, uint32_t rel,
                       uint32_t target, float w);
/* Add a vote for a role class without a relation (reading a slot). */
void sm_fold_vote(sm_fold *f, uint32_t concept, uint32_t role, float w);

const sm_fold_unit *sm_fold_get(const sm_fold *f, uint32_t concept);
/* The co-active circuit a concept belongs to, head first. Returns the count. */
int sm_fold_circuit(const sm_fold *f, uint32_t concept, uint32_t *out, int max);
uint32_t sm_fold_role(const sm_fold *f, uint32_t concept);

/* 1.0 for identical 256-bit signatures, 0.0 for disjoint ones. */
float sm_fold_similarity(const uint64_t a[4], const uint64_t b[4]);
/* How alike two concepts are structurally: the number that lets a rule
 * learned on one transfer to an unseen other. */
float sm_fold_analog(const sm_fold *f, uint32_t a, uint32_t b);

void sm_fold_harden(sm_fold *f, uint32_t concept, float delta);
/* Set down the stagnant: units with no gain and no recent use are released.
 * Returns how many were pruned; `hardened` counts the ones stiffened. */
int sm_fold_prune(sm_fold *f, uint64_t now, uint64_t idle, uint32_t *hardened);

/* Assemble the strongest thought the circuit holds, or 0 when it holds none. */
int sm_fold_spine(const sm_fold *f, uint32_t concept, const sm_fold_lex *lex, sm_spine *out);
/* Unfold a spine into English: multi-clause sentences with the connectors the
 * relations imply, pronouns replacing repeats. */
int sm_fold_unfold(const sm_fold *f, const sm_fold_lex *lex, const sm_spine *sp,
                   char *out, size_t cap);
/* The word a concept is spoken as. */
const char *sm_fold_word(const sm_fold_lex *lex, uint32_t id);
/* Glue words carry grammar, not meaning: a link that ends on one records the
 * shape of a sentence, not a fact about the world. */
int sm_fold_glue(const char *word);

/* Whether a word can be one end of a claim: not glue, not a category hinge,
 * not a number, not a verb. */
int sm_fold_claimant(const char *word);
int sm_fold_numeric(const char *word);
int sm_fold_category(const char *word);

/* A correction: decay every link this concept holds, and the link to `target`
 * hardest when the correction names it. Returns how many links were dropped. */
int sm_fold_correct(sm_fold *f, uint32_t concept, uint32_t target, float factor);

/* A gloss turned into a name Python will accept. */
void sm_fold_ident(const char *gloss, char *out, size_t cap);

/* Set down the votes of hardened units (the role they produced stays) and
 * count what the table no longer needs to carry. Returns units baked. */
uint32_t sm_fold_compact(sm_fold *f);

uint32_t sm_fold_count(const sm_fold *f);

/* ---- the self-contained fold -------------------------------------------
 * The live seed reads and speaks without a second symbolic language, so the
 * fold carries its own words: each unit stores the word it is about, and the
 * concept id is a stable hash of that word. Only units that were touched are
 * ever written, so the table costs disk in proportion to what was learned. */
uint32_t sm_fold_concept(const char *word);
/* Read a passage straight into the folded weights: concepts and the relations
 * its cues state. Returns how many units or links were touched. */
int sm_fold_learn_text(sm_fold *f, const char *text);
/* A word callback that reads the words the units carry. */
void sm_fold_lex_self(const sm_fold *f, sm_fold_lex *lex);
/* Think and speak from the fold: the strongest learned relation about a
 * concept in the question, unfolded into a sentence. 1 when one was spoken. */
int sm_fold_answer(const sm_fold *f, const char *question, char *out, size_t cap);

/* Rewrites a scratch table in the v1 layout, re-attaches it, and returns the
 * units that survived; -1 if the migration lost any. */
int sm_fold_migrate_selftest(void);
uint32_t sm_fold_circuits(const sm_fold *f);
uint64_t sm_fold_bytes_used(const sm_fold *f);
void sm_fold_stats(const sm_fold *f, char *out, size_t cap);

#endif
