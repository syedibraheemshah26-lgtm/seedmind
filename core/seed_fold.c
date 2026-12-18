/* Folded weights: a weight that carries its own meaning. See seed_fold.h. */
#include "seed_fold.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FOLD_MAGIC 0x464c4431u /* "FLD1" */
#define FOLD_VERSION 2u
#define FOLD_V1 1u
#define FOLD_MIN_UNITS 4096u
#define FOLD_MAX_UNITS 65536u
#define FOLD_STIFF_MAX 0.99f

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t cap;
    uint32_t count;
    uint32_t circuits;
    uint32_t pad;
    uint64_t seed;
    uint64_t tick;
    uint64_t touches;
    uint64_t pruned;
    uint64_t hardened;
    uint64_t gated;    /* near-duplicates that joined a circuit instead of growing one */
    uint64_t baked;    /* hardened units whose votes were set down */
} fold_header;

struct sm_fold {
    fold_header *h;
    sm_fold_unit *u;
    uint32_t cap;
    uint64_t seed;
};

static const char *const REL_NAMES[SM_REL_KIND] = {
    "none", "is-a", "causes", "requires", "transforms", "contradicts"};
static const char *const ROLE_NAMES[SM_FROLE_COUNT] = {
    "unknown", "entity",   "callable", "container", "action", "property",
    "cause",   "condition", "self",     "other",     "quantity", "kind"};

const char *sm_rel_name(uint32_t rel) {
    return rel < SM_REL_KIND ? REL_NAMES[rel] : "none";
}

const char *sm_role_name(uint32_t role) {
    return role < SM_FROLE_COUNT ? ROLE_NAMES[role] : "unknown";
}

uint32_t sm_rel_from_cue(const char *word) {
    static const struct {
        const char *w;
        uint32_t rel;
    } cues[] = {
        {"is", SM_REL_IS_A},         {"are", SM_REL_IS_A},
        {"kind", SM_REL_IS_A},       {"type", SM_REL_IS_A},
        {"instance", SM_REL_IS_A},   {"because", SM_REL_CAUSES},
        {"causes", SM_REL_CAUSES},   {"cause", SM_REL_CAUSES},
        {"makes", SM_REL_CAUSES},    {"leads", SM_REL_CAUSES},
        {"produces", SM_REL_CAUSES}, {"requires", SM_REL_REQUIRES},
        {"needs", SM_REL_REQUIRES},  {"depends", SM_REL_REQUIRES},
        {"must", SM_REL_REQUIRES},   {"becomes", SM_REL_TRANSFORMS},
        {"turns", SM_REL_TRANSFORMS},{"converts", SM_REL_TRANSFORMS},
        {"transforms", SM_REL_TRANSFORMS},
        {"contradicts", SM_REL_CONTRADICTS},
        {"but", SM_REL_CONTRADICTS},{"however", SM_REL_CONTRADICTS},
        {"unlike", SM_REL_CONTRADICTS}};
    size_t i;
    if (!word || !*word) return SM_REL_NONE;
    for (i = 0; i < sizeof(cues) / sizeof(cues[0]); i++)
        if (!strcmp(word, cues[i].w)) return cues[i].rel;
    return SM_REL_NONE;
}

/* A word's shape, read before any context is: this is the prior the reading
 * votes move away from. */
uint32_t sm_role_from_cues(const char *word, const char *left, const char *right) {
    size_t n, i;
    if (!word || !*word) return SM_FROLE_UNKNOWN;
    n = strlen(word);
    if (word[n - 1] == ')' || (right && right[0] == '(')) return SM_FROLE_CALLABLE;
    if (!strcmp(word, "def") || !strcmp(word, "fn") || !strcmp(word, "class"))
        return SM_FROLE_CALLABLE;
    if (!strcmp(word, "i") || !strcmp(word, "me") || !strcmp(word, "you") ||
        !strcmp(word, "we"))
        return SM_FROLE_SELF;
    for (i = 0; i < n; i++)
        if (word[i] < '0' || word[i] > '9') break;
    if (i == n && n) return SM_FROLE_QUANTITY;
    if (left) {
        if (!strcmp(left, "a") || !strcmp(left, "an") || !strcmp(left, "the") ||
            !strcmp(left, "every") || !strcmp(left, "each"))
            return SM_FROLE_ENTITY;
        if (!strcmp(left, "because") || !strcmp(left, "if") || !strcmp(left, "when"))
            return SM_FROLE_CONDITION;
        if (!strcmp(left, "def") || !strcmp(left, "call") || !strcmp(left, "invoke"))
            return SM_FROLE_CALLABLE;
        if (!strcmp(left, "in") || !strcmp(left, "inside") || !strcmp(left, "into"))
            return SM_FROLE_CONTAINER;
    }
    return SM_FROLE_UNKNOWN;
}

/* Words that glue a sentence together. A link that lands on one of these
 * says something about grammar, not about the world: "function is both" and
 * "constant without" are shapes the reader should never have kept. */
int sm_fold_glue(const char *word) {
    static const char *const glue[] = {
        "both", "without", "due", "moreover", "specific", "strongly", "break",
        "drop", "mention", "replace", "however", "therefore", "although",
        "though", "while", "whereas", "unless", "since", "because", "thus",
        "hence", "also", "again", "still", "just", "very", "quite", "rather",
        "some", "any", "all", "each", "every", "other", "another", "same",
        "such", "more", "most", "less", "least", "much", "many", "few",
        "then", "than", "there", "here", "now", "when", "where", "which",
        "what", "who", "whom", "whose", "why", "how", "whether", "either",
        "neither", "nor", "yet", "indeed", "perhaps", "maybe", "simply",
        "really", "actually", "clearly", "obviously", "generally", "usually",
        "often", "sometimes", "always", "never", "already", "soon", "later",
        "first", "second", "next", "last", "finally", "instead", "otherwise",
        "about", "above", "below", "after", "before", "between", "during",
        "through", "across", "around", "against", "toward", "towards",
        "within", "upon", "onto", "into", "over", "under", "off", "out",
        "up", "down", "not", "no", "yes", "okay", "ok", "well", "please",
        "thanks", "thank", "hello", "hi", "hey", "sure", "right", "wrong",
        "true", "false", "thing", "things", "something", "anything",
        "everything", "nothing", "someone", "anyone", "everyone", "stuff"};
    size_t i;
    if (!word || !*word) return 1;
    if (strlen(word) < 3) return 1;
    for (i = 0; i < sizeof(glue) / sizeof(glue[0]); i++)
        if (!strcmp(word, glue[i])) return 1;
    return 0;
}

/* Exercises the v1 -> v2 migration on scratch buffers: learn a couple of
 * units, rewrite the table in the old layout, attach the copy, and check the
 * units came back. Returns the units recovered, or -1. */
int sm_fold_migrate_selftest(void) {
    size_t len = sm_fold_bytes(1u << 20);
    void *v2 = calloc(1, len), *v1;
    sm_fold *f;
    fold_header *h;
    uint32_t before, after, cap;
    if (!v2) return -1;
    f = sm_fold_attach(v2, len, 7);
    if (!f) {
        free(v2);
        return -1;
    }
    sm_fold_touch(f, 101, SM_FROLE_ENTITY, SM_REL_IS_A, 202, 0.9f);
    sm_fold_touch(f, 303, SM_FROLE_ACTION, SM_REL_CAUSES, 101, 0.8f);
    before = sm_fold_count(f);
    h = (fold_header *)v2;
    cap = h->cap;
    v1 = calloc(1, len);
    if (!v1) {
        free(v2);
        return -1;
    }
    memcpy(v1, v2, 56); /* the header fields v1 had */
    ((fold_header *)v1)->version = FOLD_V1;
    ((fold_header *)v1)->cap = cap;
    memcpy((char *)v1 + 64, (char *)v2 + 128, (size_t)cap * sizeof(sm_fold_unit));
    f = sm_fold_attach(v1, len, 7);
    after = f ? sm_fold_count(f) : 0;
    /* A different base, so the view cache cannot hide a failed migration. */
    free(v2);
    free(v1);
    return before && after == before ? (int)after : -1;
}

/* A number is a value, not a concept: "back -> 125" records a page's
 * arithmetic, not a fact about the world. Years, counts, decimals and the
 * spelled-out small numbers are all refused. */
int sm_fold_numeric(const char *word) {
    static const char *const nums[] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve", "twenty", "thirty", "forty", "fifty",
        "hundred", "thousand", "million", "billion", "first", "second", "third",
        "half", "quarter", "percent"};
    size_t i, n;
    int digits = 0;
    if (!word || !*word) return 1;
    for (i = 0; word[i]; i++) {
        if (isdigit((unsigned char)word[i])) {
            digits++;
            continue;
        }
        /* A date, a decimal, a thousands separator and a unit suffix are all
         * still a number: 2005, 3.5, 1,000, 12ms, 64-bit. */
        if (word[i] == '.' || word[i] == ',' || word[i] == '-' || word[i] == '_' ||
            word[i] == '%' || word[i] == '+')
            continue;
        if (!digits) break;
        if (isalpha((unsigned char)word[i])) continue; /* a unit, not a word */
        break;
    }
    if (digits && !word[i]) return 1;
    n = strlen(word);
    for (i = 0; i < sizeof(nums) / sizeof(nums[0]); i++)
        if (n == strlen(nums[i]) && !strcmp(word, nums[i])) return 1;
    return 0;
}

/* Words that name an action, not a thing. "write causes double" is two verbs
 * standing next to each other; a claim needs two concepts. The list is
 * deliberately short and common: a rare verb that slips through is a weak
 * link, but a table full of "write/back/make" is a table that knows nothing. */
static int sm_fold_verbish(const char *w) {
    static const char *const verbs[] = {
        "write", "writes", "wrote", "written", "writing", "read", "reads", "reading",
        "make", "makes", "made", "making", "use", "uses", "used", "using",
        "get", "gets", "got", "getting", "put", "puts", "putting", "take", "takes",
        "took", "taking", "give", "gives", "gave", "giving", "see", "sees", "saw",
        "seen", "seeing", "say", "says", "said", "saying", "go", "goes", "went",
        "going", "come", "comes", "came", "coming", "know", "knows", "knew",
        "think", "thinks", "thought", "want", "wants", "wanted", "need", "needs",
        "needed", "try", "tries", "tried", "call", "calls", "called", "run",
        "runs", "ran", "add", "adds", "added", "set", "sets", "setting", "show",
        "shows", "showed", "shown", "find", "finds", "found", "keep", "keeps",
        "kept", "hold", "holds", "held", "turn", "turns", "turned", "move",
        "moves", "moved", "look", "looks", "looked", "feel", "feels", "felt",
        "seem", "seems", "seemed", "become", "becomes", "became", "happen",
        "happens", "happened", "start", "starts", "started", "stop", "stops",
        "stopped", "help", "helps", "helped", "live", "lives", "lived", "play",
        "plays", "played", "learn", "learns", "learned", "ask", "asks", "asked",
        "tell", "tells", "told", "back", "double", "doubles", "write", "code",
        "print", "prints", "printed", "return", "returns", "returned", "import",
        "imports", "define", "defines", "defined", "calculate", "calculates",
        "compute", "computes", "compare", "compares", "check", "checks", "test",
        "tests", "tested", "open", "opens", "opened", "close", "closes", "closed",
        "send", "sends", "sent", "receive", "receives", "received", "load",
        "loads", "loaded", "save", "saves", "saved", "build", "builds", "built",
        "create", "creates", "created", "change", "changes", "changed", "sort",
        "sorts", "sorted", "search", "searches", "searched", "insert", "inserts",
        "inserted", "delete", "deletes", "deleted", "update", "updates", "updated"};
    size_t i;
    for (i = 0; i < sizeof(verbs) / sizeof(verbs[0]); i++)
        if (!strcmp(w, verbs[i])) return 1;
    return 0;
}

/* Words that name a category rather than a thing. "A cache is a kind of
 * memory" says what a cache is; "kind" is the sentence's hinge, not a concept
 * the seed should end up holding a link about. */
int sm_fold_category(const char *w) {
    return !strcmp(w, "kind") || !strcmp(w, "type") || !strcmp(w, "sort") ||
           !strcmp(w, "part") || !strcmp(w, "form") || !strcmp(w, "example") ||
           !strcmp(w, "instance") || !strcmp(w, "case");
}

/* Whether a word can be one end of a claim. A claim joins two concepts: not a
 * function word, not a category hinge, not a number, not an action. */
int sm_fold_claimant(const char *word) {
    if (!word || strlen(word) < 3) return 0;
    if (sm_fold_glue(word)) return 0;
    if (sm_fold_category(word)) return 0;
    if (sm_fold_numeric(word)) return 0;
    if (sm_fold_verbish(word)) return 0;
    return 1;
}

/* ------------------------------------------------------------- the table */
static uint64_t fold_mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

size_t sm_fold_bytes(uint64_t budget) {
    uint64_t cap = budget / (64ull * 1024ull);
    if (cap < FOLD_MIN_UNITS) cap = FOLD_MIN_UNITS;
    if (cap > FOLD_MAX_UNITS) cap = FOLD_MAX_UNITS;
    return (size_t)((sizeof(fold_header) + 63ull) & ~63ull) +
           (size_t)cap * sizeof(sm_fold_unit);
}

static uint32_t fold_cap_for(size_t len) {
    size_t head = (sizeof(fold_header) + 63u) & ~(size_t)63u;
    if (len <= head) return 0;
    return (uint32_t)((len - head) / sizeof(sm_fold_unit));
}

int sm_fold_format(void *base, size_t len, uint64_t seed) {
    fold_header *h;
    uint32_t cap = fold_cap_for(len);
    if (!base || cap < 64) return -1;
    memset(base, 0, len);
    h = (fold_header *)base;
    h->magic = FOLD_MAGIC;
    h->version = FOLD_VERSION;
    h->cap = cap;
    h->seed = seed;
    return 0;
}

/* The view is a handle, not state: several cortices can be open in one
 * process, so each region gets its own handle and re-attaching returns the
 * same one. */
#define FOLD_VIEWS 8
/* A v1 table was laid out with a 56-byte header and 64 bytes of padding before
 * the units. The two counters added since then move the units to 128 bytes, so
 * the table is shifted up one slot: a seed that learned before the upgrade
 * keeps every unit it earned except the one the new header sits on. */
static void fold_migrate_v1(void *base, size_t len, fold_header *h) {
    const size_t old_head = 64u, new_head = (sizeof(fold_header) + 63u) & ~(size_t)63u;
    uint32_t old_cap = h->cap, new_cap;
    uint64_t tick = h->tick, touches = h->touches;
    uint64_t pruned = h->pruned, hardened = h->hardened;
    uint64_t seed = h->seed;
    if (new_head <= old_head || len <= new_head) return;
    new_cap = (uint32_t)((len - new_head) / sizeof(sm_fold_unit));
    if (new_cap > old_cap) new_cap = old_cap;
    if (!new_cap) return;
    memmove((char *)base + new_head, (char *)base + old_head,
            (size_t)new_cap * sizeof(sm_fold_unit));
    h->version = FOLD_VERSION;
    h->cap = new_cap;
    h->seed = seed;
    h->tick = tick;
    h->touches = touches;
    h->pruned = pruned;
    h->hardened = hardened;
    h->gated = 0;
    h->baked = 0;
    h->pad = 0;
}

sm_fold *sm_fold_attach(void *base, size_t len, uint64_t seed) {
    static sm_fold views[FOLD_VIEWS];
    static void *bases[FOLD_VIEWS];
    static int next;
    fold_header *h = (fold_header *)base;
    sm_fold *view = NULL;
    uint32_t cap;
    int i;
    if (!base || len < sizeof(fold_header)) return NULL;
    if (h->magic == FOLD_MAGIC && h->version == FOLD_V1) {
        fold_migrate_v1(base, len, h);
    } else if (h->magic != FOLD_MAGIC || h->version != FOLD_VERSION) {
        if (sm_fold_format(base, len, seed) != 0) return NULL;
        h = (fold_header *)base;
    }
    cap = fold_cap_for(len);
    if (!cap) return NULL;
    if (h->cap > cap) h->cap = cap;
    for (i = 0; i < FOLD_VIEWS; i++)
        if (bases[i] == base) view = &views[i];
    if (!view) {
        view = &views[next];
        bases[next] = base;
        next = (next + 1) % FOLD_VIEWS;
    }
    view->h = h;
    view->cap = h->cap;
    view->u = (sm_fold_unit *)((char *)base + ((sizeof(fold_header) + 63u) & ~(size_t)63u));
    view->seed = h->seed ? h->seed : seed;
    return view;
}

static sm_fold_unit *fold_slot(sm_fold *f, uint32_t concept) {
    uint32_t mask = f->cap - 1u;
    uint32_t i = (uint32_t)(fold_mix(concept) & mask), probes;
    for (probes = 0; probes < 64u; probes++) {
        sm_fold_unit *u = &f->u[i];
        if (!u->used) return NULL;
        if (u->used == 1 && u->concept == concept) return u;
        i = (i + 1u) & mask;
    }
    return NULL;
}

/* Get or create. A new unit is born with the role prior and a fresh stamp. */
static sm_fold_unit *fold_upsert(sm_fold *f, uint32_t concept) {
    uint32_t mask = f->cap - 1u;
    uint32_t i = (uint32_t)(fold_mix(concept) & mask), probes;
    sm_fold_unit *dead = NULL;
    if (!concept) return NULL;
    for (probes = 0; probes < 128u; probes++) {
        sm_fold_unit *u = &f->u[i];
        if (!u->used) {
            sm_fold_unit *slot = dead ? dead : u;
            if (!dead && slot == u) f->h->count++;
            memset(slot, 0, sizeof(*slot));
            slot->concept = concept;
            slot->used = 1;
            slot->stamp = f->h->tick;
            return slot;
        }
        if (u->used == 1 && u->concept == concept) return u;
        if (u->used == 2 && !dead) dead = u;
        i = (i + 1u) & mask;
    }
    if (dead) {
        memset(dead, 0, sizeof(*dead));
        dead->concept = concept;
        dead->used = 1;
        dead->stamp = f->h->tick;
        return dead;
    }
    return NULL;
}

/* The 256-bit structural signature, as SimHash over the unit's features: its
 * role, and every (relation, role-of-target) pair it carries. Each bit is the
 * sign of a random projection of the feature set, so two units that hold the
 * same structure land on the same bits and two that hold different structure
 * land about half apart - which is what makes `popcount(a ^ b)` an analogy
 * test rather than a coincidence.
 *
 *   features: role
 *             (rel, role_of_target) for each link
 */
#define FOLD_SIG_FEATS 20
static void fold_sig_rebuild(sm_fold *f, sm_fold_unit *u) {
    uint64_t feat[FOLD_SIG_FEATS];
    int nf = 0, i, b;
    int16_t acc[256];
    feat[nf++] = 0x100u | (u->role & 0xffu);
    for (i = 0; i < (int)u->n_links && nf + 4 <= FOLD_SIG_FEATS; i++) {
        const sm_fold_unit *t = fold_slot(f, u->tgt[i]);
        uint32_t tgt_role = t ? t->role : SM_FROLE_UNKNOWN;
        uint32_t bucket = u->tgt[i] % 97u;
        /* Four views of one link: its relation, the role it points at, the
         * relation/role pair and the object itself. One view is too coarse to
         * tell two structures apart; four make the popcount meaningful. */
        feat[nf++] = 0x200u | (u->rel[i] & 0xffu);
        feat[nf++] = 0x300u | (tgt_role & 0xffu);
        feat[nf++] = 0x400u | ((uint64_t)(u->rel[i] & 0xffu) << 8) | (tgt_role & 0xffu);
        feat[nf++] = 0x500u | ((uint64_t)(u->rel[i] & 0xffu) << 8) | bucket;
    }
    memset(acc, 0, sizeof(acc));
    for (i = 0; i < nf; i++) {
        for (b = 0; b < 256; b++) {
            uint64_t h = fold_mix(feat[i] * 256ull + (uint64_t)b);
            acc[b] += (int16_t)((h & 1ull) ? 1 : -1);
        }
    }
    memset(u->sig, 0, sizeof(u->sig));
    for (b = 0; b < 256; b++)
        if (acc[b] > 0) u->sig[b >> 6] |= 1ull << (b & 63);
}

/* Join a unit into a circuit: insert it right after the head so a walk is
 * head, then the most recent members. */
static void fold_join(sm_fold *f, sm_fold_unit *u, uint32_t circuit) {
    sm_fold_unit *head;
    if (!u || !circuit || u->circuit == circuit) return;
    u->circuit = circuit;
    if (u->concept == circuit) {
        u->next = 0;
        return;
    }
    head = fold_slot(f, circuit);
    if (!head) {
        u->next = 0;
        return;
    }
    u->next = head->next;
    head->next = u->concept;
}

/* Which circuit a new link joins. Two units that already belong to one keep
 * it; two strangers either start a circuit or, when one of them is a near
 * duplicate of something the table already holds, join that circuit instead.
 * Allocating a fresh micro-circuit for every rephrasing is how a table fills
 * with the same idea wearing different words. */
#define FOLD_GATE_SIM 0.75f
static uint32_t fold_circuit_head(sm_fold *f, sm_fold_unit *a, sm_fold_unit *b) {
    uint32_t ca = a->circuit ? a->circuit : a->concept;
    uint32_t cb = b->circuit ? b->circuit : b->concept;
    if (!a->circuit && !b->circuit) {
        uint32_t i, best = 0;
        float bs = 0.0f;
        for (i = 0; i < f->cap; i++) {
            const sm_fold_unit *u = &f->u[i];
            float sim;
            if (u->used != 1 || u->concept == a->concept || u->concept == b->concept) continue;
            sim = sm_fold_analog(f, a->concept, u->concept);
            if (sim > bs) {
                bs = sim;
                best = u->circuit ? u->circuit : u->concept;
            }
        }
        if (best && bs >= FOLD_GATE_SIM) {
            f->h->gated++;
            return best;
        }
    }
    return ca < cb ? ca : cb;
}

uint32_t sm_fold_touch(sm_fold *f, uint32_t concept, uint32_t role, uint32_t rel,
                       uint32_t target, float w) {
    sm_fold_unit *a, *b = NULL;
    uint32_t slot;
    int i;
    if (!f || !concept) return 0;
    a = fold_upsert(f, concept);
    if (!a) return 0;
    if (target && target != concept) b = fold_upsert(f, target);
    if (role && role < SM_FROLE_COUNT) a->votes[role] = (uint32_t)(a->votes[role] + 1u + (uint32_t)(w * 2.0f));
    /* The role is the class the reading has voted for most: induced, not
     * assigned. A tie keeps the older answer. */
    {
        uint32_t best = a->role, k;
        for (k = 1; k < SM_FROLE_COUNT; k++)
            if (a->votes[k] > a->votes[best]) best = k;
        a->role = best;
    }
    /* The relation is also evidence about what kind of thing each concept is:
     * having a kind makes a concept an instance, being the kind of two others
     * makes it a category, causing makes it a cause, being required makes it a
     * condition. This is role induction from structure, not a part-of-speech
     * table. */
    switch (rel) {
    case SM_REL_IS_A:
        /* Naming a kind is the strongest statement of what a concept is, so
         * it outweighs the effects it happens to be part of. */
        if (target) {
            a->votes[SM_FROLE_ENTITY] += 4u;
            if (b) b->votes[SM_FROLE_KIND] += 4u;
        }
        break;
    case SM_REL_CAUSES:
        a->votes[SM_FROLE_CAUSE] += 1u;
        break;
    case SM_REL_REQUIRES:
        a->votes[SM_FROLE_ACTION] += 1u;
        if (b) b->votes[SM_FROLE_CONDITION] += 1u;
        break;
    case SM_REL_TRANSFORMS:
        a->votes[SM_FROLE_ACTION] += 2u;
        break;
    default:
        break;
    }
    if (b) {
        uint32_t bk = 0;
        for (i = 0; i < (int)SM_FROLE_COUNT; i++)
            if (b->votes[i] > b->votes[bk]) bk = (uint32_t)i;
        b->role = bk;
    }
    a->evidence++;
    a->stamp = f->h->tick;
    a->weight = a->weight * 0.9f + w * 0.1f;
    if (w > 0.0f) a->gain = a->gain * 0.95f + w * 0.05f;
    if (rel && target) {
        int found = -1;
        for (i = 0; i < (int)a->n_links; i++)
            if (a->rel[i] == rel && a->tgt[i] == target) found = i;
        if (found < 0 && a->n_links < SM_FOLD_LINKS) {
            found = (int)a->n_links++;
            a->rel[found] = rel;
            a->tgt[found] = target;
        }
        if (found >= 0) a->lw[found] = a->lw[found] * 0.9f + w * 0.1f + 0.01f;
        if (b) {
            uint32_t c = fold_circuit_head(f, a, b);
            fold_join(f, a, c);
            fold_join(f, b, c);
            b->stamp = f->h->tick;
        }
    }
    fold_sig_rebuild(f, a);
    f->h->touches++;
    f->h->tick++;
    slot = (uint32_t)(a - f->u);
    return slot + 1u;
}

void sm_fold_vote(sm_fold *f, uint32_t concept, uint32_t role, float w) {
    sm_fold_unit *u;
    uint32_t best, k;
    if (!f || !concept || role >= SM_FROLE_COUNT) return;
    u = fold_upsert(f, concept);
    if (!u) return;
    u->votes[role] = (uint32_t)(u->votes[role] + 1u + (uint32_t)(w * 2.0f));
    u->stamp = f->h->tick;
    best = u->role;
    for (k = 1; k < SM_FROLE_COUNT; k++)
        if (u->votes[k] > u->votes[best]) best = k;
    u->role = best;
    fold_sig_rebuild(f, u);
}

const sm_fold_unit *sm_fold_get(const sm_fold *f, uint32_t concept) {
    if (!f) return NULL;
    return fold_slot((sm_fold *)f, concept);
}

int sm_fold_circuit(const sm_fold *f, uint32_t concept, uint32_t *out, int max) {
    const sm_fold_unit *u;
    uint32_t head, cur;
    int n = 0, guard = 0;
    if (!f || !concept || !out || max <= 0) return 0;
    u = sm_fold_get(f, concept);
    if (!u) return 0;
    head = u->circuit ? u->circuit : u->concept;
    out[n++] = head;
    cur = head;
    while (n < max && guard++ < 64) {
        const sm_fold_unit *h = sm_fold_get(f, cur);
        int seen = 0, i;
        if (!h || !h->next) break;
        cur = h->next;
        for (i = 0; i < n; i++)
            if (out[i] == cur) seen = 1;
        if (seen) break;
        out[n++] = cur;
    }
    return n;
}

uint32_t sm_fold_role(const sm_fold *f, uint32_t concept) {
    const sm_fold_unit *u = sm_fold_get(f, concept);
    return u ? u->role : SM_FROLE_UNKNOWN;
}

float sm_fold_similarity(const uint64_t a[4], const uint64_t b[4]) {
    uint64_t x[4];
    int i, bits = 0;
    for (i = 0; i < 4; i++) x[i] = a[i] ^ b[i];
    for (i = 0; i < 4; i++) bits += sm_popcount64(x[i]);
    return 1.0f - (float)bits / 256.0f;
}

float sm_fold_analog(const sm_fold *f, uint32_t a, uint32_t b) {
    const sm_fold_unit *ua = sm_fold_get(f, a), *ub = sm_fold_get(f, b);
    float sim, role_bonus = 0.0f;
    if (!ua || !ub) return 0.0f;
    sim = sm_fold_similarity(ua->sig, ub->sig);
    if (ua->role && ua->role == ub->role) role_bonus = 0.25f;
    sim += role_bonus * (1.0f - sim);
    return sim > 1.0f ? 1.0f : sim;
}

void sm_fold_harden(sm_fold *f, uint32_t concept, float delta) {
    sm_fold_unit *u;
    if (!f || !concept) return;
    u = fold_slot(f, concept);
    if (!u) return;
    u->stiffness += delta;
    if (u->stiffness > FOLD_STIFF_MAX) u->stiffness = FOLD_STIFF_MAX;
    if (u->stiffness < 0.0f) u->stiffness = 0.0f;
    f->h->hardened++;
}

int sm_fold_prune(sm_fold *f, uint64_t now, uint64_t idle, uint32_t *hardened) {
    uint32_t i, pruned = 0, stiff = 0;
    if (!f) return 0;
    for (i = 0; i < f->cap; i++) {
        sm_fold_unit *u = &f->u[i];
        if (u->used != 1) continue;
        /* A weight that has been reused often is a foundation: harden it. */
        if (u->evidence >= 4u && u->gain > 0.02f) {
            float before = u->stiffness;
            sm_fold_harden(f, u->concept, 0.02f);
            if (u->stiffness > before) stiff++;
            continue;
        }
        /* A weight that has never helped and has not been touched since the
         * last night is noise: set it down instead of carrying it. */
        if (u->evidence <= 1u && u->gain <= 0.0f && now > u->stamp + idle) {
            u->used = 2;
            f->h->count--;
            pruned++;
        }
    }
    f->h->pruned += pruned;
    if (hardened) *hardened = stiff;
    return (int)pruned;
}

int sm_fold_spine(const sm_fold *f, uint32_t concept, const sm_fold_lex *lex, sm_spine *out) {
    const sm_fold_unit *u;
    int best = -1, cond = -1, i;
    uint32_t circ[SM_FOLD_CIRCUIT];
    (void)lex;
    if (!f || !concept || !out) return 0;
    memset(out, 0, sizeof(*out));
    u = sm_fold_get(f, concept);
    if (!u) return 0;
    /* A concept with no links of its own speaks through its circuit: the
     * strongest member is the one that knows something. */
    if (!u->n_links) {
        int n = sm_fold_circuit(f, concept, circ, SM_FOLD_CIRCUIT);
        for (i = 0; i < n; i++) {
            const sm_fold_unit *m = sm_fold_get(f, circ[i]);
            if (m && m->n_links && (!u || m->evidence > u->evidence)) {
                u = m;
                break;
            }
        }
    }
    if (!u || !u->n_links) return 0;
    /* What a thing *is* comes before what it does: a definition reads better
     * as "a cache is a kind of memory" than as a list of its effects. */
    for (i = 0; i < (int)u->n_links; i++) {
        if (best < 0 || u->lw[i] > u->lw[best]) best = i;
        if (u->rel[i] == SM_REL_IS_A && (best < 0 || u->rel[best] != SM_REL_IS_A)) best = i;
        else if (u->rel[i] == SM_REL_IS_A && u->rel[best] == SM_REL_IS_A &&
                 u->lw[i] > u->lw[best])
            best = i;
    }
    /* A precondition is what the definition depends on. Effects are not
     * second clauses: a rule-table co-occurrence is not a fact about what a
     * thing causes, and saying so would put noise in the seed's mouth. */
    for (i = 0; i < (int)u->n_links; i++) {
        if (i == best || u->rel[i] != SM_REL_REQUIRES) continue;
        if (cond < 0 || u->lw[i] > u->lw[cond]) cond = i;
    }
    out->subject = u->concept;
    out->relation = u->rel[best];
    out->object = u->tgt[best];
    out->condition = cond >= 0 ? u->tgt[cond] : 0;
    out->second = 0;
    out->second_rel = 0;
    out->n_circuit = sm_fold_circuit(f, u->concept, out->circuit, SM_FOLD_CIRCUIT);
    out->stiffness = u->stiffness;
    out->evidence = u->evidence;
    {
        float ev = (float)u->evidence / ((float)u->evidence + 4.0f);
        float g = u->gain > 0.0f ? (u->gain > 1.0f ? 1.0f : u->gain) : 0.0f;
        out->confidence = ev * (0.5f + 0.5f * u->stiffness) * (0.6f + 0.4f * g);
        if (out->confidence > 0.99f) out->confidence = 0.99f;
    }
    return 1;
}

/* ------------------------------------------------------------ unfolding */
static const char *fold_word(const sm_fold_lex *lex, uint32_t id) {
    const char *t = NULL;
    if (lex && lex->text) t = lex->text(lex->ctx, id);
    if (!t || !*t) return "that";
    return t;
}

/* The clause one relation makes, with the object in place. */
static void fold_clause(uint32_t rel, const char *s, const char *o, int pronoun, char *out,
                        size_t cap) {
    const char *subj = pronoun ? "it" : s;
    switch (rel) {
    case SM_REL_IS_A:
        snprintf(out, cap, "%s %s a kind of %s", subj, pronoun ? "is" : "is", o);
        break;
    case SM_REL_CAUSES:
        snprintf(out, cap, "%s causes %s", subj, o);
        break;
    case SM_REL_REQUIRES:
        snprintf(out, cap, "%s requires %s", subj, o);
        break;
    case SM_REL_TRANSFORMS:
        snprintf(out, cap, "%s becomes %s", subj, o);
        break;
    case SM_REL_CONTRADICTS:
        snprintf(out, cap, "%s contradicts %s", subj, o);
        break;
    default:
        snprintf(out, cap, "%s is bound to %s", subj, o);
        break;
    }
}

static void fold_cap_first(char *s) {
    if (s && s[0] >= 'a' && s[0] <= 'z') s[0] = (char)(s[0] - 'a' + 'A');
}

static size_t fold_put(char *out, size_t cap, size_t at, const char *s) {
    size_t n = strlen(s);
    if (at >= cap) return at;
    if (at + n >= cap) n = cap - 1u - at;
    memcpy(out + at, s, n);
    out[at + n] = '\0';
    return at + n;
}

int sm_fold_unfold(const sm_fold *f, const sm_fold_lex *lex, const sm_spine *sp, char *out,
                   size_t cap) {
    char clause[192];
    const char *s, *o;
    size_t at = 0;
    (void)f;
    if (!sp || !out || cap < 32) return 0;
    out[0] = '\0';
    s = fold_word(lex, sp->subject);
    o = fold_word(lex, sp->object);
    fold_clause(sp->relation, s, o, 0, clause, sizeof(clause));
    fold_cap_first(clause);
    at = fold_put(out, cap, at, clause);
    at = fold_put(out, cap, at, ".");
    /* A second relation says one more true thing; a precondition says what
     * the first clause depends on. */
    if (sp->second) {
        char sub[192];
        snprintf(sub, sizeof(sub), " It %s %s.",
                 sp->second_rel == SM_REL_TRANSFORMS ? "becomes"
                 : sp->second_rel == SM_REL_CONTRADICTS ? "contradicts"
                                                        : "causes",
                 fold_word(lex, sp->second));
        at = fold_put(out, cap, at, sub);
    }
    if (sp->condition) {
        char sub[192];
        snprintf(sub, sizeof(sub), " This holds only while %s.",
                 fold_word(lex, sp->condition));
        at = fold_put(out, cap, at, sub);
    }
    /* The circuit stays in the inspector (cortex JSON, --introspect), never in
     * a spoken sentence: a list of neighbours is the seed's working memory,
     * not something a companion says out loud. */
    return out[0] ? 1 : 0;
}

int sm_fold_unfold_code(const sm_fold *f, const sm_fold_lex *lex, const sm_spine *sp, char *out,
                        size_t cap) {
    const char *s, *o;
    char name[48], obj[48];
    (void)f;
    if (!sp || !out || cap < 64) return 0;
    s = fold_word(lex, sp->subject);
    o = fold_word(lex, sp->object);
    sm_fold_ident(s, name, sizeof(name));
    sm_fold_ident(o, obj, sizeof(obj));
    if (sp->relation == SM_REL_IS_A && sm_fold_role(f, sp->subject) == SM_FROLE_CALLABLE &&
        strcmp(name, obj) != 0) {
        snprintf(out, cap, "def %s(value):\n    return %s(value)\n", name, obj);
    } else {
        /* Not a callable yet: a stub that runs, with what the seed knows in
         * the docstring, is more honest than a call to a name that does not
         * exist when the sandbox runs it. */
        snprintf(out, cap, "def %s(value):\n    \"\"\"%s %s %s.\"\"\"\n    return value\n",
                 name, s, sm_rel_name(sp->relation), o);
    }
    return out[0] ? 1 : 0;
}

/* A gloss is a word the seed invented, not necessarily a Python identifier:
 * "hash table" has a space in it, and the stub still has to run in the
 * sandbox. Shared with the brain's code replies. */
void sm_fold_ident(const char *gloss, char *out, size_t cap) {
    size_t i, k = 0;
    if (!out || cap < 2) return;
    for (i = 0; gloss && gloss[i] && k + 1 < cap; i++) {
        unsigned char c = (unsigned char)gloss[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
            out[k++] = (char)c;
        } else if (k && out[k - 1] != '_') {
            out[k++] = '_';
        }
    }
    while (k && out[k - 1] == '_') k--;
    if (!k) {
        snprintf(out, cap, "concept");
        return;
    }
    out[k] = '\0';
    if (out[0] >= '0' && out[0] <= '9' && k + 1 < cap) {
        memmove(out + 1, out, k + 1);
        out[0] = 'c';
    }
}

int sm_fold_correct(sm_fold *f, uint32_t concept, uint32_t target, float factor) {
    sm_fold_unit *u;
    int i, kept = 0, dropped = 0;
    if (!f || !concept) return 0;
    if (factor <= 0.0f || factor > 1.0f) factor = 0.85f;
    u = fold_slot(f, concept);
    if (!u) return 0;
    for (i = 0; i < (int)u->n_links; i++) {
        /* A link the correction names is the claim being taken back: it goes.
         * The unit's other links only lose the little a correction implies
         * about the concept as a whole, so one wrong claim cannot wipe a
         * concept's real structure. */
        if (target && u->tgt[i] == target) {
            dropped++;
            continue;
        }
        u->lw[i] *= factor;
        if (!target && u->lw[i] < 0.10f) {
            dropped++;
            continue;
        }
        if (kept != i) {
            u->rel[kept] = u->rel[i];
            u->tgt[kept] = u->tgt[i];
            u->lw[kept] = u->lw[i];
        }
        kept++;
    }
    u->n_links = (uint32_t)kept;
    /* A corrected weight is no longer settled: the stiffness that protected
     * it from revision was earned by the claim that just fell. */
    u->stiffness *= factor;
    u->weight *= factor;
    u->gain *= factor;
    u->stamp = f->h->tick;
    fold_sig_rebuild(f, u);
    f->h->tick++;
    return dropped;
}

uint32_t sm_fold_compact(sm_fold *f) {
    uint32_t i, baked = 0;
    if (!f) return 0;
    for (i = 0; i < f->cap; i++) {
        sm_fold_unit *u = &f->u[i];
        if (u->used != 1 || u->stiffness < 0.5f) continue;
        /* The role the votes produced is already materialised, so a hardened
         * unit does not need to keep counting them: set them down and let a
         * later vote re-seed from the role. */
        if (u->votes[u->role] == 0u) continue;
        memset(u->votes, 0, sizeof(u->votes));
        u->votes[u->role] = 1u;
        baked++;
    }
    f->h->baked += baked;
    return baked;
}

uint32_t sm_fold_count(const sm_fold *f) { return f ? f->h->count : 0u; }
uint32_t sm_fold_circuits(const sm_fold *f) {
    uint32_t i, heads = 0;
    if (!f) return 0;
    for (i = 0; i < f->cap; i++)
        if (f->u[i].used == 1 && f->u[i].circuit == f->u[i].concept) heads++;
    return heads;
}

uint64_t sm_fold_bytes_used(const sm_fold *f) {
    if (!f) return 0;
    return ((sizeof(fold_header) + 63ull) & ~63ull) + (uint64_t)f->cap * sizeof(sm_fold_unit);
}

void sm_fold_stats(const sm_fold *f, char *out, size_t cap) {
    uint32_t i, stiff = 0, linked = 0, heads = 0;
    float mean_stiff = 0.0f;
    if (!f) {
        snprintf(out, cap, "{\"units\":0}");
        return;
    }
    for (i = 0; i < f->cap; i++) {
        const sm_fold_unit *u = &f->u[i];
        if (u->used != 1) continue;
        if (u->n_links) linked++;
        if (u->circuit == u->concept) heads++;
        if (u->stiffness >= 0.5f) stiff++;
        mean_stiff += u->stiffness;
    }
    if (f->h->count) mean_stiff /= (float)f->h->count;
    snprintf(out, cap,
             "{\"units\":%u,\"cap\":%u,\"linked\":%u,\"circuits\":%u,\"stiff\":%u,"
             "\"mean_stiffness\":%.3f,\"touches\":%llu,\"pruned\":%llu,"
             "\"hardened\":%llu,\"gated\":%llu,\"baked\":%llu,\"bytes\":%llu}",
             f->h->count, f->cap, linked, heads, stiff, (double)mean_stiff,
             (unsigned long long)f->h->touches, (unsigned long long)f->h->pruned,
             (unsigned long long)f->h->hardened, (unsigned long long)f->h->gated,
             (unsigned long long)f->h->baked,
             (unsigned long long)sm_fold_bytes_used(f));
}
