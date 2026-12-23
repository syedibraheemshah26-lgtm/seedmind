/* Folded weights: a weight that carries its own meaning. See seed_fold.h. */
#include "seed_fold.h"
#include "seed_sparse.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FOLD_MAGIC 0x464c4431u /* "FLD1" */
#define FOLD_VERSION 4u
#define FOLD_V1 1u
#define FOLD_V2 2u
#define FOLD_V3 3u
#define FOLD_HEAD_BYTES ((sizeof(fold_header) + 63u) & ~(size_t)63u)
/* The unit before the word field was added: v1 and v2 shared this layout. */
#define FOLD_UNIT_OLD ((size_t)offsetof(sm_fold_unit, word))
/* v3 had the word but not yet the learned definition. */
#define FOLD_UNIT_V3 ((size_t)offsetof(sm_fold_unit, meaning))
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

/* Exercises the v2 -> v3 migration on scratch buffers: learn a couple of
 * units, rewrite the table in the old layout (units without their word),
 * attach the copy, and check the units came back. Returns the units recovered,
 * or -1. */
int sm_fold_migrate_selftest(void) {
    size_t len = sm_fold_bytes(1u << 20);
    void *v3 = calloc(1, len), *v2;
    sm_fold *f;
    fold_header *h;
    uint32_t before, after, cap, i;
    if (!v3) return -1;
    f = sm_fold_attach(v3, len, 7);
    if (!f) {
        free(v3);
        return -1;
    }
    sm_fold_touch(f, 101, SM_FROLE_ENTITY, SM_REL_IS_A, 202, 0.9f);
    sm_fold_touch(f, 303, SM_FROLE_ACTION, SM_REL_CAUSES, 101, 0.8f);
    before = sm_fold_count(f);
    h = (fold_header *)v3;
    cap = h->cap;
    v2 = calloc(1, len);
    if (!v2) {
        free(v3);
        return -1;
    }
    memcpy(v2, v3, FOLD_HEAD_BYTES);
    ((fold_header *)v2)->version = FOLD_V2;
    ((fold_header *)v2)->cap = cap;
    for (i = 0; i < cap; i++)
        memcpy((char *)v2 + FOLD_HEAD_BYTES + (size_t)i * FOLD_UNIT_OLD,
               (char *)v3 + FOLD_HEAD_BYTES + (size_t)i * sizeof(sm_fold_unit),
               FOLD_UNIT_OLD);
    f = sm_fold_attach(v2, len, 7);
    after = f ? sm_fold_count(f) : 0;
    /* A different base, so the view cache cannot hide a failed migration. */
    free(v3);
    free(v2);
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
    return (size_t)FOLD_HEAD_BYTES + (size_t)cap * sizeof(sm_fold_unit);
}

static uint32_t fold_cap_for(size_t len) {
    size_t head = (sizeof(fold_header) + 63u) & ~(size_t)63u;
    if (len <= head) return 0;
    return (uint32_t)((len - head) / sizeof(sm_fold_unit));
}

/* A fresh table writes only its header. The unit area is left as it came:
 * a fresh cortex map is a sparse zero-filled file, so pages exist on disk
 * only when a unit is actually learned into them. */
int sm_fold_format(void *base, size_t len, uint64_t seed) {
    fold_header *h;
    uint32_t cap = fold_cap_for(len);
    if (!base || cap < 64) return -1;
    memset(base, 0, FOLD_HEAD_BYTES);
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
static sm_fold_unit *fold_upsert(sm_fold *f, uint32_t concept);

/* Lift a v1 or v2 table into the current layout. The unit grew a word field,
 * so the slots cannot stay in place: the old units are copied aside and
 * re-filed by concept hash into the new table. Every live unit survives. */
static void fold_migrate(void *base, size_t len, fold_header *h, uint32_t old_ver) {
    const size_t new_head = FOLD_HEAD_BYTES;
    const size_t old_off = old_ver == FOLD_V1 ? 64u : new_head;
    const size_t old_unit = old_ver == FOLD_V3 ? FOLD_UNIT_V3 : FOLD_UNIT_OLD;
    uint32_t old_cap = h->cap, new_cap, i;
    uint64_t seed = h->seed, tick = h->tick, touches = h->touches;
    uint64_t pruned = h->pruned, hardened = h->hardened;
    uint64_t gated = old_ver == FOLD_V1 ? 0 : h->gated;
    uint64_t baked = old_ver == FOLD_V1 ? 0 : h->baked;
    uint64_t circuits = h->circuits;
    uint8_t *tmp;
    sm_fold view;
    if (len <= new_head + 64u * sizeof(sm_fold_unit)) return;
    if (old_cap > (uint32_t)((len - old_off) / old_unit))
        old_cap = (uint32_t)((len - old_off) / old_unit);
    if (!old_cap) return;
    tmp = (uint8_t *)malloc((size_t)old_cap * old_unit);
    if (!tmp) return;
    memcpy(tmp, (char *)base + old_off, (size_t)old_cap * old_unit);
    new_cap = (uint32_t)((len - new_head) / sizeof(sm_fold_unit));
    if (new_cap < 64u) {
        free(tmp);
        return;
    }
    memset(base, 0, new_head);
    h->magic = FOLD_MAGIC;
    h->version = FOLD_VERSION;
    h->cap = new_cap;
    h->seed = seed;
    h->tick = tick;
    h->touches = touches;
    h->pruned = pruned;
    h->hardened = hardened;
    h->gated = gated;
    h->baked = baked;
    h->circuits = circuits;
    h->count = 0;
    h->pad = 0;
    /* The new unit area overlaps the old one, so clear it before filing.
     * Releasing the blocks also gives back the pages the old table used. */
    sm_pages_release_zero((char *)base + new_head, (size_t)new_cap * sizeof(sm_fold_unit));
    view.h = h;
    view.cap = new_cap;
    view.seed = seed;
    view.u = (sm_fold_unit *)((char *)base + new_head);
    for (i = 0; i < old_cap; i++) {
        const sm_fold_unit *ou = (const sm_fold_unit *)(tmp + (size_t)i * old_unit);
        sm_fold_unit *nu;
        if (ou->used != 1) continue;
        nu = fold_upsert(&view, ou->concept);
        if (!nu) continue;
        memset(nu, 0, sizeof(*nu));
        memcpy(nu, ou, old_unit);
        nu->used = 1;
        if (old_ver != FOLD_V3) nu->word[0] = '\0';
        nu->meaning[0] = '\0';
    }
    free(tmp);
}

/* Give every full page of the unit area that holds no live unit back to the
 * filesystem. An old table that was stored densely shrinks on attach; a
 * newly formatted one already has no blocks on those pages. */
static void fold_release_unused(sm_fold *f) {
    size_t page, np, i;
    uintptr_t u0, u1, p0, p1;
    unsigned char *used;
    if (!f || !f->h || !f->u || !f->cap) return;
    page = sm_pages_size();
    u0 = (uintptr_t)f->u;
    u1 = u0 + (size_t)f->cap * sizeof(sm_fold_unit);
    p0 = (u0 + page - 1u) & ~(uintptr_t)(page - 1u);
    p1 = u1 & ~(uintptr_t)(page - 1u);
    if (p1 <= p0) return;
    np = (size_t)(p1 - p0) / page;
    used = (unsigned char *)calloc(np, 1u);
    if (!used) return;
    for (i = 0; i < f->cap; i++) {
        uintptr_t a, b;
        size_t j0, j1, j;
        if (f->u[i].used != 1) continue;
        a = (uintptr_t)&f->u[i];
        b = a + sizeof(sm_fold_unit) - 1u;
        if (a >= p1 || b < p0) continue;
        j0 = a < p0 ? 0 : (size_t)((a - p0) / page);
        j1 = (b >= p1) ? np - 1u : (size_t)((b - p0) / page);
        if (j1 >= np) j1 = np - 1u;
        for (j = j0; j <= j1; j++) used[j] = 1;
    }
    for (i = 0; i < np; i++)
        if (!used[i]) sm_pages_release((void *)(p0 + (uintptr_t)i * page), page);
    free(used);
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
    if (h->magic == FOLD_MAGIC &&
        (h->version == FOLD_V1 || h->version == FOLD_V2 || h->version == FOLD_V3)) {
        fold_migrate(base, len, h, h->version);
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
    fold_release_unused(view);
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
    /* One more true relation makes the thought complete: an effect or a
     * transformation is worth saying after the definition. */
    {
        float secw = 0.0f;
        for (i = 0; i < (int)u->n_links; i++) {
            uint32_t r = u->rel[i];
            if (i == best || i == cond || !u->tgt[i]) continue;
            if (r == SM_REL_NONE || r == SM_REL_IS_A) continue;
            if (cond >= 0 && r == SM_REL_REQUIRES) continue;
            if (out->second == 0 || u->lw[i] > secw) {
                secw = u->lw[i];
                out->second = u->tgt[i];
                out->second_rel = r;
            }
        }
    }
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

/* The same word the unfolding speaks, for callers that must compare it. */
const char *sm_fold_word(const sm_fold_lex *lex, uint32_t id) {
    return fold_word(lex, id);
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
        fold_clause(sp->second_rel, s, fold_word(lex, sp->second), 1, sub, sizeof(sub));
        fold_cap_first(sub);
        at = fold_put(out, cap, at, " ");
        at = fold_put(out, cap, at, sub);
        at = fold_put(out, cap, at, ".");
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
    /* What was actually learned: header plus the units that exist. The rest
     * of the reserved table is sparse and costs no disk. */
    return (uint64_t)FOLD_HEAD_BYTES + (uint64_t)f->h->count * sizeof(sm_fold_unit);
}

/* ---- the self-contained fold ------------------------------------------- */
/* A stable concept id from a word: the same word is the same concept across
 * restarts, and no lexicon is needed to resolve it. */
uint32_t sm_fold_concept(const char *word) {
    uint64_t h = 1469598103934665603ull;
    size_t i;
    uint32_t id;
    if (!word) return 0;
    for (i = 0; word[i]; i++) {
        unsigned char c = (unsigned char)word[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        h ^= c;
        h *= 1099511628211ull;
    }
    id = (uint32_t)((h ^ (h >> 32)) & 0x7fffffffu);
    return id ? id : 1u;
}

static int fold_words(const char *text, char w[][32], int cap) {
    int n = 0;
    size_t i = 0;
    while (text && text[i] && n < cap) {
        size_t j = 0;
        while (text[i] && !isalnum((unsigned char)text[i])) i++;
        while (text[i] && isalnum((unsigned char)text[i]) && j + 1 < 32) {
            w[n][j++] = (char)tolower((unsigned char)text[i]);
            i++;
        }
        if (j) {
            w[n][j] = '\0';
            n++;
        }
    }
    return n;
}

/* Grammar and function words are not concepts: they shape a sentence, they
 * do not stand for a thing the fold can hold a relation about. */
static int fold_stopword(const char *w) {
    static const char *const stop[] = {
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had", "her",
        "was", "one", "our", "out", "has", "his", "how", "its", "may", "who", "did", "get",
        "she", "too", "use", "that", "this", "with", "have", "from", "they", "will", "would",
        "there", "their", "what", "about", "which", "when", "them", "than", "then", "these",
        "were", "been", "being", "should", "must", "might", "shall", "does", "done", "doing",
        "having", "am", "be", "is", "of", "to", "in", "on", "at", "by", "or", "as", "if",
        "it", "he", "we", "us", "me", "my", "your", "those", "here", "where", "why", "whom",
        "whose", "each", "every", "both", "few", "many", "much", "more", "most", "other",
        "another", "such", "same", "own", "some", "no", "yes", "into", "onto", "upon", "over",
        "under", "between", "among", "through", "during", "before", "after", "above", "below",
        "against", "across", "along", "around", "because", "since", "while", "unless", "although",
        "though", "whereas", "whether", "nor", "so", "yet"};
    size_t i;
    if (!w || !*w) return 1;
    for (i = 0; i < sizeof(stop) / sizeof(stop[0]); i++)
        if (!strcmp(w, stop[i])) return 1;
    return 0;
}

static void fold_name_unit(sm_fold *f, uint32_t id, const char *word) {
    sm_fold_unit *u = fold_slot(f, id);
    size_t n;
    if (!u || !word || !*word || u->word[0]) return;
    n = strlen(word);
    if (n >= sizeof(u->word)) n = sizeof(u->word) - 1u;
    memcpy(u->word, word, n);
    u->word[n] = '\0';
}

/* A definition the seed reads is more than one relation word: "a star is a
 * ball of burning gas that shines far away at night" keeps the whole claim.
 * Find the subject of a statement that defines it, and keep that sentence. */
static int fold_definition_subject(const char *sentence, char *subject, size_t cap) {
    char w[96][32];
    int n, i, l, k, content;
    if (!sentence || !subject || cap < 2) return 0;
    if (strchr(sentence, '?')) return 0;
    n = fold_words(sentence, w, 96);
    if (n < 4) return 0;
    for (i = 1; i + 1 < n; i++) {
        if (strcmp(w[i], "is") && strcmp(w[i], "are")) continue;
        l = -1;
        for (k = i - 1; k >= 0 && k >= i - 3; k--)
            if (!fold_stopword(w[k]) && sm_fold_claimant(w[k])) {
                l = k;
                break;
            }
        if (l < 0) continue;
        /* "a word game is ..." defines a word game, not game: only a word
         * that opens the noun phrase (or follows a determiner) is the
         * subject. A content word right before it means the subject is a
         * compound phrase this single-word unit cannot stand for. */
        if (l > 0) {
            const char *pv = w[l - 1];
            if (strcmp(pv, "a") && strcmp(pv, "an") && strcmp(pv, "the") &&
                strcmp(pv, "this") && strcmp(pv, "that") && strcmp(pv, "each") &&
                strcmp(pv, "every") && strcmp(pv, "no") && strcmp(pv, "some") &&
                strcmp(pv, "any"))
                continue;
        }
        content = 0;
        for (k = i + 1; k < n; k++)
            if (!fold_stopword(w[k]) && sm_fold_claimant(w[k])) content++;
        if (content < 2) continue;
        if (strlen(w[l]) + 1 > cap) continue;
        snprintf(subject, cap, "%s", w[l]);
        return 1;
    }
    return 0;
}

/* Store the whole definition sentence with the concept it defines. A longer
 * reading wins over a shorter one, so a fuller definition replaces a bare
 * shape rather than the other way around. */
static int fold_learn_definitions(sm_fold *f, const char *text) {
    const char *p = text;
    int learned = 0;
    while (p && *p) {
        const char *end = p;
        char clean[SM_FOLD_MEANING], subject[32];
        size_t cn = 0, k;
        const char *q;
        sm_fold_unit *u;
        uint32_t id;
        while (*end && *end != '.' && *end != '!' && *end != '?' && *end != '\n') end++;
        if (*end == '.' || *end == '!' || *end == '?') end++;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        q = end;
        while (q > p && (q[-1] == ' ' || q[-1] == '\t' || q[-1] == '\r' || q[-1] == '\n')) q--;
        if (q > p && q[-1] == '.' && (size_t)(q - p) < sizeof(clean)) {
            for (k = 0; p + k < q && cn + 1 < sizeof(clean); k++) {
                unsigned char c = (unsigned char)p[k];
                if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
                    if (cn && clean[cn - 1] != ' ') clean[cn++] = ' ';
                    continue;
                }
                clean[cn++] = (char)tolower(c);
            }
            while (cn && clean[cn - 1] == ' ') cn--;
            clean[cn] = '\0';
            if (cn >= 8 && fold_definition_subject(clean, subject, sizeof(subject))) {
                id = sm_fold_concept(subject);
                u = fold_upsert(f, id);
                if (u) {
                    fold_name_unit(f, id, subject);
                    if (u->meaning[0] == '\0' || strlen(clean) > strlen(u->meaning)) {
                        snprintf(u->meaning, sizeof(u->meaning), "%s", clean);
                        learned++;
                    }
                }
            }
        }
        p = end;
        while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    }
    return learned;
}

int sm_fold_learn_text(sm_fold *f, const char *text) {
    char w[96][32];
    uint32_t ids[96];
    int n, i, k, touched = 0;
    if (!f || !text || !*text) return 0;
    touched += fold_learn_definitions(f, text);
    n = fold_words(text, w, 96);
    if (n <= 0) return touched;
    for (i = 0; i < n; i++) ids[i] = sm_fold_concept(w[i]);
    /* Every content word is a concept the fold now holds, with the role its
     * shape suggests; grammar and numbers are not concepts. */
    for (i = 0; i < n; i++) {
        const char *left = i > 0 ? w[i - 1] : NULL;
        const char *right = i + 1 < n ? w[i + 1] : NULL;
        if (fold_stopword(w[i]) || !sm_fold_claimant(w[i])) continue;
        sm_fold_touch(f, ids[i], sm_role_from_cues(w[i], left, right), SM_REL_NONE, 0, 0.4f);
        fold_name_unit(f, ids[i], w[i]);
        touched++;
    }
    /* Relations the cues state. The right end is the farthest content word
     * before the phrase closes, so "a cache is a small fast structure" says
     * cache is a kind of structure, not cache is a kind of small. */
    for (i = 1; i + 1 < n; i++) {
        uint32_t rel = sm_rel_from_cue(w[i]);
        int l = -1, r = -1;
        if (!rel) continue;
        /* "is" only makes a kind when a definition follows: "a cache is a
         * kind of memory". "memory is bounded" states a property, not a
         * kind, and is not turned into one. */
        if (rel == SM_REL_IS_A && (!strcmp(w[i], "is") || !strcmp(w[i], "are"))) {
            const char *nx = i + 1 < n ? w[i + 1] : "";
            if (strcmp(nx, "a") && strcmp(nx, "an") && strcmp(nx, "the") &&
                strcmp(nx, "kind") && strcmp(nx, "type") && strcmp(nx, "sort") &&
                strcmp(nx, "one") && strcmp(nx, "part") && strcmp(nx, "form") &&
                strcmp(nx, "example") && strcmp(nx, "instance") && strcmp(nx, "case"))
                continue;
        }
        for (k = i - 1; k >= 0 && k >= i - 3; k--)
            if (sm_fold_claimant(w[k]) && !fold_stopword(w[k])) {
                l = k;
                break;
            }
        for (k = i + 1; k < n && k <= i + 4; k++) {
            if (!strcmp(w[k], "of") || !strcmp(w[k], "a") || !strcmp(w[k], "an") ||
                !strcmp(w[k], "the"))
                continue;
            if (fold_stopword(w[k])) break;
            if (sm_fold_claimant(w[k])) {
                r = k;
                continue;
            }
            if (sm_fold_category(w[k])) continue;
            break;
        }
        if (l < 0 || r < 0) continue;
        if (!strcmp(w[i], "because") || !strcmp(w[i], "since")) {
            sm_fold_touch(f, ids[r], sm_role_from_cues(w[r], NULL, NULL), SM_REL_CAUSES, ids[l],
                          0.7f);
            fold_name_unit(f, ids[r], w[r]);
            fold_name_unit(f, ids[l], w[l]);
            touched++;
            continue;
        }
        sm_fold_touch(f, ids[l], sm_role_from_cues(w[l], NULL, NULL), rel, ids[r], 0.7f);
        fold_name_unit(f, ids[l], w[l]);
        fold_name_unit(f, ids[r], w[r]);
        touched++;
    }
    return touched;
}

static const char *fold_self_word(void *ctx, uint32_t id) {
    const sm_fold *f = (const sm_fold *)ctx;
    const sm_fold_unit *u = sm_fold_get(f, id);
    if (u && u->word[0]) return u->word;
    return NULL;
}

void sm_fold_lex_self(const sm_fold *f, sm_fold_lex *lex) {
    if (!lex) return;
    lex->text = fold_self_word;
    lex->ctx = (void *)f;
}

/* Whether the question asks the fold something it can answer: a named
 * relation, or a definition ("what is/are X", "tell me about X"). A
 * preference or an opinion ("do you like the moon") is for the speaking core,
 * not a place to repeat the moon's definition. */
static int fold_question_asks(char w[][32], int n, uint32_t want) {
    int i;
    if (want != SM_REL_NONE) return 1;
    if (n >= 3 && !strcmp(w[0], "tell") && !strcmp(w[1], "me") && !strcmp(w[2], "about"))
        return 1;
    if (n < 2 || (strcmp(w[0], "what") && strcmp(w[0], "which"))) return 0;
    for (i = 1; i < n && i <= 3; i++) {
        if (!strcmp(w[i], "is") || !strcmp(w[i], "are")) {
            if (i + 1 < n) {
                const char *nx = w[i + 1];
                /* "what is your dream" asks about the one who speaks; it is
                 * a conversation with the core, not a dictionary lookup. */
                if (!strcmp(nx, "you") || !strcmp(nx, "your") || !strcmp(nx, "my") ||
                    !strcmp(nx, "i") || !strcmp(nx, "we") || !strcmp(nx, "me"))
                    return 0;
            }
            return 1;
        }
    }
    return 0;
}

/* What relation a question asks for. "Why" asks for a cause, "need" for a
 * precondition, and a plain "what is" asks for the definition. */
static uint32_t fold_question_rel(char w[][32], int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (!strcmp(w[i], "why") || !strcmp(w[i], "cause") || !strcmp(w[i], "causes"))
            return SM_REL_CAUSES;
        if (!strcmp(w[i], "require") || !strcmp(w[i], "requires") ||
            !strcmp(w[i], "need") || !strcmp(w[i], "needs"))
            return SM_REL_REQUIRES;
        if (!strcmp(w[i], "become") || !strcmp(w[i], "becomes") ||
            !strcmp(w[i], "turn") || !strcmp(w[i], "turns"))
            return SM_REL_TRANSFORMS;
        if (!strcmp(w[i], "contradict") || !strcmp(w[i], "contradicts"))
            return SM_REL_CONTRADICTS;
    }
    return SM_REL_NONE;
}

int sm_fold_answer(const sm_fold *f, const char *question, char *out, size_t cap) {
    char w[48][32];
    sm_fold_lex lex;
    sm_spine best;
    int n, i, j, best_i = -1;
    uint32_t want;
    float best_score = -1.0f;
    if (!f || !question || !out || cap < 16) return 0;
    out[0] = '\0';
    n = fold_words(question, w, 48);
    if (n <= 0) return 0;
    sm_fold_lex_self(f, &lex);
    want = fold_question_rel(w, n);
    if (!fold_question_asks(w, n, want)) return 0;
    /* A definition is spoken as the whole definition the seed read into the
     * unit, not as a bare "kind of" skeleton. The sentence is the unit's own
     * learned meaning; the relation spine stays as the fallback. */
    if (want == SM_REL_NONE) {
        const sm_fold_unit *pick = NULL;
        float pick_score = -1.0f;
        for (i = 0; i < n; i++) {
            uint32_t id = sm_fold_concept(w[i]);
            const sm_fold_unit *u;
            float sc;
            if (fold_stopword(w[i]) || sm_fold_glue(w[i]) || sm_fold_category(w[i])) continue;
            u = sm_fold_get(f, id);
            if (!u || u->used != 1 || !u->meaning[0] || !u->word[0]) continue;
            if (strcmp(u->word, w[i])) continue;
            sc = (float)u->evidence / ((float)u->evidence + 4.0f) +
                 0.01f * (float)strlen(u->meaning);
            if (pick_score < 0.0f || sc > pick_score) {
                pick_score = sc;
                pick = u;
            }
        }
        if (pick) {
            snprintf(out, cap, "%s", pick->meaning);
            fold_cap_first(out);
            if (out[0] && out[strlen(out) - 1] != '.' && out[strlen(out) - 1] != '!' &&
                out[strlen(out) - 1] != '?') {
                size_t len = strlen(out);
                if (len + 1 < cap) {
                    out[len] = '.';
                    out[len + 1] = '\0';
                }
            }
            return out[0] ? 1 : 0;
        }
    }
    memset(&best, 0, sizeof(best));
    for (i = 0; i < n; i++) {
        uint32_t id = sm_fold_concept(w[i]);
        const sm_fold_unit *u;
        sm_spine sp;
        const char *ow;
        float sc;
        if (fold_stopword(w[i]) || sm_fold_glue(w[i]) || sm_fold_category(w[i])) continue;
        u = sm_fold_get(f, id);
        if (!u || u->used != 1 || !u->n_links || !u->word[0]) continue;
        /* A question that names a relation gets that relation when the unit
         * holds one, instead of only its definition. */
        if (want != SM_REL_NONE) {
            for (j = 0; j < (int)u->n_links; j++) {
                sm_spine d;
                if (u->rel[j] != want || !u->tgt[j]) continue;
                if (u->evidence < 2u) continue;
                ow = fold_word(&lex, u->tgt[j]);
                if (ow && !strcmp(ow, w[i])) continue;
                memset(&d, 0, sizeof(d));
                d.subject = u->concept;
                d.relation = want;
                d.object = u->tgt[j];
                d.evidence = u->evidence;
                d.stiffness = u->stiffness;
                d.n_circuit = sm_fold_circuit(f, u->concept, d.circuit, SM_FOLD_CIRCUIT);
                sc = 0.5f + 0.5f * u->lw[j];
                if (best_i < 0 || sc > best_score) {
                    best = d;
                    best_score = sc;
                    best_i = i;
                }
            }
        }
        if (!sm_fold_spine(f, id, &lex, &sp)) continue;
        if (sp.subject != id || !sp.object || sp.relation == SM_REL_NONE) continue;
        /* One encounter is a coincidence, not a claim. */
        if (sp.evidence < 2u) continue;
        if (sp.confidence < 0.08f) continue;
        ow = fold_word(&lex, sp.object);
        if (ow && !strcmp(ow, w[i])) continue; /* "a cache is a cache" */
        sc = sp.confidence;
        if (want != SM_REL_NONE && sp.relation == want) sc += 0.5f;
        if (sp.relation == SM_REL_IS_A) sc += 0.02f;
        if (best_i < 0 || sc > best_score + 1e-6f ||
            (fabsf(sc - best_score) <= 1e-6f && sp.relation == SM_REL_IS_A &&
             best.relation != SM_REL_IS_A)) {
            best = sp;
            best_score = sc;
            best_i = i;
        }
    }
    if (best_i < 0) return 0;
    if (!sm_fold_unfold(f, &lex, &best, out, cap)) return 0;
    return out[0] ? 1 : 0;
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
