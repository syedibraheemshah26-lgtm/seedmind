/* SeedNet: the seed's real neural core.
 *
 * A compact transformer, not a bucket of counts. Causal self-attention with
 * rotary positions, RMSNorm, SwiGLU blocks and residual streams, over a
 * byte-pair vocabulary the model grows for itself (256 byte symbols plus up
 * to 8192 learned merges). Training is backpropagation with AdamW; sleep runs
 * mini-batches of replay over what the seed lived through.
 *
 * The model starts at 64 wide and two layers - a few hundred thousand real
 * weights - and is widened and deepened during sleep by Net2Net expansion,
 * which copies the old weights into the wider matrices so growth never
 * resets what was learned.
 *
 * The whole model lives in the cortex map (a reserved region laid out at
 * open), so it grows, sharpens and travels with the organ. A region written
 * by the old bucket model is replaced in place on open; the cortex memories
 * it trained from are untouched and the next night replays them.
 */
#ifndef SEED_PREDICT_H
#define SEED_PREDICT_H

#include <stddef.h>
#include <stdint.h>

#define SM_PX_DIM_MIN 64    /* width of the residual stream at birth */
#define SM_PX_LAYERS_MIN 2  /* transformer blocks at birth */
#define SM_PX_CTX 128       /* tokens of context the attention window reads */
#define SM_PX_ORDER 4       /* orders of context the merge lexicon spans */
#define SM_PX_VOCAB 8448    /* 256 byte symbols + 8192 byte-pair merges */
#define SM_PX_NEXT 8        /* vocabulary growth rounds per passage */
#define SM_PX_WEIGHT_MAX 8  /* most a lived passage is counted over a read one */
#define PX_LEXICON_MAX 8192  /* symbols a growing seed's codec may coin */
#define PX_COIN_LOSS 1.60     /* nats above which the lexicon is not grown */
#define SM_PX_LOSS_GATE 2.6 /* nats below which a decode holds together */
#define SM_PX_REPLY_LOSS 3.4 /* nats above which a decoded reply is not spoken */
#define SM_PX_MIN_BYTES (12ull << 20)       /* floor, not a ceiling */
#define SM_PX_MIN_STUDY_BYTES (8ull << 20)   /* floor, not a ceiling */

typedef struct sm_predict sm_predict;

/* The birth prior: save the trained model's shape, lexicon and weights to a
 * standalone file, and let a newborn region start from one. sm_predict_attach
 * loads the file named by SEEDMIND_PREDICT_PRIOR when it births a region that
 * holds no model yet; a missing or damaged file falls back to random birth.
 * Once a region holds a model, the prior is never consulted again: that mind
 * continues its own life. */
int sm_predict_prior_save(const sm_predict *px, const char *path);
/* Adopt a saved prior into a freshly birthed region. sm_predict_attach calls
 * this for the file named by SEEDMIND_PREDICT_PRIOR; a missing or damaged
 * file falls back to random birth. */
int sm_predict_prior_load(sm_predict *px, const char *path);

/* The bytes a cortex grant sets aside for the model: an eighth of the grant,
 * never below 12 MB and with no ceiling. Sparse until written, so a big grant
 * costs nothing until the seed has learned enough to use it. */
uint64_t sm_predict_bytes(uint64_t max_bytes);
/* The reading/study region is a second, smaller model: half the speaking
 * region, with an 8 MB floor and no ceiling. Raw reading never trains the
 * speaking region directly, so the two know different things. */
uint64_t sm_predict_study_bytes(uint64_t max_bytes);
/* Rehearse one line of the first conversation in the speaking region. */
void sm_predict_rehearse(sm_predict *px);

/* Bind the model to its region inside the cortex map, creating it in place if
 * the magic is absent and migrating a v1 region if it finds one. Returns NULL
 * when the region is too small. `attach_with_prior` lets the caller name the
 * birth prior explicitly; `attach` uses SEEDMIND_PREDICT_PRIOR as before. */
sm_predict *sm_predict_attach(void *base, size_t bytes);
sm_predict *sm_predict_attach_with_prior(void *base, size_t bytes, const char *prior);
void sm_predict_detach(sm_predict *px);

/* Train on one passage: context counts and the prediction gradient. */
void sm_predict_learn(sm_predict *px, const char *text);

/* The same, counted `weight` times (1..8). A conversation the seed actually
 * had is weighted more than a passage it merely read, so a handful of
 * greetings and answers can outweigh a shelf of encyclopedic prose. The loss
 * still measures each token once. */
void sm_predict_learn_weighted(sm_predict *px, const char *text, int weight);

/* Train a batch of passages in one optimizer step: every window of every
 * passage is accumulated into the same gradient buffer, weighted, and one
 * clipped AdamW update is applied. Live reading then teaches the speaking
 * region without a burst of unbatched steps that would overwrite its speech.
 * `epochs` (1..8) is the number of passes over the batch. Returns how many
 * passage exposures were trained. */
int sm_predict_batch_learn(sm_predict *px, const char *const *texts,
                           const int *weights, int n, int epochs);

/* The running mean of the next-token loss (nats), and how many tokens that
 * mean covers. */
double sm_predict_loss(const sm_predict *px);
uint64_t sm_predict_tokens(const sm_predict *px);
/* True once the model has read enough to be worth speaking through. */
int sm_predict_ready(const sm_predict *px);

/* The mean next-token loss on `text`, computed without learning from it. */
double sm_predict_eval(sm_predict *px, const char *text);
double sm_predict_eval_acc(sm_predict *px, const char *text);
/* The same measurement, with an explicit ok flag. A failed or empty
 * evaluation returns 0 and never a fake 0.0 loss. */
int sm_predict_eval_ex(sm_predict *px, const char *text, double *loss);
/* Mean loss plus the worst single-token loss. A line with a low mean but one
 * very unlikely token is still a stumble, so speech can rank on both. */
int sm_predict_eval_full(sm_predict *px, const char *text, double *loss, double *worst);
/* The same in the learned start context: what the model believed when it
 * generated an unprompted greeting. Mean, worst token, and bits per input
 * character (comparable across tokenizers). */
int sm_predict_eval_start(sm_predict *px, const char *text, double *loss, double *worst);
int sm_predict_eval_stats(sm_predict *px, const char *text, double *loss,
                          double *worst, double *bpc);
/* Loss, worst token, bits per character and top-1 accuracy in one pass. */
int sm_predict_eval_report(sm_predict *px, const char *text, double *loss,
                           double *worst, double *bpc, double *acc);
/* The running recent loss of the current shape (0 before it has trained). */
double sm_predict_recent_loss(const sm_predict *px);
/* Grounding of a reply in the replay text: fraction of words and adjacent
 * word pairs that were actually read. Returns 0 when there is no replay yet. */
int sm_predict_support(sm_predict *px, const char *text, double *known, double *pairs);
/* The same, plus the fraction of adjacent word triples seen in the replay
 * text. Every word, half the pairs and at least one triple for a 4+ word line
 * is real grounding in what was read; it still does not prove a new claim. */
int sm_predict_grounding(sm_predict *px, const char *text, double *known,
                         double *pairs, double *phrases);

/* Compose up to `sentences` sentences continuing `prompt`, biased towards the
 * words in `bias` (the cortex's own retrieval). Returns the characters
 * written, 0 when the model has nothing to say. */
/* Continue a code prefix verbatim: no forced punctuation, newlines kept. */
size_t sm_predict_code(sm_predict *px, const char *prefix, char *out, size_t cap);
size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature);
/* Begin an unprompted spoken turn from the learned start symbol. Returns 0
 * until the model has read a greeting opening to learn what may follow it. */
size_t sm_predict_start(sm_predict *px, char *out, size_t cap, float temperature);
/* Raw continuation for a reasoning answer: generate straight after `prompt`
 * and stop at the first newline. No anchors, no topic filter, no rewritten
 * sentence: the model's own next tokens are the whole reply. Greedy when
 * `temperature` is 0 or less. Returns the characters written (0 when none). */
size_t sm_predict_raw(sm_predict *px, const char *prompt, char *out, size_t cap,
                      int max_tokens, float temperature);

/* Answer `question`, conditioned on the words it was asked with and on the
 * `facts` the cortex retrieved (which may be empty). The answer is anchored
 * to the question's own vocabulary, so it stays on topic instead of drifting
 * into whatever the last passage happened to say. */
size_t sm_predict_answer(sm_predict *px, const char *question, const char *facts, char *out,
                         size_t cap, int sentences, float temperature);

/* How sure the model is of its first continuation (0..1). */
float sm_predict_confidence(sm_predict *px, const char *prompt);
/* The passage the seed has read that best matches a question, cut where the
 * answer begins. Empty when nothing in memory is about it. */
size_t sm_predict_recall(sm_predict *px, const char *query, char *out, size_t cap);

/* Build a v1 region, migrate it and report what survived, as JSON. */
int sm_predict_migrate_selftest(char *out, size_t cap);

/* The weights that are actually trained: vocab x dim + every projection and
 * gain. This is the honest parameter count - never a wall-clock tick. */
uint64_t sm_predict_params(const sm_predict *px);
uint32_t sm_predict_dim(const sm_predict *px);
uint32_t sm_predict_layers(const sm_predict *px);
uint32_t sm_predict_merges(const sm_predict *px);
uint32_t sm_predict_vocab(const sm_predict *px);
uint32_t sm_predict_hid(const sm_predict *px);
uint32_t sm_predict_heads(const sm_predict *px);
/* Grouped-query attention: key/value heads and their width. The input and
 * output embeddings are the same table (tied), so a word costs one row. */
uint32_t sm_predict_kv_heads(const sm_predict *px);
uint32_t sm_predict_kv_dim(const sm_predict *px);
/* Weights the region reserves (the full merge budget), for the footprint. */
uint64_t sm_predict_params_cap(const sm_predict *px);
uint64_t sm_predict_steps(const sm_predict *px);
uint32_t sm_predict_growths(const sm_predict *px);
uint64_t sm_predict_bytes_used(const sm_predict *px);

/* Mixed precision: the live weights are float32 in RAM, the region keeps them
 * at bfloat16 width. Flushing is cheap and idempotent. */
void sm_predict_flush(sm_predict *px);
int sm_predict_half(const sm_predict *px);
uint64_t sm_predict_disk_bytes(const sm_predict *px);
/* The float32 working set over the trained ranges (w, m, v, grad). */
uint64_t sm_predict_ram_bytes(const sm_predict *px);
/* Return the working set to disk while idle (flush, then drop resident
 * pages). The next step faults them back in from the file. */
void sm_predict_park(sm_predict *px);

/* Net2Net expansion: widen and deepen in place, preserving the function. 1
 * when it grew, 0 when the shape was already that, negative on refusal. */
int sm_predict_grow(sm_predict *px, uint32_t dim, uint32_t layers);
/* Grow when the training stream has outgrown the model. It no longer waits
 * for the loss to flatten. 1 when it grew. */
int sm_predict_autogrow(sm_predict *px);
/* Grow one step because the held-out score stalled. It still refuses until
 * the model has trained on at least one token for every live weight, so
 * growth is paid for by learning. 1 when it grew. */
int sm_predict_grow_next(sm_predict *px);

/* A training checkpoint: save the speaking model's shape, lexicon and weights
 * to a standalone file, and put a saved checkpoint back into the live model.
 * Unlike the birth prior, a checkpoint restore keeps the model's current
 * region flags and zeroes the optimizer moments so training can continue from
 * the exact weights that scored best. */
int sm_predict_checkpoint_save(const sm_predict *px, const char *path);
int sm_predict_checkpoint_load(sm_predict *px, const char *path);

/* Coin up to `want` byte-pair merges directly from a corpus string held in
 * memory, without waiting for the replay ring to fill. The bench learns its
 * whole alphabet up front and then freezes it, so training steps are spent on
 * words instead of on a codec that keeps changing under the weights. */
int sm_predict_codec_learn(sm_predict *px, const char *text, int want);

/* Stop coining new symbols: once the lexicon covers the corpus, the alphabet
 * holds still so every further step sharpens words instead of re-learning. */
void sm_predict_freeze_lexicon(sm_predict *px);
int sm_predict_lexicon_frozen(const sm_predict *px);
/* Consolidate: mini-batch replay over the buffer plus lexicon growth, then
 * consider an expansion. Returns the work done. */
int sm_predict_sleep(sm_predict *px, int steps);
/* Teach the everyday words once, on the first conversation. */
void sm_predict_prior(sm_predict *px, int reps);
/* Optional wall-clock budget for generation. 0 turns it off; a positive value
 * bounds one reply decision so a quiet mouth cannot hold a chat turn open for
 * minutes. Measurements use the default (off). */
void sm_predict_set_deadline(double seconds);

/* Finite differences against the analytic gradient, as JSON. */
int sm_predict_gradcheck(sm_predict *px, char *out, size_t cap);

/* JSON: tokens, vocabulary, merges, loss, readiness, width, depth, honest
 * parameter count and the region's real footprint. */
void sm_predict_stats(const sm_predict *px, char *out, size_t cap);

#endif
