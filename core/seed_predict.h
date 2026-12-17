/* The predictive core: continuous embeddings, an attention window and a
 * context table.
 *
 * Language is not assembled from slots. Every token the seed reads is folded
 * into a distributed embedding; a recency-weighted attention over the last
 * few tokens predicts the next token's vector, and a bounded table of context
 * buckets remembers which token actually followed. Training is online: the
 * prediction error at each token moves the vectors it came from, so the model
 * sharpens on every sentence, question and code block.
 *
 * The whole model lives in the cortex map (a reserved region laid out at
 * open), so it grows, sharpens and travels with the organ. A v1 region (32-d,
 * three tokens of context) is carried over in place when it is opened: the
 * words, their vectors and every context bucket survive the move.
 */
#ifndef SEED_PREDICT_H
#define SEED_PREDICT_H

#include <stddef.h>
#include <stdint.h>

#define SM_PX_DIM_MIN 64    /* embedding width on a small machine */
#define SM_PX_DIM_MAX 128   /* embedding width when the workspace is large */
#define SM_PX_CTX 10        /* tokens of context the attention window reads */
#define SM_PX_ORDER 4       /* n-gram orders remembered in the bucket table */
#define SM_PX_VOCAB 16384   /* token slots (hashed, open addressing) */
#define SM_PX_NEXT 8        /* continuations remembered per context bucket */
#define SM_PX_WEIGHT_MAX 8  /* most a lived passage is counted over a read one */
#define SM_PX_LOSS_GATE 3.5 /* nats below which the decoder is worth speaking through */
#define SM_PX_MIN_BYTES (8ull << 20)
#define SM_PX_MAX_BYTES (40ull << 20)

typedef struct sm_predict sm_predict;

/* The bytes a cortex grant sets aside for the model: an eighth of the grant,
 * between 8 and 48 MB. Sparse until written, so a big grant costs nothing. */
uint64_t sm_predict_bytes(uint64_t max_bytes);

/* Bind the model to its region inside the cortex map, creating it in place if
 * the magic is absent and migrating a v1 region if it finds one. Returns NULL
 * when the region is too small. */
sm_predict *sm_predict_attach(void *base, size_t bytes);
void sm_predict_detach(sm_predict *px);

/* Train on one passage: context counts and the prediction gradient. */
void sm_predict_learn(sm_predict *px, const char *text);

/* The same, counted `weight` times (1..8). A conversation the seed actually
 * had is weighted more than a passage it merely read, so a handful of
 * greetings and answers can outweigh a shelf of encyclopedic prose. The loss
 * still measures each token once. */
void sm_predict_learn_weighted(sm_predict *px, const char *text, int weight);

/* The running mean of the next-token loss (nats), and how many tokens that
 * mean covers. */
double sm_predict_loss(const sm_predict *px);
uint64_t sm_predict_tokens(const sm_predict *px);
/* True once the model has read enough to be worth speaking through. */
int sm_predict_ready(const sm_predict *px);

/* The mean next-token loss on `text`, computed without learning from it. */
double sm_predict_eval(sm_predict *px, const char *text);
double sm_predict_eval_acc(sm_predict *px, const char *text);

/* Compose up to `sentences` sentences continuing `prompt`, biased towards the
 * words in `bias` (the cortex's own retrieval). Returns the characters
 * written, 0 when the model has nothing to say. */
size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature);

/* Answer `question`, conditioned on the words it was asked with and on the
 * `facts` the cortex retrieved (which may be empty). The answer is anchored
 * to the question's own vocabulary, so it stays on topic instead of drifting
 * into whatever the last passage happened to say. */
size_t sm_predict_answer(sm_predict *px, const char *question, const char *facts, char *out,
                         size_t cap, int sentences, float temperature);

/* How sure the model is of its first continuation (0..1). */
float sm_predict_confidence(sm_predict *px, const char *prompt);

/* Build a v1 region, migrate it and report what survived, as JSON. */
int sm_predict_migrate_selftest(char *out, size_t cap);

/* JSON: tokens, vocabulary, contexts, loss, readiness, window and width. */
void sm_predict_stats(const sm_predict *px, char *out, size_t cap);

#endif
