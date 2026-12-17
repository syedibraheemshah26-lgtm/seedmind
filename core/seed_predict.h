/* The predictive core: continuous embeddings and a context network.
 *
 * Language is not assembled from slots. Every token the seed reads is folded
 * into a small distributed embedding, a context network learns to predict the
 * next token's vector from the last few, and a bounded table of context
 * buckets remembers which token actually followed. Training is online: the
 * prediction error at each token updates the vectors it came from, so the
 * model sharpens on every sentence, question and code block.
 *
 * The whole model lives in the cortex map (a reserved region laid out at
 * open), so it grows, sharpens and travels with the organ.
 */
#ifndef SEED_PREDICT_H
#define SEED_PREDICT_H

#include <stddef.h>
#include <stdint.h>

#define SM_PX_DIM 32        /* embedding width */
#define SM_PX_VOCAB 16384   /* token slots (hashed, open addressing) */
#define SM_PX_CONTEXT 3     /* tokens of context the network reads */
#define SM_PX_NEXT 8        /* continuations remembered per context bucket */
#define SM_PX_MIN_BYTES (8ull << 20)
#define SM_PX_MAX_BYTES (32ull << 20)

typedef struct sm_predict sm_predict;

/* The bytes a cortex grant sets aside for the model: an eighth of the grant,
 * between 8 and 32 MB. Sparse until written, so a big grant costs nothing. */
uint64_t sm_predict_bytes(uint64_t max_bytes);

/* Bind the model to its region inside the cortex map, creating it in place if
 * the magic is absent. Returns NULL when the region is too small. */
sm_predict *sm_predict_attach(void *base, size_t bytes);
void sm_predict_detach(sm_predict *px);

/* Train on one passage: context counts and the prediction gradient. */
void sm_predict_learn(sm_predict *px, const char *text);

/* The running mean of the next-token loss (nats), and how many tokens that
 * mean covers. */
double sm_predict_loss(const sm_predict *px);
uint64_t sm_predict_tokens(const sm_predict *px);
/* True once the model has read enough to be worth speaking through. */
int sm_predict_ready(const sm_predict *px);

/* The mean next-token loss on `text`, computed without learning from it. */
double sm_predict_eval(sm_predict *px, const char *text);
double sm_predict_eval_acc(sm_predict *px, const char *text);

/* Compose up to `sentences` sentences conditioned on `prompt`, biased towards
 * the words in `bias` (the cortex's own retrieval). Returns the characters
 * written, 0 when the model has nothing to say. */
size_t sm_predict_say(sm_predict *px, const char *prompt, const char *bias, char *out,
                      size_t cap, int sentences, float temperature);

/* How sure the model is of its first continuation (0..1). */
float sm_predict_confidence(sm_predict *px, const char *prompt);

/* JSON: tokens, vocabulary, contexts, loss, readiness. */
void sm_predict_stats(const sm_predict *px, char *out, size_t cap);

#endif
