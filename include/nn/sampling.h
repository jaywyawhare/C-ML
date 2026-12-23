#ifndef CML_NN_SAMPLING_H
#define CML_NN_SAMPLING_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Scale a logits row in place by 1/temperature (no-op for temperature <= 0 or == 1).
 * @param logits (float*)
 * @param n (int)
 * @param temperature (float)
 * @return (void)
 */
void cml_logits_temperature(float* logits, int n, float temperature);

/**
 * Penalize already-seen tokens in place: divide positive logits by penalty, multiply negative ones.
 * @param logits (float*)
 * @param n (int)
 * @param tokens (const int*) - seen token ids; out-of-range ids are ignored
 * @param num_tokens (int)
 * @param penalty (float)
 * @return (void)
 */
void cml_logits_repetition_penalty(float* logits, int n, const int* tokens, int num_tokens,
                                   float penalty);

/**
 * Top-k filter in place: mask every logit below the k-th largest to -inf. Returns kept count.
 * @param logits (float*)
 * @param n (int)
 * @param k (int)
 * @return (int)
 */
int cml_logits_top_k(float* logits, int n, int k);

/**
 * Nucleus filter in place: keep the most likely tokens up to probability top_p, the rest get -inf.
 * @param logits (float*)
 * @param n (int)
 * @param top_p (float)
 * @return (int) - number of tokens kept
 */
int cml_logits_top_p(float* logits, int n, float top_p);

/**
 * Min-p filter in place: mask tokens whose probability is below min_p times the highest one.
 * @param logits (float*)
 * @param n (int)
 * @param min_p (float)
 * @return (int) - number of tokens kept
 */
int cml_logits_min_p(float* logits, int n, float min_p);

/**
 * Add per-token biases to the logits in place.
 * @param logits (float*)
 * @param n (int)
 * @param ids (const int*) - out-of-range ids are ignored
 * @param biases (const float*) - one per id; -inf bans the token
 * @param count (int) - no-op when <= 0
 * @return (void)
 */
void cml_logits_bias(float* logits, int n, const int* ids, const float* biases, int count);

/**
 * Ban tokens in place by setting their logits to -inf.
 * @param logits (float*)
 * @param n (int)
 * @param ids (const int*) - out-of-range ids are ignored
 * @param count (int) - no-op when <= 0
 * @return (void)
 */
void cml_logits_suppress_tokens(float* logits, int n, const int* ids, int count);

/**
 * Apply frequency and presence penalties to logits in place from the token history.
 * @param logits (float*)
 * @param n (int)
 * @param history (const int*)
 * @param hist_len (int)
 * @param frequency_penalty (float)
 * @param presence_penalty (float)
 * @return (void)
 */
void cml_logits_frequency_presence_penalty(float* logits, int n, const int* history, int hist_len,
                                           float frequency_penalty, float presence_penalty);

/**
 * Mask to -inf every token that would repeat an n-gram from the history; returns kept count.
 * @param logits (float*)
 * @param n (int)
 * @param history (const int*)
 * @param hist_len (int)
 * @param ngram_size (int)
 * @return (int)
 */
int cml_logits_no_repeat_ngram(float* logits, int n, const int* history, int hist_len,
                               int ngram_size);

/**
 * Locally typical filter in place: mask tokens outside the typical_p set to -inf.
 * @param logits (float*)
 * @param n (int)
 * @param typical_p (float)
 * @return (int) - number of tokens kept
 */
int cml_logits_typical(float* logits, int n, float typical_p);

#ifdef __cplusplus
}
#endif

#endif
