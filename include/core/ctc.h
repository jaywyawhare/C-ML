#ifndef CML_CORE_CTC_H
#define CML_CORE_CTC_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * CTC loss for one sequence via log-space forward-backward; optionally writes the [T*C] gradient.
 * @param log_probs (const float*)
 * @param T (int)
 * @param C (int)
 * @param targets (const int*)
 * @param target_len (int)
 * @param blank (int)
 * @param grad (float*)
 * @return (float)
 */
float cml_ctc_loss(const float* log_probs, int T, int C, const int* targets, int target_len,
                   int blank, float* grad);

#ifdef __cplusplus
}
#endif

#endif
