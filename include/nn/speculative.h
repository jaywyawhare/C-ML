#ifndef CML_NN_SPECULATIVE_H
#define CML_NN_SPECULATIVE_H

#include "tensor/tensor.h"
#include "nn/llama.h"
#include "nn/llm_ops.h"
#include "core/logging.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_SPEC_MAX_DRAFT_TOKENS 16

typedef struct CMLSpeculativeConfig {
    int num_draft_tokens;
    float temperature;
    float top_p;
    int top_k;
    bool do_sample;
    bool stochastic_accept;
} CMLSpeculativeConfig;

typedef struct CMLSpeculativeResult {
    int* accepted_tokens;
    int num_accepted;
    int num_drafted;
    int num_verified;
    float acceptance_rate;
    double draft_time_ms;
    double verify_time_ms;
    double total_time_ms;
} CMLSpeculativeResult;

typedef Tensor* (*CMLModelForwardFn)(void* model_ctx, const int* token_ids, int seq_len);

typedef int (*CMLSampleTokenFn)(void* model_ctx, Tensor* logits, float temperature);

typedef struct CMLSpeculativeDecoder {
    CMLSpeculativeConfig config;

    void* draft_model_ctx;
    CMLModelForwardFn draft_forward;
    CMLSampleTokenFn draft_sample;

    void* target_model_ctx;
    CMLModelForwardFn target_forward;
    CMLSampleTokenFn target_sample;

    int vocab_size;

    int ngram_n;

    size_t total_drafted;
    size_t total_accepted;
    size_t total_steps;
} CMLSpeculativeDecoder;

CMLSpeculativeConfig cml_speculative_default_config(void);

CMLSpeculativeDecoder* cml_speculative_create(const CMLSpeculativeConfig* config, int vocab_size);

void cml_speculative_free(CMLSpeculativeDecoder* decoder);

void cml_speculative_set_draft_model(CMLSpeculativeDecoder* dec, void* ctx,
                                     CMLModelForwardFn forward_fn, CMLSampleTokenFn sample_fn);

void cml_speculative_set_target_model(CMLSpeculativeDecoder* dec, void* ctx,
                                      CMLModelForwardFn forward_fn, CMLSampleTokenFn sample_fn);

/**
 * Enable model-free prompt-lookup drafting: draft tokens come from the most recent occurrence of
 * the context's trailing n-gram. Pass n <= 0 to disable and fall back to the draft model.
 * @param dec (CMLSpeculativeDecoder*)
 * @param n (int)
 * @return (void)
 */
void cml_speculative_set_ngram_draft(CMLSpeculativeDecoder* dec, int n);

/**
 * Drafts K tokens, verifies with target model, accepts matching tokens.
 * Returns heap-allocated result (free with cml_speculative_result_free).
 * @param dec (CMLSpeculativeDecoder*)
 * @param prefix_tokens (const int*)
 * @param prefix_len (int)
 * @return (CMLSpeculativeResult*)
 */
CMLSpeculativeResult* cml_speculative_decode_step(CMLSpeculativeDecoder* dec,
                                                  const int* prefix_tokens, int prefix_len);

void cml_speculative_result_free(CMLSpeculativeResult* result);

float cml_speculative_acceptance_rate(const CMLSpeculativeDecoder* dec);

#ifdef __cplusplus
}
#endif

#endif
