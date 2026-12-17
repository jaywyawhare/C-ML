#ifndef CML_NN_SERVING_H
#define CML_NN_SERVING_H

#include "tensor/tensor.h"
#include "nn/llm_ops.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLPagedKVCache CMLPagedKVCache;

#define CML_SERVING_MAX_BATCH 64
#define CML_SERVING_MAX_QUEUE 1024

typedef enum {
    CML_SEQ_STATUS_QUEUED = 0,
    CML_SEQ_STATUS_PREFILL,
    CML_SEQ_STATUS_DECODING,
    CML_SEQ_STATUS_FINISHED,
    CML_SEQ_STATUS_ERROR,
} CMLSequenceStatus;

typedef int (*CMLServingForwardFn)(void* model, const int* tokens, int num_tokens, int position,
                                   float* logits_out, int vocab_size);

typedef struct CMLSequenceRequest {
    int request_id;
    int* prompt_tokens;
    int num_prompt_tokens;
    int max_new_tokens;
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    int no_repeat_ngram_size;
    const int* logit_bias_ids;
    const float* logit_bias_values;
    int logit_bias_count;
    uint64_t seed;

    uint32_t rng_state;
    CMLSequenceStatus status;
    int paged_seq_id;
    int* generated_tokens;
    int num_generated;
    int gen_capacity;
    int current_pos;

    double submit_time_ms;
    double first_token_time_ms;
    double finish_time_ms;
} CMLSequenceRequest;

typedef struct CMLServingStats {
    size_t total_requests;
    size_t completed_requests;
    size_t active_sequences;
    size_t total_tokens_generated;
    double avg_time_to_first_token_ms;
    double avg_tokens_per_second;
    double total_time_ms;
} CMLServingStats;

typedef struct CMLServingConfig {
    int max_batch_size;
    int max_queue_size;
    int max_seq_len;
    int max_new_tokens_default;
    float temperature_default;
    float top_p_default;
} CMLServingConfig;

typedef struct CMLServingContext {
    CMLServingConfig config;

    CMLSequenceRequest** queue;
    int queue_head;
    int queue_tail;
    int queue_count;
    int queue_capacity;

    CMLSequenceRequest** active_batch;
    int batch_size;

    CMLPagedKVCache* kv_cache;

    CMLServingStats stats;
    int next_request_id;

    CMLServingForwardFn forward_fn;
    void* model;
    int vocab_size;
    int eos_token_id;
} CMLServingContext;

CMLServingConfig cml_serving_default_config(void);

CMLServingContext* cml_serving_create(const CMLServingConfig* config);

void cml_serving_free(CMLServingContext* ctx);

/**
 * KV cache is not owned; caller must keep it alive
 * @param ctx (CMLServingContext*)
 * @param cache (CMLPagedKVCache*)
 * @return (void)
 */
void cml_serving_set_kv_cache(CMLServingContext* ctx, CMLPagedKVCache* cache);

/**
 * Attach the model forward callback used by cml_serving_step; negative eos_token_id disables EOS.
 * position 0 starts a new sequence; the callback has no sequence handle, so each step decodes one
 * token of one request and a request runs to completion before the next one starts.
 * @param ctx (CMLServingContext*)
 * @param forward_fn (CMLServingForwardFn)
 * @param model (void*)
 * @param vocab_size (int)
 * @param eos_token_id (int)
 * @return (void)
 */
void cml_serving_set_model(CMLServingContext* ctx, CMLServingForwardFn forward_fn, void* model,
                           int vocab_size, int eos_token_id);

/**
 * Returns request_id on success, -1 on failure (e.g. queue full).
 * prompt_tokens is copied internally. max_new_tokens 0 = use config default.
 * @param ctx (CMLServingContext*)
 * @param prompt_tokens (const int*)
 * @param num_tokens (int)
 * @param max_new_tokens (int)
 * @return (int)
 */
int cml_serving_submit(CMLServingContext* ctx, const int* prompt_tokens, int num_tokens,
                       int max_new_tokens);

/**
 * Run one scheduling iteration. Returns number of active sequences.
 * @param ctx (CMLServingContext*)
 * @return (int)
 */
int cml_serving_step(CMLServingContext* ctx);

CMLSequenceStatus cml_serving_get_status(CMLServingContext* ctx, int request_id);

/**
 * Returns pointer to internal token array (do not free), or NULL if not found.
 * @param ctx (CMLServingContext*)
 * @param request_id (int)
 * @param out_count (int*)
 * @return (const int*)
 */
const int* cml_serving_get_tokens(CMLServingContext* ctx, int request_id, int* out_count);

int cml_serving_finish_request(CMLServingContext* ctx, int request_id);

/**
 * Cancel a request: finalize it if active, or drop it from the queue (preserving FIFO order) if
 * still queued. Returns 0 on success, -1 if the request is unknown.
 * @param ctx (CMLServingContext*)
 * @param request_id (int)
 * @return (int)
 */
int cml_serving_cancel(CMLServingContext* ctx, int request_id);

CMLServingStats cml_serving_get_stats(const CMLServingContext* ctx);

#ifdef __cplusplus
}
#endif

#endif
