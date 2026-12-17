#ifndef CML_NN_LLAMA_H
#define CML_NN_LLAMA_H

#include "tensor/tensor.h"
#include "nn/llm_ops.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLLLaMAConfig {
    int vocab_size;
    int hidden_size;
    int intermediate_size;
    int num_layers;
    int num_heads;
    int num_kv_heads;
    int max_seq_len;
    float rope_theta;
    float rms_norm_eps;
    int tensor_parallel_size;
    int tensor_parallel_rank;
} CMLLLaMAConfig;

CMLLLaMAConfig cml_llama_config_7b(void);
CMLLLaMAConfig cml_llama_config_13b(void);
CMLLLaMAConfig cml_llama_config_70b(void);

typedef struct CMLLLaMALayer {
    Tensor* q_proj;
    Tensor* k_proj;
    Tensor* v_proj;
    Tensor* o_proj;

    Tensor* gate_proj;
    Tensor* up_proj;
    Tensor* down_proj;

    Tensor* input_layernorm;
    Tensor* post_attn_layernorm;

    CMLKVCache* kv_cache;
} CMLLLaMALayer;

typedef struct CMLLLaMAModel {
    CMLLLaMAConfig config;

    Tensor* embed_tokens;
    Tensor* norm;
    Tensor* lm_head;

    CMLLLaMALayer** layers;
    int num_layers;

    CMLTokenizer* tokenizer;

    bool weights_loaded;
    int current_seq_len;
} CMLLLaMAModel;

typedef struct CMLGenerationConfig {
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float typical_p;
    float repetition_penalty;
    float frequency_penalty;
    float presence_penalty;
    int no_repeat_ngram_size;
    const int* logit_bias_ids;
    const float* logit_bias_values;
    int logit_bias_count;
    const char** stop_sequences;
    int num_stop_sequences;
    uint64_t seed;
    int min_new_tokens;
    int max_new_tokens;
    int eos_token_id;
    bool do_sample;
} CMLGenerationConfig;

typedef struct CMLGenerationResult {
    int* token_ids;
    int num_tokens;
    char* text;
    float* token_logprobs;
    int num_logprobs;
    float total_time_ms;
    float tokens_per_second;
} CMLGenerationResult;

CMLGenerationConfig cml_generation_default_config(void);

CMLLLaMAModel* cml_llama_create(const CMLLLaMAConfig* config);
void cml_llama_free(CMLLLaMAModel* model);

int cml_llama_load_gguf(CMLLLaMAModel* model, const char* filepath);

/**
 * Read a LLaMA config from GGUF metadata (general.architecture "llama").
 * @param filepath const char* - GGUF file
 * @param out CMLLLaMAConfig* - receives the config
 * @return int - 0 on success, -1 if unreadable or not a LLaMA file
 */
int cml_llama_config_from_gguf(const char* filepath, CMLLLaMAConfig* out);

Tensor* cml_llama_forward(CMLLLaMAModel* model, const int* token_ids, int seq_len);
Tensor* cml_llama_forward_last(CMLLLaMAModel* model, const int* token_ids, int seq_len);
Tensor* cml_llama_layer_forward(CMLLLaMAModel* model, CMLLLaMALayer* layer, Tensor* hidden,
                                int start_pos);

CMLGenerationResult* cml_llama_generate(CMLLLaMAModel* model, const char* prompt,
                                        const CMLGenerationConfig* config);
void cml_generation_result_free(CMLGenerationResult* result);

int cml_llama_sample_token(Tensor* logits, const CMLGenerationConfig* config, const int* history,
                           int history_len, float* out_logprob);

void cml_llama_reset(CMLLLaMAModel* model);
void cml_llama_print_config(const CMLLLaMAConfig* config);

#ifdef __cplusplus
}
#endif

#endif
