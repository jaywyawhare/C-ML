#ifndef CML_LLM_OPS_H
#define CML_LLM_OPS_H

#include "tensor/tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLKVCache {
    Tensor* key_cache;
    Tensor* value_cache;
    int max_seq_len;
    int current_len;
    int num_kv_heads;
    int head_dim;
    int window;
    int num_sink;
} CMLKVCache;

/**
 * Softmax over each row of a matrix, in place.
 * @param data (float*) - row-major [rows, cols]
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
void cml_softmax_rows_inplace(float* data, int rows, int cols);

/**
 * Softmax of one row of logits at a temperature.
 * @param in (const float*)
 * @param n (int) - length of in and out
 * @param t (float) - temperature, must be > 0
 * @param out (float*)
 * @return (void)
 */
void cml_softmax_row_temp(const float* in, int n, float t, float* out);

float cml_attn_dot(const float* a, const float* b, int n);
void cml_attn_mix_rows(const float* w, const float* rows, size_t stride, int n, int dim,
                       float* out);

CMLKVCache* cml_kv_cache_create(int max_seq_len, int num_kv_heads, int head_dim);

void cml_kv_cache_free(CMLKVCache* cache);

int cml_kv_cache_append(CMLKVCache* cache, Tensor* new_key, Tensor* new_value);

/**
 * Limit the cache to its first num_sink rows plus the most recent window rows.
 * @param cache (CMLKVCache*)
 * @param window (int) - <= 0 removes the limit
 * @param num_sink (int) - num_sink + window must not exceed max_seq_len
 * @return (void)
 */
void cml_kv_cache_set_window(CMLKVCache* cache, int window, int num_sink);

void cml_kv_cache_reset(CMLKVCache* cache);

Tensor* cml_kv_cache_get_keys(CMLKVCache* cache);

Tensor* cml_kv_cache_get_values(CMLKVCache* cache);

typedef struct CMLGQAConfig {
    int num_heads;
    int num_kv_heads;
    int head_dim;
    float scale;
    bool causal;
    int window_size;
    int num_sink_tokens;
    bool use_alibi;
} CMLGQAConfig;

typedef struct CMLFlashAttentionConfig {
    int tile_size_q;
    int tile_size_kv;
    bool enabled;
} CMLFlashAttentionConfig;

CMLFlashAttentionConfig cml_flash_attention_default_config(void);

/**
 * Write the num_heads ALiBi per-head slopes into out (geometric sequence 2^(-8i/n)).
 * @param num_heads (int)
 * @param out (float*)
 * @return (void)
 */
void cml_alibi_slopes(int num_heads, float* out);

/**
 * Fold one KV tile into a Q tile's online-softmax state (row_max, row_sum, acc).
 * @param row_max (float*)
 * @param row_sum (float*)
 * @param acc (float*)
 * @param scores (float*)
 * @param q_head (const float*)
 * @param q_stride (int)
 * @param tq_len (int)
 * @param q_pos0 (int)
 * @param k_head (const float*)
 * @param v_head (const float*)
 * @param kv_stride (int)
 * @param tkv_len (int)
 * @param kv_pos0 (int)
 * @param head_dim (int)
 * @param scale (float)
 * @param causal (bool)
 * @param window_size (int)
 * @param num_sink (int)
 * @param alibi_slope (float)
 * @return (void)
 */
void cml_flash_attention_fold_tile(float* row_max, float* row_sum, float* acc, float* scores,
                                   const float* q_head, int q_stride, int tq_len, int q_pos0,
                                   const float* k_head, const float* v_head, int kv_stride,
                                   int tkv_len, int kv_pos0, int head_dim, float scale, bool causal,
                                   int window_size, int num_sink, float alibi_slope);

/**
 * Flash GQA forward with online softmax; Q [B,S,H*D], K/V [B,KV,Hkv*D], returns [B,S,H*D].
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @param flash_config (const CMLFlashAttentionConfig*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_flash_forward(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config,
                              const CMLFlashAttentionConfig* flash_config);

Tensor* cml_gqa_flash_forward_cached(Tensor* Q, Tensor* K, Tensor* V, CMLKVCache* kv_cache,
                                     const CMLGQAConfig* config,
                                     const CMLFlashAttentionConfig* flash_config);

/**
 * Grouped query attention forward; Q [B,S,H*D], K/V [B,KV,Hkv*D], returns [B,S,H*D].
 * @param Q (Tensor*)
 * @param K (Tensor*)
 * @param V (Tensor*)
 * @param config (const CMLGQAConfig*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_gqa_forward(Tensor* Q, Tensor* K, Tensor* V, const CMLGQAConfig* config, Tensor* mask);

Tensor* cml_gqa_forward_cached(Tensor* Q, Tensor* K, Tensor* V, CMLKVCache* kv_cache,
                               const CMLGQAConfig* config);

typedef enum {
    CML_ROPE_SCALING_NONE = 0,
    CML_ROPE_SCALING_LINEAR,
    CML_ROPE_SCALING_NTK,
} CMLRoPEScalingType;

typedef struct CMLRoPEConfig {
    int dim;
    int max_seq_len;
    float base;
    CMLRoPEScalingType scaling;
    float scaling_factor;
} CMLRoPEConfig;

/**
 * Apply RoPE to x [batch, seq_len, num_heads, head_dim] starting at start_pos.
 * @param x (Tensor*)
 * @param start_pos (int)
 * @param config (const CMLRoPEConfig*)
 * @return (Tensor*)
 */
Tensor* cml_rope_forward(Tensor* x, int start_pos, const CMLRoPEConfig* config);

typedef struct CMLMoEConfig {
    int num_experts;
    int top_k;
    int input_dim;
    int hidden_dim;
    float capacity_factor;
    bool normalize_weights;
} CMLMoEConfig;

typedef struct CMLMoELayer {
    CMLMoEConfig config;
    Tensor* gate_weight;
    Tensor** expert_w1;
    Tensor** expert_w2;
    int ref_count;
} CMLMoELayer;

CMLMoELayer* cml_moe_create(const CMLMoEConfig* config);

void cml_moe_free(CMLMoELayer* moe);

/**
 * MoE forward pass on input [batch, seq_len, input_dim], returning the same shape.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_moe_forward(CMLMoELayer* moe, Tensor* input);

/**
 * Softmax gate weights of a mixture-of-experts layer.
 * @param moe (CMLMoELayer*)
 * @param input (Tensor*) - [batch, seq_len, input_dim] or [tokens, input_dim]
 * @return (Tensor*) - [tokens, num_experts] with tokens = batch * seq_len, NULL on error
 */
Tensor* cml_moe_get_routing(CMLMoELayer* moe, Tensor* input);

typedef struct CMLBPEMerge {
    char* pair;
    int new_token_id;
} CMLBPEMerge;

typedef struct CMLTokenizer {
    char** vocab;
    int vocab_size;
    CMLBPEMerge* merges;
    int num_merges;
    int* token_to_id;
    int hash_size;
    int bos_token_id;
    int eos_token_id;
    int pad_token_id;
    int unk_token_id;
    float* scores;
    int* merge_rank;
    char** merge_keys;
    bool add_bos;
    bool add_space_prefix;
    bool legacy_merges;
} CMLTokenizer;

CMLTokenizer* cml_tokenizer_create(char** vocab, int vocab_size, char** merge_pairs,
                                   int num_merges);

/**
 * Train a byte-level BPE tokenizer on corpus up to target_vocab_size.
 * @param corpus (const char**)
 * @param num_docs (int)
 * @param target_vocab_size (int)
 * @return (CMLTokenizer*)
 */
CMLTokenizer* cml_tokenizer_train(const char** corpus, int num_docs, int target_vocab_size);

void cml_tokenizer_free(CMLTokenizer* tok);

int* cml_tokenizer_encode(CMLTokenizer* tok, const char* text, int* num_tokens);

char* cml_tokenizer_decode(CMLTokenizer* tok, const int* tokens, int num_tokens);

void cml_tokenizer_set_special(CMLTokenizer* tok, int bos, int eos, int pad, int unk);

/**
 * Switch a tokenizer to SentencePiece BPE, ranking merges by its merge list, else by score.
 * @param tok CMLTokenizer* - tokenizer to switch
 * @param scores const float* - one merge score per vocab entry
 * @param add_bos bool - prepend the BOS id when encoding
 * @param add_space_prefix bool - prepend a space before encoding
 * @return int - 0 on success, -1 on bad arguments or allocation failure
 */
int cml_tokenizer_set_sentencepiece(CMLTokenizer* tok, const float* scores, bool add_bos,
                                    bool add_space_prefix);

int cml_tokenizer_vocab_size(const CMLTokenizer* tok);

#ifdef __cplusplus
}
#endif

#endif
