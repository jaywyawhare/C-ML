#ifndef CML_NN_LAYERS_TRANSFORMER_H
#define CML_NN_LAYERS_TRANSFORMER_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FlashAttentionConfig {
    bool enabled;
    int block_size_q;
    int block_size_kv;
    bool causal;
} FlashAttentionConfig;

typedef struct MultiHeadAttention {
    Module base;
    int embed_dim;
    int num_heads;
    int head_dim;
    float dropout;
    Parameter* W_q;
    Parameter* W_k;
    Parameter* W_v;
    Parameter* W_o;
    Parameter* b_q;
    Parameter* b_k;
    Parameter* b_v;
    Parameter* b_o;
    bool use_flash;
    bool flash_causal;
    FlashAttentionConfig flash_config;
} MultiHeadAttention;

MultiHeadAttention* nn_multihead_attention(int embed_dim, int num_heads, float dropout, DType dtype,
                                           DeviceType device);
MultiHeadAttention* nn_multihead_attention_ex(int embed_dim, int num_heads, float dropout,
                                              bool key_bias, DType dtype, DeviceType device);
Tensor* multihead_attention_forward(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                    Tensor* value, Tensor* mask);
/**
 * Like multihead_attention_forward, plus an additive attention bias
 * broadcastable to the per-head score shape [B, H, S_q, S_k] (T5-style).
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @return (Tensor*)
 */
Tensor* multihead_attention_forward_bias(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                         Tensor* value, Tensor* mask, Tensor* attn_bias);

typedef struct TransformerEncoderLayer {
    Module base;
    int d_model;
    int nhead;
    int dim_feedforward;
    float dropout;
    MultiHeadAttention* self_attn;
    Parameter* linear1_weight;
    Parameter* linear1_bias;
    Parameter* linear2_weight;
    Parameter* linear2_bias;
    Parameter* norm1_weight;
    Parameter* norm1_bias;
    Parameter* norm2_weight;
    Parameter* norm2_bias;
    float norm_eps;
} TransformerEncoderLayer;

TransformerEncoderLayer* nn_transformer_encoder_layer(int d_model, int nhead, int dim_feedforward,
                                                      float dropout, DType dtype,
                                                      DeviceType device);

typedef struct TransformerEncoder {
    Module base;
    int num_layers;
    int d_model;
    TransformerEncoderLayer** layers;
    Parameter* norm_weight;
    Parameter* norm_bias;
    float norm_eps;
} TransformerEncoder;

TransformerEncoder* nn_transformer_encoder(int d_model, int nhead, int dim_feedforward,
                                           float dropout, int num_layers, DType dtype,
                                           DeviceType device);

typedef struct TransformerDecoderLayer {
    Module base;
    int d_model;
    int nhead;
    int dim_feedforward;
    float dropout;
    MultiHeadAttention* self_attn;
    MultiHeadAttention* cross_attn;
    Parameter* linear1_weight;
    Parameter* linear1_bias;
    Parameter* linear2_weight;
    Parameter* linear2_bias;
    Parameter* norm1_weight;
    Parameter* norm1_bias;
    Parameter* norm2_weight;
    Parameter* norm2_bias;
    Parameter* norm3_weight;
    Parameter* norm3_bias;
    float norm_eps;
} TransformerDecoderLayer;

TransformerDecoderLayer* nn_transformer_decoder_layer(int d_model, int nhead, int dim_feedforward,
                                                      float dropout, DType dtype,
                                                      DeviceType device);

Tensor* transformer_decoder_layer_forward(TransformerDecoderLayer* layer, Tensor* tgt,
                                          Tensor* memory, Tensor* tgt_mask, Tensor* memory_mask);

typedef struct TransformerDecoder {
    Module base;
    int num_layers;
    int d_model;
    TransformerDecoderLayer** layers;
    Parameter* norm_weight;
    Parameter* norm_bias;
    float norm_eps;
} TransformerDecoder;

TransformerDecoder* nn_transformer_decoder(int d_model, int nhead, int dim_feedforward,
                                           float dropout, int num_layers, DType dtype,
                                           DeviceType device);

typedef struct KVCache {
    Tensor* key_cache;
    Tensor* value_cache;
    int max_seq_len;
    int current_len;
} KVCache;

KVCache* kv_cache_create(int batch, int num_heads, int max_seq_len, int head_dim, DType dtype,
                         DeviceType device);

void kv_cache_free(KVCache* cache);

void kv_cache_reset(KVCache* cache);

Tensor* flash_attention_forward(MultiHeadAttention* mha, Tensor* query, Tensor* key, Tensor* value,
                                Tensor* mask, FlashAttentionConfig* config);

Tensor* multihead_attention_forward_cached(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                           Tensor* value, Tensor* mask, KVCache* cache);

void multihead_attention_set_flash(MultiHeadAttention* mha, bool enabled, bool causal);

Tensor* nn_causal_mask(int seq_q, int seq_k);

#ifdef __cplusplus
}
#endif

#endif
