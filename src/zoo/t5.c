#include "zoo/t5.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * T5 relative-position bucketing (Raffel et al.; mirrors the HF reference).
 * @param rel (int)
 * @param bidirectional (bool)
 * @param num_buckets (int)
 * @param max_distance (int)
 * @return (int)
 */
static int t5_rel_bucket(int rel, bool bidirectional, int num_buckets, int max_distance) {
    int bucket = 0;
    int n;
    if (bidirectional) {
        num_buckets /= 2;
        if (rel > 0)
            bucket += num_buckets;
        n = abs(rel);
    } else {
        n = rel < 0 ? -rel : 0;
    }
    int max_exact = num_buckets / 2;
    if (n < max_exact) {
        bucket += n;
    } else {
        int v = max_exact + (int)(logf((float)n / (float)max_exact) /
                                  logf((float)max_distance / (float)max_exact) *
                                  (float)(num_buckets - max_exact));
        if (v > num_buckets - 1)
            v = num_buckets - 1;
        bucket += v;
    }
    return bucket;
}

/**
 * Build the [1, H, Sq, Sk] relative attention bias by gathering from rel_bias.
 * @param rel_bias (Parameter*)
 * @param n_head (int)
 * @param num_buckets (int)
 * @param seq_q (int)
 * @param seq_k (int)
 * @param bidirectional (bool)
 * @return (Tensor*)
 */
static Tensor* t5_build_rel_bias(Parameter* rel_bias, int n_head, int num_buckets, int seq_q,
                                 int seq_k, bool bidirectional) {
    if (!rel_bias || !rel_bias->tensor)
        return NULL;

    int flat_n        = n_head * seq_q * seq_k;
    int idx_shape[1]  = {flat_n};
    TensorConfig icfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* idx = tensor_empty(idx_shape, 1, &icfg);
    if (!idx)
        return NULL;
    float* idx_data = (float*)tensor_data_ptr(idx);
    if (!idx_data)
        return NULL;
    for (int h = 0; h < n_head; h++) {
        for (int i = 0; i < seq_q; i++) {
            for (int j = 0; j < seq_k; j++) {
                int b = t5_rel_bucket(j - i, bidirectional, num_buckets, 128);
                idx_data[((size_t)h * seq_q + i) * seq_k + j] = (float)(h * num_buckets + b);
            }
        }
    }
    idx->is_executed = true;

    int flat_shape[1] = {n_head * num_buckets};
    ReshapeParams frp = {flat_shape, 1};
    Tensor* flat_bias = uop_reshape(rel_bias->tensor, &frp);
    if (!flat_bias)
        return NULL;

    Tensor* gathered = uop_gather(flat_bias, idx, 0);
    if (!gathered)
        return NULL;

    int out_shape[4]  = {1, n_head, seq_q, seq_k};
    ReshapeParams orp = {out_shape, 4};
    return uop_reshape(gathered, &orp);
}

/**
 * Expand the [1, H, Sq, Sk] bias across the batch to match score shape.
 * @param bias (Tensor*)
 * @param batch (int)
 * @return (Tensor*)
 */
static Tensor* t5_batch_bias(Tensor* bias, int batch) {
    if (!bias || batch <= 1)
        return bias;
    int shape[4]    = {batch, bias->shape[1], bias->shape[2], bias->shape[3]};
    ExpandParams ep = {shape, 4};
    return uop_expand(bias, &ep);
}

/**
 * T5-Small config: 6 layers, 8 heads, d_model 512, d_ff 2048.
 * @return (T5Config)
 */
T5Config cml_zoo_t5_config_small(void) {
    return (T5Config){.vocab_size   = 32128,
                      .n_layer      = 6,
                      .n_head       = 8,
                      .d_model      = 512,
                      .d_ff         = 2048,
                      .max_position = 512,
                      .num_buckets  = 32};
}

/**
 * T5-Base config: 12 layers, 12 heads, d_model 768, d_ff 3072.
 * @return (T5Config)
 */
T5Config cml_zoo_t5_config_base(void) {
    return (T5Config){.vocab_size   = 32128,
                      .n_layer      = 12,
                      .n_head       = 12,
                      .d_model      = 768,
                      .d_ff         = 3072,
                      .max_position = 512,
                      .num_buckets  = 32};
}

/**
 * T5-Large config: 24 layers, 16 heads, d_model 1024, d_ff 4096.
 * @return (T5Config)
 */
T5Config cml_zoo_t5_config_large(void) {
    return (T5Config){.vocab_size   = 32128,
                      .n_layer      = 24,
                      .n_head       = 16,
                      .d_model      = 1024,
                      .d_ff         = 4096,
                      .max_position = 512,
                      .num_buckets  = 32};
}

typedef struct {
    Module base;
    LayerNorm* norm1;
    MultiHeadAttention* self_attn;
    LayerNorm* norm2;
    Sequential* mlp;
    Parameter* rel_bias;
    int n_head;
    int num_buckets;
} T5EncoderBlock;

/**
 * T5 encoder block forward: pre-norm self-attention with relative bias, then residual ReLU MLP.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_enc_block_forward(Module* module, Tensor* input) {
    T5EncoderBlock* block = (T5EncoderBlock*)module;
    if (!block || !input)
        return NULL;

    Tensor* normed = module_forward((Module*)block->norm1, input);
    if (!normed)
        return NULL;

    int seq = input->ndim == 3 ? input->shape[1] : input->shape[0];
    Tensor* bias =
        t5_build_rel_bias(block->rel_bias, block->n_head, block->num_buckets, seq, seq, true);
    if (bias && input->ndim == 3)
        bias = t5_batch_bias(bias, input->shape[0]);

    Tensor* attn_out =
        multihead_attention_forward_bias(block->self_attn, normed, normed, normed, NULL, bias);
    if (!attn_out)
        return NULL;

    Tensor* x = tensor_add(input, attn_out);
    if (!x)
        return NULL;

    normed = module_forward((Module*)block->norm2, x);
    if (!normed)
        return NULL;

    Tensor* mlp_out = module_forward((Module*)block->mlp, normed);
    if (!mlp_out)
        return NULL;

    return tensor_add(x, mlp_out);
}

/**
 * Free a T5 encoder block's norms, self-attention and MLP.
 * @param module (Module*)
 * @return (void)
 */
static void t5_enc_block_free(Module* module) {
    T5EncoderBlock* block = (T5EncoderBlock*)module;
    if (!block)
        return;
    if (block->norm1)
        module_free((Module*)block->norm1);
    if (block->self_attn)
        module_free((Module*)block->self_attn);
    if (block->norm2)
        module_free((Module*)block->norm2);
    if (block->mlp)
        module_free((Module*)block->mlp);
    cml_free(block);
}

/**
 * Build a T5 encoder block (self-attn + ReLU MLP) with a relative-bias param and residual init.
 * @param d_model (int)
 * @param n_head (int)
 * @param d_ff (int)
 * @param num_buckets (int)
 * @param n_layer (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_t5_enc_block(int d_model, int n_head, int d_ff, int num_buckets, int n_layer,
                                   DType dtype, DeviceType device) {
    T5EncoderBlock* block = cml_malloc(sizeof(T5EncoderBlock));
    if (!block)
        return NULL;

    if (module_init((Module*)block, "T5EncoderBlock", t5_enc_block_forward, t5_enc_block_free) !=
        0) {
        cml_free(block);
        return NULL;
    }

    block->n_head      = n_head;
    block->num_buckets = num_buckets;

    block->norm1     = nn_layernorm(d_model, 1e-6f, true, dtype, device);
    block->self_attn = nn_multihead_attention(d_model, n_head, 0.0f, dtype, device);
    block->norm2     = nn_layernorm(d_model, 1e-6f, true, dtype, device);

    block->mlp = nn_sequential();
    sequential_add(block->mlp, (Module*)nn_linear(d_model, d_ff, dtype, device, false));
    sequential_add(block->mlp, (Module*)nn_relu(false));
    Linear* mlp_proj = nn_linear(d_ff, d_model, dtype, device, false);
    sequential_add(block->mlp, (Module*)mlp_proj);

    TensorConfig tcfg = {
        .dtype  = dtype,
        .device = device,
    };
    int bias_shape[] = {n_head, num_buckets};
    Tensor* bias_t   = tensor_zeros(bias_shape, 2, &tcfg);
    module_add_parameter((Module*)block, bias_t, "rel_pos_bias", true);
    block->rel_bias = module_get_parameter((Module*)block, "rel_pos_bias");

    float scale = zoo_residual_scale(n_layer);
    zoo_scale_param(mlp_proj ? mlp_proj->weight : NULL, scale);
    zoo_scale_param(block->self_attn ? block->self_attn->W_o : NULL, scale);

    if (!block->norm1 || !block->self_attn || !block->norm2 || !block->mlp || !block->rel_bias) {
        module_free((Module*)block);
        return NULL;
    }
    zoo_adopt_params((Module*)block, (Module*)block->norm1, "norm1");
    zoo_adopt_params((Module*)block, (Module*)block->self_attn, "self_attn");
    zoo_adopt_params((Module*)block, (Module*)block->norm2, "norm2");
    zoo_adopt_params((Module*)block, (Module*)block->mlp, "mlp");

    return (Module*)block;
}

typedef struct {
    Module base;
    LayerNorm* norm1;
    MultiHeadAttention* self_attn;
    LayerNorm* norm2;
    MultiHeadAttention* cross_attn;
    LayerNorm* norm3;
    Sequential* mlp;
    Parameter* self_rel_bias;
    int n_head;
    int num_buckets;
} T5DecoderBlock;

/**
 * Decoder self-attention sublayer: pre-norm causal self-attn with relative bias + residual.
 * @param block (T5DecoderBlock*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_dec_self_attn(T5DecoderBlock* block, Tensor* input) {
    Tensor* normed = module_forward((Module*)block->norm1, input);
    if (!normed)
        return NULL;

    int seq = input->ndim == 3 ? input->shape[1] : input->shape[0];
    Tensor* bias =
        t5_build_rel_bias(block->self_rel_bias, block->n_head, block->num_buckets, seq, seq, false);
    if (bias && input->ndim == 3)
        bias = t5_batch_bias(bias, input->shape[0]);

    Tensor* mask = nn_causal_mask(seq, seq);
    if (!mask)
        return NULL;

    Tensor* self_out =
        multihead_attention_forward_bias(block->self_attn, normed, normed, normed, mask, bias);
    if (!self_out)
        return NULL;

    return tensor_add(input, self_out);
}

/**
 * Module forward hook for a decoder block: runs self-attention only (no cross-attn memory).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_dec_block_forward(Module* module, Tensor* input) {
    T5DecoderBlock* block = (T5DecoderBlock*)module;
    if (!block || !input)
        return NULL;

    return t5_dec_self_attn(block, input);
}

/**
 * Full decoder block: self-attention, cross-attention over encoder @p memory, then ReLU MLP.
 * @param block (T5DecoderBlock*)
 * @param input (Tensor*)
 * @param memory (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_dec_block_forward_with_memory(T5DecoderBlock* block, Tensor* input,
                                                Tensor* memory) {
    if (!block || !input)
        return NULL;

    Tensor* x = t5_dec_self_attn(block, input);
    if (!x)
        return NULL;

    Tensor* normed = module_forward((Module*)block->norm2, x);
    if (!normed)
        return NULL;

    Tensor* cross_out =
        multihead_attention_forward(block->cross_attn, normed, memory, memory, NULL);
    if (!cross_out)
        return NULL;

    x = tensor_add(x, cross_out);
    if (!x)
        return NULL;

    normed = module_forward((Module*)block->norm3, x);
    if (!normed)
        return NULL;

    Tensor* mlp_out = module_forward((Module*)block->mlp, normed);
    if (!mlp_out)
        return NULL;

    return tensor_add(x, mlp_out);
}

/**
 * Free a T5 decoder block's norms, self-attention, cross-attention and MLP.
 * @param module (Module*)
 * @return (void)
 */
static void t5_dec_block_free(Module* module) {
    T5DecoderBlock* block = (T5DecoderBlock*)module;
    if (!block)
        return;
    if (block->norm1)
        module_free((Module*)block->norm1);
    if (block->self_attn)
        module_free((Module*)block->self_attn);
    if (block->norm2)
        module_free((Module*)block->norm2);
    if (block->cross_attn)
        module_free((Module*)block->cross_attn);
    if (block->norm3)
        module_free((Module*)block->norm3);
    if (block->mlp)
        module_free((Module*)block->mlp);
    cml_free(block);
}

/**
 * Build a T5 decoder block (causal self-attn + cross-attn + ReLU MLP) with residual init.
 * @param d_model (int)
 * @param n_head (int)
 * @param d_ff (int)
 * @param num_buckets (int)
 * @param n_layer (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_t5_dec_block(int d_model, int n_head, int d_ff, int num_buckets, int n_layer,
                                   DType dtype, DeviceType device) {
    T5DecoderBlock* block = cml_malloc(sizeof(T5DecoderBlock));
    if (!block)
        return NULL;

    if (module_init((Module*)block, "T5DecoderBlock", t5_dec_block_forward, t5_dec_block_free) !=
        0) {
        cml_free(block);
        return NULL;
    }

    block->n_head      = n_head;
    block->num_buckets = num_buckets;

    block->norm1     = nn_layernorm(d_model, 1e-6f, true, dtype, device);
    block->self_attn = nn_multihead_attention(d_model, n_head, 0.0f, dtype, device);
    multihead_attention_set_flash(block->self_attn, false, true);

    block->norm2      = nn_layernorm(d_model, 1e-6f, true, dtype, device);
    block->cross_attn = nn_multihead_attention(d_model, n_head, 0.0f, dtype, device);

    block->norm3 = nn_layernorm(d_model, 1e-6f, true, dtype, device);
    block->mlp   = nn_sequential();
    sequential_add(block->mlp, (Module*)nn_linear(d_model, d_ff, dtype, device, false));
    sequential_add(block->mlp, (Module*)nn_relu(false));
    Linear* mlp_proj = nn_linear(d_ff, d_model, dtype, device, false);
    sequential_add(block->mlp, (Module*)mlp_proj);

    TensorConfig tcfg = {
        .dtype  = dtype,
        .device = device,
    };
    int bias_shape[] = {n_head, num_buckets};
    Tensor* bias_t   = tensor_zeros(bias_shape, 2, &tcfg);
    module_add_parameter((Module*)block, bias_t, "self_rel_pos_bias", true);
    block->self_rel_bias = module_get_parameter((Module*)block, "self_rel_pos_bias");

    float scale = zoo_residual_scale(n_layer);
    zoo_scale_param(mlp_proj ? mlp_proj->weight : NULL, scale);
    zoo_scale_param(block->self_attn ? block->self_attn->W_o : NULL, scale);
    zoo_scale_param(block->cross_attn ? block->cross_attn->W_o : NULL, scale);

    if (!block->norm1 || !block->self_attn || !block->norm2 || !block->cross_attn ||
        !block->norm3 || !block->mlp || !block->self_rel_bias) {
        module_free((Module*)block);
        return NULL;
    }
    zoo_adopt_params((Module*)block, (Module*)block->norm1, "norm1");
    zoo_adopt_params((Module*)block, (Module*)block->self_attn, "self_attn");
    zoo_adopt_params((Module*)block, (Module*)block->norm2, "norm2");
    zoo_adopt_params((Module*)block, (Module*)block->cross_attn, "cross_attn");
    zoo_adopt_params((Module*)block, (Module*)block->norm3, "norm3");
    zoo_adopt_params((Module*)block, (Module*)block->mlp, "mlp");

    return (Module*)block;
}

typedef struct {
    Module base;
    Embedding* shared_embed;
    ModuleList* enc_blocks;
    LayerNorm* enc_norm;
    ModuleList* dec_blocks;
    LayerNorm* dec_norm;
    Linear* lm_head;
    int n_enc_layer;
    int n_dec_layer;
    int d_model;
    int vocab_size;
} T5Model;

/**
 * Module forward hook: runs the T5 encoder over @p input.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_forward(Module* module, Tensor* input) { return t5_encode(module, input); }

/**
 * Free the T5 shared embedding, encoder/decoder block lists, norms and LM head.
 * @param module (Module*)
 * @return (void)
 */
static void t5_free(Module* module) {
    T5Model* t5 = (T5Model*)module;
    if (!t5)
        return;
    if (t5->shared_embed)
        module_free((Module*)t5->shared_embed);
    if (t5->enc_blocks)
        module_free((Module*)t5->enc_blocks);
    if (t5->enc_norm)
        module_free((Module*)t5->enc_norm);
    if (t5->dec_blocks)
        module_free((Module*)t5->dec_blocks);
    if (t5->dec_norm)
        module_free((Module*)t5->dec_norm);
    if (t5->lm_head)
        module_free((Module*)t5->lm_head);
    cml_free(t5);
}

/**
 * Encode @p input token ids: shared embedding, the encoder block stack, then the final norm.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* t5_encode(Module* module, Tensor* input) {
    T5Model* t5 = (T5Model*)module;
    if (!t5 || !input)
        return NULL;

    Tensor* x = module_forward((Module*)t5->shared_embed, input);
    if (!x)
        return NULL;

    for (int i = 0; i < t5->n_enc_layer; i++) {
        Module* block = module_list_get(t5->enc_blocks, i);
        if (!block)
            return NULL;
        x = module_forward(block, x);
        if (!x)
            return NULL;
    }

    return module_forward((Module*)t5->enc_norm, x);
}

/**
 * Decode @p tgt against encoder @p memory: embed, run decoder blocks, final norm and LM head.
 * @param module (Module*)
 * @param tgt (Tensor*)
 * @param memory (Tensor*)
 * @return (Tensor*)
 */
Tensor* t5_decode(Module* module, Tensor* tgt, Tensor* memory) {
    T5Model* t5 = (T5Model*)module;
    if (!t5 || !tgt || !memory)
        return NULL;

    Tensor* x = module_forward((Module*)t5->shared_embed, tgt);
    if (!x)
        return NULL;

    for (int i = 0; i < t5->n_dec_layer; i++) {
        T5DecoderBlock* block = (T5DecoderBlock*)module_list_get(t5->dec_blocks, i);
        if (!block)
            return NULL;
        x = t5_dec_block_forward_with_memory(block, x, memory);
        if (!x)
            return NULL;
    }

    x = module_forward((Module*)t5->dec_norm, x);
    if (!x)
        return NULL;

    return module_forward((Module*)t5->lm_head, x);
}

/**
 * Build a T5 encoder-decoder from @p config: shared embedding, N enc/dec blocks and LM head.
 * @param config (T5Config*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_t5_create(T5Config* config, DType dtype, DeviceType device) {
    if (!config)
        return NULL;

    T5Model* t5 = cml_malloc(sizeof(T5Model));
    if (!t5)
        return NULL;

    if (module_init((Module*)t5, "T5", t5_forward, t5_free) != 0) {
        cml_free(t5);
        return NULL;
    }

    t5->n_enc_layer = config->n_layer;
    t5->n_dec_layer = config->n_layer;
    t5->d_model     = config->d_model;
    t5->vocab_size  = config->vocab_size;

    t5->shared_embed = nn_embedding(config->vocab_size, config->d_model, -1, dtype, device);

    t5->enc_blocks = nn_module_list();
    for (int i = 0; i < config->n_layer; i++)
        module_list_append(t5->enc_blocks, create_t5_enc_block(config->d_model, config->n_head,
                                                               config->d_ff, config->num_buckets,
                                                               config->n_layer, dtype, device));
    t5->enc_norm = nn_layernorm(config->d_model, 1e-6f, true, dtype, device);

    t5->dec_blocks = nn_module_list();
    for (int i = 0; i < config->n_layer; i++)
        module_list_append(t5->dec_blocks, create_t5_dec_block(config->d_model, config->n_head,
                                                               config->d_ff, config->num_buckets,
                                                               config->n_layer, dtype, device));
    t5->dec_norm = nn_layernorm(config->d_model, 1e-6f, true, dtype, device);

    t5->lm_head = nn_linear(config->d_model, config->vocab_size, dtype, device, false);

    if (!t5->shared_embed || !t5->enc_blocks || !t5->enc_norm || !t5->dec_blocks || !t5->dec_norm ||
        !t5->lm_head || t5->enc_blocks->num_modules != config->n_layer ||
        t5->dec_blocks->num_modules != config->n_layer) {
        module_free((Module*)t5);
        return NULL;
    }
    zoo_adopt_params((Module*)t5, (Module*)t5->shared_embed, "shared");
    zoo_adopt_params((Module*)t5, (Module*)t5->enc_blocks, "encoder");
    zoo_adopt_params((Module*)t5, (Module*)t5->enc_norm, "encoder_norm");
    zoo_adopt_params((Module*)t5, (Module*)t5->dec_blocks, "decoder");
    zoo_adopt_params((Module*)t5, (Module*)t5->dec_norm, "decoder_norm");
    zoo_adopt_params((Module*)t5, (Module*)t5->lm_head, "lm_head");

    LOG_INFO("Created T5 (%d layers, %d hidden, %d heads, %d vocab)", config->n_layer,
             config->d_model, config->n_head, config->vocab_size);
    return (Module*)t5;
}
