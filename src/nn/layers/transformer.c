#include "nn/layers/transformer.h"
#include "nn/layers/dropout.h"
#include "nn/init.h"
#include "nn/llm_ops.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "tensor/realize.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "autograd/autograd.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "alloc/cml_allocator.h"

/**
 * Compose LayerNorm over the last dim from primitives so it records into the IR (fully lazy):
 * normalize with eps, then apply the optional affine weight/bias. NULL on op failure.
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param bias (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
static Tensor* apply_layernorm(Tensor* x, Tensor* weight, Tensor* bias, float eps) {
    if (!x)
        return NULL;
    int last_dim    = x->ndim - 1;
    ReduceParams rp = {.dims = &last_dim, .num_dims = 1, .keepdim = true};

    Tensor* mean = uop_mean(x, &rp);
    if (!mean)
        return NULL;
    Tensor* centered = uop_sub(x, mean);
    if (!centered)
        return NULL;
    Tensor* sq = uop_mul(centered, centered);
    if (!sq)
        return NULL;
    Tensor* var = uop_mean(sq, &rp);
    if (!var)
        return NULL;

    TensorConfig cfg = {
        .dtype = x->dtype, .device = x->device, .has_dtype = true, .has_device = true};
    Tensor* eps_t = tensor_full(var->shape, var->ndim, &cfg, eps);
    if (!eps_t)
        return NULL;

    Tensor* std = uop_sqrt(uop_add(var, eps_t));
    if (!std)
        return NULL;
    Tensor* norm = uop_div(centered, std);
    if (!norm)
        return NULL;

    if (weight && bias) {
        ExpandParams ep = {.new_shape = x->shape, .new_ndim = x->ndim};
        Tensor* w_b     = uop_expand(weight, &ep);
        Tensor* b_b     = uop_expand(bias, &ep);
        if (!w_b || !b_b)
            return NULL;
        Tensor* scaled = uop_mul(w_b, norm);
        if (!scaled)
            return NULL;
        return uop_add(scaled, b_b);
    }
    return norm;
}

/**
 * Module-interface forward: self-attention with query=key=value=input and no mask.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mha_module_forward(Module* module, Tensor* input) {
    MultiHeadAttention* mha = (MultiHeadAttention*)module;
    return multihead_attention_forward(mha, input, input, input, NULL);
}

/**
 * Free the MultiHeadAttention module; projection parameters are released by module_free.
 * @param module (Module*)
 * @return (void)
 */
static void mha_free(Module* module) {
    MultiHeadAttention* mha = (MultiHeadAttention*)module;
    if (!mha)
        return;
    cml_free(mha);
}

/**
 * Construct a torch.nn.MultiheadAttention; embed_dim must be divisible by num_heads. Allocates the
 * four Q/K/V/O projection weights (Xavier) and biases (zeros). Returns NULL on failure.
 * @param embed_dim (int)
 * @param num_heads (int)
 * @param dropout (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (MultiHeadAttention*)
 */
MultiHeadAttention* nn_multihead_attention(int embed_dim, int num_heads, float dropout, DType dtype,
                                           DeviceType device) {
    return nn_multihead_attention_ex(embed_dim, num_heads, dropout, true, dtype, device);
}

/**
 * As nn_multihead_attention; with key_bias false the key projection has no bias (b_k is NULL,
 * as in Whisper's k_proj). Returns NULL on failure.
 * @param embed_dim (int)
 * @param num_heads (int)
 * @param dropout (float)
 * @param key_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (MultiHeadAttention*)
 */
MultiHeadAttention* nn_multihead_attention_ex(int embed_dim, int num_heads, float dropout,
                                              bool key_bias, DType dtype, DeviceType device) {
    if (num_heads <= 0 || embed_dim <= 0 || embed_dim % num_heads != 0) {
        LOG_ERROR("embed_dim (%d) must be divisible by num_heads (%d)", embed_dim, num_heads);
        return NULL;
    }

    MultiHeadAttention* mha = cml_malloc(sizeof(MultiHeadAttention));
    if (!mha) {
        LOG_ERROR("Failed to allocate MultiHeadAttention");
        return NULL;
    }

    if (module_init((Module*)mha, "MultiHeadAttention", mha_module_forward, mha_free) != 0) {
        cml_free(mha);
        return NULL;
    }

    mha->embed_dim    = embed_dim;
    mha->num_heads    = num_heads;
    mha->head_dim     = embed_dim / num_heads;
    mha->dropout      = dropout;
    mha->use_flash    = false;
    mha->flash_causal = false;
    mha->flash_config = (FlashAttentionConfig){
        .enabled = true, .block_size_q = 64, .block_size_kv = 64, .causal = false};

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};

    int weight_shape[] = {embed_dim, embed_dim};
    int bias_shape[]   = {embed_dim};

    struct {
        const char* w_name;
        const char* b_name;
        Parameter** w_ptr;
        Parameter** b_ptr;
    } params[] = {
        {"W_q", "b_q", &mha->W_q, &mha->b_q},
        {"W_k", "b_k", &mha->W_k, &mha->b_k},
        {"W_v", "b_v", &mha->W_v, &mha->b_v},
        {"W_o", "b_o", &mha->W_o, &mha->b_o},
    };

    for (int i = 0; i < 4; i++) {
        Tensor* w = tensor_empty(weight_shape, 2, &config);
        if (!w) {
            module_free((Module*)mha);
            return NULL;
        }
        nn_init_xavier(w, embed_dim, embed_dim);

        if (module_add_parameter((Module*)mha, w, params[i].w_name, true) != 0) {
            tensor_free(w);
            module_free((Module*)mha);
            return NULL;
        }
        *params[i].w_ptr = module_get_parameter((Module*)mha, params[i].w_name);

        *params[i].b_ptr = NULL;
        if (params[i].b_ptr == &mha->b_k && !key_bias)
            continue;
        Tensor* b = tensor_zeros(bias_shape, 1, &config);
        if (!b) {
            module_free((Module*)mha);
            return NULL;
        }

        if (module_add_parameter((Module*)mha, b, params[i].b_name, true) != 0) {
            tensor_free(b);
            module_free((Module*)mha);
            return NULL;
        }
        *params[i].b_ptr = module_get_parameter((Module*)mha, params[i].b_name);
    }

    return mha;
}

/**
 * [seq_q, seq_k] causal mask, nonzero where key j is after query i (bottom-right aligned).
 * @param seq_q (int)
 * @param seq_k (int)
 * @return (Tensor*)
 */
Tensor* nn_causal_mask(int seq_q, int seq_k) {
    if (seq_q <= 0 || seq_k <= 0)
        return NULL;
    int shape[2]     = {seq_q, seq_k};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* mask = tensor_empty(shape, 2, &cfg);
    if (!mask)
        return NULL;
    float* data = (float*)tensor_data_ptr(mask);
    if (!data) {
        tensor_free(mask);
        return NULL;
    }
    int q_off = seq_k > seq_q ? seq_k - seq_q : 0;
    for (int i = 0; i < seq_q; i++)
        for (int j = 0; j < seq_k; j++)
            data[(size_t)i * seq_k + j] = j > i + q_off ? 1.0f : 0.0f;
    mask->is_executed = true;
    return mask;
}

/**
 * Scaled dot-product attention with dropout on the attention probabilities (training only):
 * softmax(QK^T/sqrt(d) + bias, masked where mask != 0) -> dropout(p) -> @ V.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @param p (float)
 * @return (Tensor*)
 */
static Tensor* sdpa_with_dropout(Tensor* q, Tensor* k, Tensor* v, Tensor* mask, Tensor* attn_bias,
                                 float p) {
    int perm[]       = {0, 1, 3, 2};
    PermuteParams pp = {.perm = perm, .num_dims = 4};
    Tensor* kt       = uop_permute(k, &pp);
    Tensor* scores   = kt ? uop_matmul(q, kt) : NULL;
    int one[4]       = {1, 1, 1, 1};
    Tensor* scale_t  = uop_fill(one, 4, 1.0f / sqrtf((float)q->shape[3]));
    Tensor* scaled   = scores && scale_t ? uop_mul(scores, scale_t) : NULL;
    if (scaled && attn_bias)
        scaled = uop_add(scaled, attn_bias);
    if (scaled && mask)
        scaled = uop_masked_fill(scaled, mask, -1e9f);
    Tensor* probs   = scaled ? uop_softmax(scaled, 3) : NULL;
    Tensor* dropped = probs ? nn_dropout_apply(probs, p, true) : NULL;
    return dropped ? uop_matmul(dropped, v) : NULL;
}

/**
 * Multi-head attention: project Q/K/V, run flash or SDPA attention per head, recombine and project
 * out.
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mha_forward_impl(MultiHeadAttention* mha, Tensor* query, Tensor* key, Tensor* value,
                                Tensor* mask, Tensor* attn_bias) {
    if (!mha || !query || !key || !value) {
        LOG_ERROR("MultiHeadAttention forward: NULL input");
        return NULL;
    }
    if (query->ndim != 3 || key->ndim != 3 || value->ndim != 3) {
        LOG_ERROR("MultiHeadAttention forward: expected 3D inputs [batch, seq, embed_dim]");
        return NULL;
    }

    int batch     = query->shape[0];
    int seq_q     = query->shape[1];
    int seq_k     = key->shape[1];
    int embed_dim = mha->embed_dim;
    int num_heads = mha->num_heads;
    int head_dim  = mha->head_dim;

    Tensor* Q = uop_linear(query, mha->W_q->tensor, mha->b_q->tensor);
    Tensor* K = uop_linear(key, mha->W_k->tensor, mha->b_k ? mha->b_k->tensor : NULL);
    Tensor* V = uop_linear(value, mha->W_v->tensor, mha->b_v->tensor);
    if (!Q || !K || !V)
        return NULL;

    bool track_grad =
        autograd_is_grad_enabled() &&
        (tensor_requires_grad(Q) || tensor_requires_grad(K) || tensor_requires_grad(V));

    bool attn_drop_active = module_is_training((Module*)mha) && mha->dropout > 0.0f;
    if (mha->use_flash && seq_q >= 512 && !attn_bias && !mask && !track_grad && !attn_drop_active) {
        CMLGQAConfig gqa_cfg = {
            .num_heads    = num_heads,
            .num_kv_heads = num_heads,
            .head_dim     = head_dim,
            .scale        = 1.0f / sqrtf((float)head_dim),
            .causal       = mha->flash_causal,
            .window_size  = 0,
        };
        CMLFlashAttentionConfig flash_cfg = {
            .tile_size_q  = mha->flash_config.block_size_q,
            .tile_size_kv = mha->flash_config.block_size_kv,
            .enabled      = true,
        };

        Tensor* attn = cml_gqa_flash_forward(Q, K, V, &gqa_cfg, &flash_cfg);
        if (!attn)
            return NULL;
        return uop_linear(attn, mha->W_o->tensor, mha->b_o->tensor);
    }

    Tensor* own_mask = NULL;
    if (!mask && mha->flash_causal) {
        mask = own_mask = nn_causal_mask(seq_q, seq_k);
        if (!mask)
            return NULL;
    }

    int q_shape4[]    = {batch, seq_q, num_heads, head_dim};
    ReshapeParams qrp = {.new_shape = q_shape4, .new_ndim = 4};
    int k_shape4[]    = {batch, seq_k, num_heads, head_dim};
    ReshapeParams krp = {.new_shape = k_shape4, .new_ndim = 4};
    int v_shape4[]    = {batch, seq_k, num_heads, head_dim};
    ReshapeParams vrp = {.new_shape = v_shape4, .new_ndim = 4};

    Tensor* Q_r = uop_reshape(Q, &qrp);
    Tensor* K_r = uop_reshape(K, &krp);
    Tensor* V_r = uop_reshape(V, &vrp);
    if (!Q_r || !K_r || !V_r) {
        tensor_free(own_mask);
        return NULL;
    }

    int perm4[]       = {0, 2, 1, 3};
    PermuteParams pp4 = {.perm = perm4, .num_dims = 4};
    Tensor* Q_h       = uop_permute(Q_r, &pp4);
    Tensor* K_h       = uop_permute(K_r, &pp4);
    Tensor* V_h       = uop_permute(V_r, &pp4);
    if (!Q_h || !K_h || !V_h) {
        tensor_free(own_mask);
        return NULL;
    }

    bool attn_dropout = module_is_training((Module*)mha) && mha->dropout > 0.0f;
    Tensor* attn_out  = attn_dropout
                            ? sdpa_with_dropout(Q_h, K_h, V_h, mask, attn_bias, mha->dropout)
                            : uop_scaled_dot_product_attention_bias(Q_h, K_h, V_h, mask, attn_bias);
    tensor_free(own_mask);
    if (!attn_out)
        return NULL;

    Tensor* attn_t = uop_permute(attn_out, &pp4);
    if (!attn_t)
        return NULL;

    int out_shape3[]  = {batch, seq_q, embed_dim};
    ReshapeParams orp = {.new_shape = out_shape3, .new_ndim = 3};
    Tensor* concat    = uop_reshape(attn_t, &orp);
    if (!concat)
        return NULL;

    return uop_linear(concat, mha->W_o->tensor, mha->b_o->tensor);
}

/**
 * Multi-head attention over (query, key, value) with an optional mask. NULL on failure.
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* multihead_attention_forward(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                    Tensor* value, Tensor* mask) {
    return mha_forward_impl(mha, query, key, value, mask, NULL);
}

/**
 * As multihead_attention_forward but adds attn_bias to the attention scores (e.g. ALiBi/relative
 * position). This forces the standard SDPA path. NULL on failure.
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @return (Tensor*)
 */
Tensor* multihead_attention_forward_bias(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                         Tensor* value, Tensor* mask, Tensor* attn_bias) {
    return mha_forward_impl(mha, query, key, value, mask, attn_bias);
}

/**
 * Post-norm encoder layer forward: self-attention, residual, LN1, then FFN, residual, LN2.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* encoder_layer_forward(Module* module, Tensor* input) {
    TransformerEncoderLayer* layer = (TransformerEncoderLayer*)module;
    if (!layer || !input)
        return NULL;
    if (input->ndim != 3) {
        LOG_ERROR("TransformerEncoderLayer forward: expected 3D input [batch, seq, d_model]");
        return NULL;
    }

    bool training = module_is_training(module);
    Tensor* attn  = multihead_attention_forward(layer->self_attn, input, input, input, NULL);
    attn          = nn_dropout_apply(attn, layer->dropout, training);
    if (!attn)
        return NULL;
    Tensor* x1 = uop_add(input, attn);
    if (!x1)
        return NULL;
    Tensor* x1_ln = apply_layernorm(x1, layer->norm1_weight->tensor, layer->norm1_bias->tensor,
                                    layer->norm_eps);
    if (!x1_ln)
        return NULL;

    Tensor* ff1 = uop_linear(x1_ln, layer->linear1_weight->tensor, layer->linear1_bias->tensor);
    if (!ff1)
        return NULL;
    Tensor* ff1_act = nn_dropout_apply(uop_relu(ff1), layer->dropout, training);
    if (!ff1_act)
        return NULL;
    Tensor* ff2 = uop_linear(ff1_act, layer->linear2_weight->tensor, layer->linear2_bias->tensor);
    ff2         = nn_dropout_apply(ff2, layer->dropout, training);
    if (!ff2)
        return NULL;

    Tensor* x2 = uop_add(x1_ln, ff2);
    if (!x2)
        return NULL;
    return apply_layernorm(x2, layer->norm2_weight->tensor, layer->norm2_bias->tensor,
                           layer->norm_eps);
}

/**
 * Free the encoder layer and its owned self-attention submodule.
 * @param module (Module*)
 * @return (void)
 */
static void encoder_layer_free(Module* module) {
    TransformerEncoderLayer* layer = (TransformerEncoderLayer*)module;
    if (!layer)
        return;
    if (layer->self_attn)
        module_free((Module*)layer->self_attn);
    cml_free(layer);
}

/**
 * Register `tensor` as a named parameter and return the stored Parameter. Frees `tensor` (if the
 * add fails) and `module`, returning NULL on failure, so callers can `return NULL` directly.
 * @param module (Module*)
 * @param tensor (Tensor*)
 * @param name (const char*)
 * @return (Parameter*)
 */
static Parameter* add_named_param(Module* module, Tensor* tensor, const char* name) {
    if (!tensor) {
        module_free(module);
        return NULL;
    }
    if (module_add_parameter(module, tensor, name, true) != 0) {
        tensor_free(tensor);
        module_free(module);
        return NULL;
    }
    return module_get_parameter(module, name);
}

/**
 * Register the FFN linear1/linear2 parameters with Xavier weights and zero biases.
 * @param module (Module*)
 * @param d_model (int)
 * @param dim_feedforward (int)
 * @param config (TensorConfig*)
 * @param l1w (Parameter**)
 * @param l1b (Parameter**)
 * @param l2w (Parameter**)
 * @param l2b (Parameter**)
 * @return (int)
 */
static int add_ffn_params(Module* module, int d_model, int dim_feedforward, TensorConfig* config,
                          Parameter** l1w, Parameter** l1b, Parameter** l2w, Parameter** l2b) {
    int l1_w_shape[] = {dim_feedforward, d_model};
    int l1_b_shape[] = {dim_feedforward};
    int l2_w_shape[] = {d_model, dim_feedforward};
    int l2_b_shape[] = {d_model};

    Tensor* t = tensor_empty(l1_w_shape, 2, config);
    if (t)
        nn_init_xavier(t, d_model, dim_feedforward);
    *l1w = add_named_param(module, t, "linear1_weight");
    if (!*l1w)
        return -1;

    *l1b = add_named_param(module, tensor_zeros(l1_b_shape, 1, config), "linear1_bias");
    if (!*l1b)
        return -1;

    t = tensor_empty(l2_w_shape, 2, config);
    if (t)
        nn_init_xavier(t, dim_feedforward, d_model);
    *l2w = add_named_param(module, t, "linear2_weight");
    if (!*l2w)
        return -1;

    *l2b = add_named_param(module, tensor_zeros(l2_b_shape, 1, config), "linear2_bias");
    return *l2b ? 0 : -1;
}

/**
 * Register one layer-norm gamma/beta pair (ones/zeros) under `weight_name`/`bias_name`.
 * Returns -1 on allocation failure.
 * @param module (Module*)
 * @param d_model (int)
 * @param config (TensorConfig*)
 * @param weight_name (const char*)
 * @param bias_name (const char*)
 * @param weight (Parameter**)
 * @param bias (Parameter**)
 * @return (int)
 */
static int add_norm_pair(Module* module, int d_model, TensorConfig* config, const char* weight_name,
                         const char* bias_name, Parameter** weight, Parameter** bias) {
    int norm_shape[] = {d_model};
    *weight          = add_named_param(module, tensor_ones(norm_shape, 1, config), weight_name);
    if (!*weight)
        return -1;
    *bias = add_named_param(module, tensor_zeros(norm_shape, 1, config), bias_name);
    return *bias ? 0 : -1;
}

/**
 * Construct a TransformerEncoderLayer: self-attention, the FFN pair, and two LayerNorms (eps
 * 1e-5). Returns NULL on failure.
 * @param d_model (int)
 * @param nhead (int)
 * @param dim_feedforward (int)
 * @param dropout (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (TransformerEncoderLayer*)
 */
TransformerEncoderLayer* nn_transformer_encoder_layer(int d_model, int nhead, int dim_feedforward,
                                                      float dropout, DType dtype,
                                                      DeviceType device) {
    TransformerEncoderLayer* layer = cml_malloc(sizeof(TransformerEncoderLayer));
    if (!layer) {
        LOG_ERROR("Failed to allocate TransformerEncoderLayer");
        return NULL;
    }

    if (module_init((Module*)layer, "TransformerEncoderLayer", encoder_layer_forward,
                    encoder_layer_free) != 0) {
        cml_free(layer);
        return NULL;
    }

    layer->d_model         = d_model;
    layer->nhead           = nhead;
    layer->dim_feedforward = dim_feedforward;
    layer->dropout         = dropout;
    layer->norm_eps        = 1e-5f;

    layer->self_attn = nn_multihead_attention(d_model, nhead, dropout, dtype, device);
    if (!layer->self_attn ||
        module_adopt((Module*)layer, (Module*)layer->self_attn, "self_attn") != 0) {
        module_free((Module*)layer);
        return NULL;
    }

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};

    if (add_ffn_params((Module*)layer, d_model, dim_feedforward, &config, &layer->linear1_weight,
                       &layer->linear1_bias, &layer->linear2_weight, &layer->linear2_bias) != 0)
        return NULL;

    if (add_norm_pair((Module*)layer, d_model, &config, "norm1_weight", "norm1_bias",
                      &layer->norm1_weight, &layer->norm1_bias) != 0 ||
        add_norm_pair((Module*)layer, d_model, &config, "norm2_weight", "norm2_bias",
                      &layer->norm2_weight, &layer->norm2_bias) != 0)
        return NULL;

    return layer;
}

/**
 * torch.nn.TransformerEncoder forward: run the stacked encoder layers in sequence, then a final
 * LayerNorm. Frees intermediate tensors it owns. NULL on NULL args or layer failure.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* transformer_encoder_forward(Module* module, Tensor* input) {
    TransformerEncoder* enc = (TransformerEncoder*)module;
    if (!enc || !input)
        return NULL;

    Tensor* x   = input;
    bool owns_x = false;

    for (int i = 0; i < enc->num_layers; i++) {
        Tensor* out = module_forward((Module*)enc->layers[i], x);
        if (owns_x)
            tensor_free(x);
        if (!out)
            return NULL;
        x      = out;
        owns_x = true;
    }

    Tensor* out =
        apply_layernorm(x, enc->norm_weight->tensor, enc->norm_bias->tensor, enc->norm_eps);
    if (owns_x)
        tensor_free(x);
    return out;
}

/**
 * Free the TransformerEncoder and every encoder layer it owns.
 * @param module (Module*)
 * @return (void)
 */
static void transformer_encoder_free(Module* module) {
    TransformerEncoder* enc = (TransformerEncoder*)module;
    if (!enc)
        return;
    if (enc->layers) {
        for (int i = 0; i < enc->num_layers; i++) {
            if (enc->layers[i])
                module_free((Module*)enc->layers[i]);
        }
        cml_free(enc->layers);
    }
    cml_free(enc);
}

/**
 * Construct a TransformerEncoder stacking num_layers encoder layers plus a final LayerNorm.
 * Returns NULL on failure.
 * @param d_model (int)
 * @param nhead (int)
 * @param dim_feedforward (int)
 * @param dropout (float)
 * @param num_layers (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (TransformerEncoder*)
 */
TransformerEncoder* nn_transformer_encoder(int d_model, int nhead, int dim_feedforward,
                                           float dropout, int num_layers, DType dtype,
                                           DeviceType device) {
    TransformerEncoder* enc = cml_malloc(sizeof(TransformerEncoder));
    if (!enc)
        return NULL;

    if (module_init((Module*)enc, "TransformerEncoder", transformer_encoder_forward,
                    transformer_encoder_free) != 0) {
        cml_free(enc);
        return NULL;
    }

    enc->d_model    = d_model;
    enc->num_layers = num_layers;
    enc->norm_eps   = 1e-5f;

    enc->layers = cml_malloc(num_layers * sizeof(TransformerEncoderLayer*));
    if (!enc->layers) {
        module_free((Module*)enc);
        return NULL;
    }

    for (int i = 0; i < num_layers; i++) {
        enc->layers[i] =
            nn_transformer_encoder_layer(d_model, nhead, dim_feedforward, dropout, dtype, device);
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "layers.%d", i);
        if (!enc->layers[i] || module_adopt((Module*)enc, (Module*)enc->layers[i], prefix) != 0) {
            enc->num_layers = enc->layers[i] ? i + 1 : i;
            module_free((Module*)enc);
            return NULL;
        }
    }

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int norm_shape[]    = {d_model};

    Tensor* nw = tensor_ones(norm_shape, 1, &config);
    if (!nw) {
        module_free((Module*)enc);
        return NULL;
    }
    if (module_add_parameter((Module*)enc, nw, "norm_weight", true) != 0) {
        tensor_free(nw);
        module_free((Module*)enc);
        return NULL;
    }
    enc->norm_weight = module_get_parameter((Module*)enc, "norm_weight");

    Tensor* nb = tensor_zeros(norm_shape, 1, &config);
    if (!nb) {
        module_free((Module*)enc);
        return NULL;
    }
    if (module_add_parameter((Module*)enc, nb, "norm_bias", true) != 0) {
        tensor_free(nb);
        module_free((Module*)enc);
        return NULL;
    }
    enc->norm_bias = module_get_parameter((Module*)enc, "norm_bias");

    return enc;
}

/**
 * Module-interface forward: decoder-only pass (no cross-attention memory and no masks).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* decoder_layer_forward_wrapper(Module* module, Tensor* input) {
    TransformerDecoderLayer* layer = (TransformerDecoderLayer*)module;
    return transformer_decoder_layer_forward(layer, input, NULL, NULL, NULL);
}

/**
 * Post-norm decoder layer forward: self-attention, cross-attention over memory (if any), FFN, each
 * with residual and LayerNorm.
 * @param layer (TransformerDecoderLayer*)
 * @param tgt (Tensor*)
 * @param memory (Tensor*)
 * @param tgt_mask (Tensor*)
 * @param memory_mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* transformer_decoder_layer_forward(TransformerDecoderLayer* layer, Tensor* tgt,
                                          Tensor* memory, Tensor* tgt_mask, Tensor* memory_mask) {
    if (!layer || !tgt)
        return NULL;
    if (tgt->ndim != 3)
        return NULL;

    bool training     = module_is_training((Module*)layer);
    Tensor* self_attn = multihead_attention_forward(layer->self_attn, tgt, tgt, tgt, tgt_mask);
    self_attn         = nn_dropout_apply(self_attn, layer->dropout, training);
    if (!self_attn)
        return NULL;
    Tensor* x1 = uop_add(tgt, self_attn);
    if (!x1)
        return NULL;
    Tensor* x = apply_layernorm(x1, layer->norm1_weight->tensor, layer->norm1_bias->tensor,
                                layer->norm_eps);
    if (!x)
        return NULL;

    if (memory) {
        Tensor* cross_attn =
            multihead_attention_forward(layer->cross_attn, x, memory, memory, memory_mask);
        cross_attn = nn_dropout_apply(cross_attn, layer->dropout, training);
        if (!cross_attn)
            return NULL;
        Tensor* x2 = uop_add(x, cross_attn);
        if (!x2)
            return NULL;
        x = apply_layernorm(x2, layer->norm2_weight->tensor, layer->norm2_bias->tensor,
                            layer->norm_eps);
        if (!x)
            return NULL;
    }

    Tensor* ff1 = uop_linear(x, layer->linear1_weight->tensor, layer->linear1_bias->tensor);
    if (!ff1)
        return NULL;
    Tensor* ff1_act = nn_dropout_apply(uop_relu(ff1), layer->dropout, training);
    if (!ff1_act)
        return NULL;
    Tensor* ff2 = uop_linear(ff1_act, layer->linear2_weight->tensor, layer->linear2_bias->tensor);
    ff2         = nn_dropout_apply(ff2, layer->dropout, training);
    if (!ff2)
        return NULL;
    Tensor* x3 = uop_add(x, ff2);
    if (!x3)
        return NULL;
    return apply_layernorm(x3, layer->norm3_weight->tensor, layer->norm3_bias->tensor,
                           layer->norm_eps);
}

/**
 * Free the decoder layer and its owned self-attention and cross-attention submodules.
 * @param module (Module*)
 * @return (void)
 */
static void decoder_layer_free(Module* module) {
    TransformerDecoderLayer* layer = (TransformerDecoderLayer*)module;
    if (!layer)
        return;
    if (layer->self_attn)
        module_free((Module*)layer->self_attn);
    if (layer->cross_attn)
        module_free((Module*)layer->cross_attn);
    cml_free(layer);
}

/**
 * Construct a TransformerDecoderLayer: self-attention, cross-attention, the FFN pair, and three
 * LayerNorms (eps 1e-5). Returns NULL on failure.
 * @param d_model (int)
 * @param nhead (int)
 * @param dim_feedforward (int)
 * @param dropout (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (TransformerDecoderLayer*)
 */
TransformerDecoderLayer* nn_transformer_decoder_layer(int d_model, int nhead, int dim_feedforward,
                                                      float dropout, DType dtype,
                                                      DeviceType device) {
    TransformerDecoderLayer* layer = cml_malloc(sizeof(TransformerDecoderLayer));
    if (!layer)
        return NULL;

    if (module_init((Module*)layer, "TransformerDecoderLayer", decoder_layer_forward_wrapper,
                    decoder_layer_free) != 0) {
        cml_free(layer);
        return NULL;
    }

    layer->d_model         = d_model;
    layer->nhead           = nhead;
    layer->dim_feedforward = dim_feedforward;
    layer->dropout         = dropout;
    layer->norm_eps        = 1e-5f;

    layer->cross_attn = NULL;
    layer->self_attn  = nn_multihead_attention(d_model, nhead, dropout, dtype, device);
    if (!layer->self_attn ||
        module_adopt((Module*)layer, (Module*)layer->self_attn, "self_attn") != 0) {
        module_free((Module*)layer);
        return NULL;
    }

    layer->cross_attn = nn_multihead_attention(d_model, nhead, dropout, dtype, device);
    if (!layer->cross_attn ||
        module_adopt((Module*)layer, (Module*)layer->cross_attn, "cross_attn") != 0) {
        module_free((Module*)layer);
        return NULL;
    }

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};

    if (add_ffn_params((Module*)layer, d_model, dim_feedforward, &config, &layer->linear1_weight,
                       &layer->linear1_bias, &layer->linear2_weight, &layer->linear2_bias) != 0)
        return NULL;

    if (add_norm_pair((Module*)layer, d_model, &config, "norm1_weight", "norm1_bias",
                      &layer->norm1_weight, &layer->norm1_bias) != 0 ||
        add_norm_pair((Module*)layer, d_model, &config, "norm2_weight", "norm2_bias",
                      &layer->norm2_weight, &layer->norm2_bias) != 0 ||
        add_norm_pair((Module*)layer, d_model, &config, "norm3_weight", "norm3_bias",
                      &layer->norm3_weight, &layer->norm3_bias) != 0)
        return NULL;

    return layer;
}

/**
 * torch.nn.TransformerDecoder forward (decoder-only, no memory): run the stacked decoder layers,
 * then a final LayerNorm. Frees intermediate tensors it owns. NULL on NULL args or failure.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* transformer_decoder_forward(Module* module, Tensor* input) {
    TransformerDecoder* dec = (TransformerDecoder*)module;
    if (!dec || !input)
        return NULL;

    Tensor* x   = input;
    bool owns_x = false;

    for (int i = 0; i < dec->num_layers; i++) {
        Tensor* out = transformer_decoder_layer_forward(dec->layers[i], x, NULL, NULL, NULL);
        if (owns_x)
            tensor_free(x);
        if (!out)
            return NULL;
        x      = out;
        owns_x = true;
    }

    Tensor* out =
        apply_layernorm(x, dec->norm_weight->tensor, dec->norm_bias->tensor, dec->norm_eps);
    if (owns_x)
        tensor_free(x);
    return out;
}

/**
 * Free the TransformerDecoder and every decoder layer it owns.
 * @param module (Module*)
 * @return (void)
 */
static void transformer_decoder_free(Module* module) {
    TransformerDecoder* dec = (TransformerDecoder*)module;
    if (!dec)
        return;
    if (dec->layers) {
        for (int i = 0; i < dec->num_layers; i++) {
            if (dec->layers[i])
                module_free((Module*)dec->layers[i]);
        }
        cml_free(dec->layers);
    }
    cml_free(dec);
}

/**
 * Construct a TransformerDecoder stacking num_layers decoder layers plus a final LayerNorm.
 * Returns NULL on failure.
 * @param d_model (int)
 * @param nhead (int)
 * @param dim_feedforward (int)
 * @param dropout (float)
 * @param num_layers (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (TransformerDecoder*)
 */
TransformerDecoder* nn_transformer_decoder(int d_model, int nhead, int dim_feedforward,
                                           float dropout, int num_layers, DType dtype,
                                           DeviceType device) {
    TransformerDecoder* dec = cml_malloc(sizeof(TransformerDecoder));
    if (!dec)
        return NULL;

    if (module_init((Module*)dec, "TransformerDecoder", transformer_decoder_forward,
                    transformer_decoder_free) != 0) {
        cml_free(dec);
        return NULL;
    }

    dec->d_model    = d_model;
    dec->num_layers = num_layers;
    dec->norm_eps   = 1e-5f;

    dec->layers = cml_malloc(num_layers * sizeof(TransformerDecoderLayer*));
    if (!dec->layers) {
        module_free((Module*)dec);
        return NULL;
    }

    for (int i = 0; i < num_layers; i++) {
        dec->layers[i] =
            nn_transformer_decoder_layer(d_model, nhead, dim_feedforward, dropout, dtype, device);
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "layers.%d", i);
        if (!dec->layers[i] || module_adopt((Module*)dec, (Module*)dec->layers[i], prefix) != 0) {
            dec->num_layers = dec->layers[i] ? i + 1 : i;
            module_free((Module*)dec);
            return NULL;
        }
    }

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int norm_shape[]    = {d_model};

    Tensor* nw = tensor_ones(norm_shape, 1, &config);
    if (!nw) {
        module_free((Module*)dec);
        return NULL;
    }
    if (module_add_parameter((Module*)dec, nw, "norm_weight", true) != 0) {
        tensor_free(nw);
        module_free((Module*)dec);
        return NULL;
    }
    dec->norm_weight = module_get_parameter((Module*)dec, "norm_weight");

    Tensor* nb = tensor_zeros(norm_shape, 1, &config);
    if (!nb) {
        module_free((Module*)dec);
        return NULL;
    }
    if (module_add_parameter((Module*)dec, nb, "norm_bias", true) != 0) {
        tensor_free(nb);
        module_free((Module*)dec);
        return NULL;
    }
    dec->norm_bias = module_get_parameter((Module*)dec, "norm_bias");

    return dec;
}

/**
 * Allocate a key/value cache with zeroed [batch, num_heads, max_seq_len, head_dim] buffers for
 * incremental decoding. Returns NULL on non-positive dimensions or allocation failure.
 * @param batch (int)
 * @param num_heads (int)
 * @param max_seq_len (int)
 * @param head_dim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (KVCache*)
 */
KVCache* kv_cache_create(int batch, int num_heads, int max_seq_len, int head_dim, DType dtype,
                         DeviceType device) {
    if (batch <= 0 || num_heads <= 0 || max_seq_len <= 0 || head_dim <= 0) {
        LOG_ERROR("kv_cache_create: invalid dimensions");
        return NULL;
    }

    KVCache* cache = cml_calloc(1, sizeof(KVCache));
    if (!cache)
        return NULL;

    cache->max_seq_len = max_seq_len;
    cache->current_len = 0;

    TensorConfig config = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int shape[]         = {batch, num_heads, max_seq_len, head_dim};

    cache->key_cache = tensor_zeros(shape, 4, &config);
    if (!cache->key_cache) {
        cml_free(cache);
        return NULL;
    }

    cache->value_cache = tensor_zeros(shape, 4, &config);
    if (!cache->value_cache || tensor_realize(cache->key_cache) != 0 ||
        tensor_realize(cache->value_cache) != 0) {
        tensor_free(cache->value_cache);
        tensor_free(cache->key_cache);
        cml_free(cache);
        return NULL;
    }

    return cache;
}

/**
 * Free a KV cache and its key/value tensors.
 * @param cache (KVCache*)
 * @return (void)
 */
void kv_cache_free(KVCache* cache) {
    if (!cache)
        return;
    if (cache->key_cache)
        tensor_free(cache->key_cache);
    if (cache->value_cache)
        tensor_free(cache->value_cache);
    cml_free(cache);
}

/**
 * Reset a KV cache to length 0 and zero its (materialized) key/value buffers for reuse.
 * @param cache (KVCache*)
 * @return (void)
 */
void kv_cache_reset(KVCache* cache) {
    if (!cache)
        return;
    cache->current_len = 0;
    if (cache->key_cache) {
        tensor_ensure_executed(cache->key_cache);
        float* k = (float*)tensor_data_ptr(cache->key_cache);
        if (k)
            memset(k, 0, cache->key_cache->numel * cml_dtype_size(cache->key_cache->dtype));
    }
    if (cache->value_cache) {
        tensor_ensure_executed(cache->value_cache);
        float* v = (float*)tensor_data_ptr(cache->value_cache);
        if (v)
            memset(v, 0, cache->value_cache->numel * cml_dtype_size(cache->value_cache->dtype));
    }
}

/**
 * Run attention with flash attention temporarily forced on (applying `config` if given), then
 * restore the layer's previous flash settings. NULL on NULL args.
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @param config (FlashAttentionConfig*)
 * @return (Tensor*)
 */
Tensor* flash_attention_forward(MultiHeadAttention* mha, Tensor* query, Tensor* key, Tensor* value,
                                Tensor* mask, FlashAttentionConfig* config) {
    if (!mha || !query || !key || !value)
        return NULL;

    bool prev_flash               = mha->use_flash;
    FlashAttentionConfig prev_cfg = mha->flash_config;

    mha->use_flash = true;
    if (config) {
        mha->flash_config = *config;
        mha->flash_causal = config->causal;
    }

    Tensor* out = multihead_attention_forward(mha, query, key, value, mask);

    mha->use_flash    = prev_flash;
    mha->flash_config = prev_cfg;
    return out;
}

/**
 * Attention that appends this step's K/V to `cache` and attends over the cached sequence.
 * @param mha (MultiHeadAttention*)
 * @param query (Tensor*)
 * @param key (Tensor*)
 * @param value (Tensor*)
 * @param mask (Tensor*)
 * @param cache (KVCache*)
 * @return (Tensor*)
 */
Tensor* multihead_attention_forward_cached(MultiHeadAttention* mha, Tensor* query, Tensor* key,
                                           Tensor* value, Tensor* mask, KVCache* cache) {
    if (!mha || !query || !key || !value)
        return NULL;
    if (!cache)
        return multihead_attention_forward(mha, query, key, value, mask);

    tensor_ensure_executed(query);
    tensor_ensure_executed(key);
    tensor_ensure_executed(value);
    tensor_ensure_executed(cache->key_cache);
    tensor_ensure_executed(cache->value_cache);

    if (query->ndim != 3 || key->ndim != 3 || value->ndim != 3)
        return NULL;

    int batch     = query->shape[0];
    int seq_q     = query->shape[1];
    int seq_k     = key->shape[1];
    int embed_dim = mha->embed_dim;
    int num_heads = mha->num_heads;
    int head_dim  = mha->head_dim;
    int total_q   = batch * seq_q;
    int total_k   = batch * seq_k;

    if (cache->current_len + seq_k > cache->max_seq_len) {
        LOG_ERROR("multihead_attention_forward_cached: cache overflow");
        return NULL;
    }

    Tensor* Q_t = uop_linear(query, mha->W_q->tensor, mha->b_q->tensor);
    Tensor* K_t = uop_linear(key, mha->W_k->tensor, mha->b_k ? mha->b_k->tensor : NULL);
    Tensor* V_t = uop_linear(value, mha->W_v->tensor, mha->b_v->tensor);
    if (!Q_t || !K_t || !V_t)
        return NULL;

    tensor_ensure_executed(Q_t);
    tensor_ensure_executed(K_t);
    tensor_ensure_executed(V_t);

    float* Q_data  = (float*)tensor_data_ptr(Q_t);
    float* K_data  = (float*)tensor_data_ptr(K_t);
    float* V_data  = (float*)tensor_data_ptr(V_t);
    float* kc_data = (float*)tensor_data_ptr(cache->key_cache);
    float* vc_data = (float*)tensor_data_ptr(cache->value_cache);
    if (!Q_data || !K_data || !V_data || !kc_data || !vc_data)
        return NULL;

    int max_sl  = cache->max_seq_len;
    int cur_pos = cache->current_len;

    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq_k; s++) {
            for (int h = 0; h < num_heads; h++) {
                for (int d = 0; d < head_dim; d++) {
                    size_t ci = (size_t)b * num_heads * max_sl * head_dim + h * max_sl * head_dim +
                                (cur_pos + s) * head_dim + d;
                    size_t pi   = (size_t)b * seq_k * embed_dim + s * embed_dim + h * head_dim + d;
                    kc_data[ci] = K_data[pi];
                    vc_data[ci] = V_data[pi];
                }
            }
        }
    }
    cache->current_len = cur_pos + seq_k;
    int cached_len     = cache->current_len;

    int q4_shape[] = {batch, num_heads, seq_q, head_dim};
    float* Q_mh    = cml_malloc((size_t)batch * num_heads * seq_q * head_dim * sizeof(float));
    if (!Q_mh)
        return NULL;
    for (int b = 0; b < batch; b++)
        for (int s = 0; s < seq_q; s++)
            for (int h = 0; h < num_heads; h++)
                for (int d = 0; d < head_dim; d++)
                    Q_mh[b * num_heads * seq_q * head_dim + h * seq_q * head_dim + s * head_dim +
                         d] = Q_data[b * seq_q * embed_dim + s * embed_dim + h * head_dim + d];

    float* K_cached = cml_malloc((size_t)batch * num_heads * cached_len * head_dim * sizeof(float));
    float* V_cached = cml_malloc((size_t)batch * num_heads * cached_len * head_dim * sizeof(float));
    if (!K_cached || !V_cached) {
        cml_free(Q_mh);
        cml_free(K_cached);
        cml_free(V_cached);
        return NULL;
    }

    for (int b = 0; b < batch; b++)
        for (int h = 0; h < num_heads; h++)
            for (int s = 0; s < cached_len; s++)
                for (int d = 0; d < head_dim; d++) {
                    size_t ci = (size_t)b * num_heads * max_sl * head_dim + h * max_sl * head_dim +
                                s * head_dim + d;
                    K_cached[b * num_heads * cached_len * head_dim + h * cached_len * head_dim +
                             s * head_dim + d] = kc_data[ci];
                    V_cached[b * num_heads * cached_len * head_dim + h * cached_len * head_dim +
                             s * head_dim + d] = vc_data[ci];
                }

    TensorConfig cfg = {
        .dtype = query->dtype, .device = query->device, .has_dtype = true, .has_device = true};
    Tensor* Q_lazy = tensor_from_data(Q_mh, q4_shape, 4, &cfg);
    cml_free(Q_mh);
    int k4_shape[] = {batch, num_heads, cached_len, head_dim};
    Tensor* K_lazy = tensor_from_data(K_cached, k4_shape, 4, &cfg);
    cml_free(K_cached);
    Tensor* V_lazy = tensor_from_data(V_cached, k4_shape, 4, &cfg);
    cml_free(V_cached);
    if (!Q_lazy || !K_lazy || !V_lazy) {
        tensor_free(Q_lazy);
        tensor_free(K_lazy);
        tensor_free(V_lazy);
        return NULL;
    }

    Tensor* attn_out = uop_scaled_dot_product_attention(Q_lazy, K_lazy, V_lazy, mask);
    if (!attn_out)
        return NULL;

    int inv_perm[]    = {0, 2, 1, 3};
    PermuteParams ipp = {.perm = inv_perm, .num_dims = 4};
    Tensor* attn_t    = uop_permute(attn_out, &ipp);
    if (!attn_t)
        return NULL;

    int out3[]        = {batch, seq_q, embed_dim};
    ReshapeParams orp = {.new_shape = out3, .new_ndim = 3};
    Tensor* concat    = uop_reshape(attn_t, &orp);
    if (!concat)
        return NULL;

    (void)total_q;
    (void)total_k;
    return uop_linear(concat, mha->W_o->tensor, mha->b_o->tensor);
}

/**
 * Enable/disable the flash-attention path and its causal flag. No-op if mha is NULL.
 * @param mha (MultiHeadAttention*)
 * @param enabled (bool)
 * @param causal (bool)
 * @return (void)
 */
void multihead_attention_set_flash(MultiHeadAttention* mha, bool enabled, bool causal) {
    if (!mha)
        return;
    mha->use_flash            = enabled;
    mha->flash_causal         = causal;
    mha->flash_config.enabled = enabled;
    mha->flash_config.causal  = causal;
}
