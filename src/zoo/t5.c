#include "zoo/t5.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

#define T5_MAX_DISTANCE 128

/**
 * T5 relative-position bucket of rel = key_pos - query_pos (HF
 * T5Attention._relative_position_bucket).
 * @param rel (int)
 * @param bidirectional (bool)
 * @param num_buckets (int)
 * @param max_distance (int)
 * @return (int)
 */
int cml_zoo_t5_relative_bucket(int rel, bool bidirectional, int num_buckets, int max_distance) {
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
    if (n < max_exact)
        return bucket + n;
    float ratio =
        logf((float)n / (float)max_exact) / (float)log((double)max_distance / (double)max_exact);
    int v = max_exact + (int)(ratio * (float)(num_buckets - max_exact));
    return bucket + (v < num_buckets - 1 ? v : num_buckets - 1);
}

/**
 * Gather the [B, H, Sq, Sk] position bias from a [num_buckets, H] relative_attention_bias table.
 * @param table (Parameter*)
 * @param batch (int)
 * @param seq_q (int)
 * @param seq_k (int)
 * @param bidirectional (bool)
 * @return (Tensor*)
 */
static Tensor* t5_position_bias(Parameter* table, int batch, int seq_q, int seq_k,
                                bool bidirectional) {
    if (!table || !table->tensor)
        return NULL;
    int num_buckets = table->tensor->shape[0];
    int n_head      = table->tensor->shape[1];

    int idx_shape[1]  = {n_head * seq_q * seq_k};
    TensorConfig icfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* idx     = tensor_empty(idx_shape, 1, &icfg);
    float* idx_data = idx ? (float*)tensor_data_ptr(idx) : NULL;
    if (!idx_data) {
        tensor_free(idx);
        return NULL;
    }
    for (int i = 0; i < seq_q; i++) {
        for (int j = 0; j < seq_k; j++) {
            int b = cml_zoo_t5_relative_bucket(j - i, bidirectional, num_buckets, T5_MAX_DISTANCE);
            for (int h = 0; h < n_head; h++)
                idx_data[((size_t)h * seq_q + i) * seq_k + j] = (float)(b * n_head + h);
        }
    }
    idx->is_executed = true;

    int flat_shape[1] = {num_buckets * n_head};
    Tensor* gathered  = uop_gather(uop_reshape_to(table->tensor, flat_shape, 1), idx, 0);
    tensor_free(idx);
    int one_shape[4] = {1, n_head, seq_q, seq_k};
    int out_shape[4] = {batch, n_head, seq_q, seq_k};
    return uop_expand_to(uop_reshape_to(gathered, one_shape, 4), out_shape, 4);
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
    Linear* q;
    Linear* k;
    Linear* v;
    Linear* o;
    int n_head;
} T5Attention;

/**
 * Split [B, S, H*Dh] into heads [B, H, S, Dh].
 * @param x (Tensor*)
 * @param n_head (int)
 * @return (Tensor*)
 */
static Tensor* t5_split_heads(Tensor* x, int n_head) {
    if (!x)
        return NULL;
    int shape[4]     = {x->shape[0], x->shape[1], n_head, x->shape[2] / n_head};
    int perm[4]      = {0, 2, 1, 3};
    PermuteParams pp = {.perm = perm, .num_dims = 4};
    return uop_permute(uop_reshape_to(x, shape, 4), &pp);
}

/**
 * T5 attention: bias-free projections, unscaled scores plus position bias, optional mask.
 * @param attn (T5Attention*)
 * @param x (Tensor*)
 * @param kv (Tensor*)
 * @param bias (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_attention(T5Attention* attn, Tensor* x, Tensor* kv, Tensor* bias, Tensor* mask) {
    if (!x || !kv || x->ndim != 3 || kv->ndim != 3) {
        LOG_ERROR("T5 attention expects [batch, seq, d_model] inputs");
        return NULL;
    }
    Tensor* q = t5_split_heads(module_forward((Module*)attn->q, x), attn->n_head);
    Tensor* k = t5_split_heads(module_forward((Module*)attn->k, kv), attn->n_head);
    Tensor* v = t5_split_heads(module_forward((Module*)attn->v, kv), attn->n_head);
    if (!q || !k || !v)
        return NULL;

    int perm[4]      = {0, 1, 3, 2};
    PermuteParams pp = {.perm = perm, .num_dims = 4};
    Tensor* scores   = uop_matmul(q, uop_permute(k, &pp));
    if (scores && bias)
        scores = uop_add(scores, bias);
    if (scores && mask)
        scores = uop_masked_fill(scores, mask, -1e9f);
    Tensor* ctx = scores ? uop_matmul(uop_softmax(scores, 3), v) : NULL;
    if (!ctx)
        return NULL;

    int back[4]       = {0, 2, 1, 3};
    PermuteParams bpp = {.perm = back, .num_dims = 4};
    int out_shape[3]  = {x->shape[0], x->shape[1], attn->n_head * ctx->shape[3]};
    return module_forward((Module*)attn->o, uop_reshape_to(uop_permute(ctx, &bpp), out_shape, 3));
}

/**
 * Module forward hook of a T5 attention: unbiased, unmasked self-attention.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_attention_forward(Module* module, Tensor* input) {
    return t5_attention((T5Attention*)module, input, input, NULL, NULL);
}

/**
 * Free a T5 attention's four projections.
 * @param module (Module*)
 * @return (void)
 */
static void t5_attention_free(Module* module) {
    T5Attention* attn = (T5Attention*)module;
    module_free((Module*)attn->q);
    module_free((Module*)attn->k);
    module_free((Module*)attn->v);
    module_free((Module*)attn->o);
    cml_free(attn);
}

/**
 * Build a T5 attention (q/k/v/o without bias); with num_buckets > 0 it owns the stack's
 * [num_buckets, n_head] relative_attention_bias table.
 * @param d_model (int)
 * @param n_head (int)
 * @param num_buckets (int)
 * @param out_scale (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (T5Attention*)
 */
static T5Attention* t5_attention_create(int d_model, int n_head, int num_buckets, float out_scale,
                                        DType dtype, DeviceType device) {
    T5Attention* attn = cml_calloc(1, sizeof(T5Attention));
    if (!attn)
        return NULL;
    if (module_init((Module*)attn, "T5Attention", t5_attention_forward, t5_attention_free) != 0) {
        cml_free(attn);
        return NULL;
    }
    attn->n_head = n_head;
    attn->q      = nn_linear(d_model, d_model, dtype, device, false);
    attn->k      = nn_linear(d_model, d_model, dtype, device, false);
    attn->v      = nn_linear(d_model, d_model, dtype, device, false);
    attn->o      = nn_linear(d_model, d_model, dtype, device, false);
    if (!attn->q || !attn->k || !attn->v || !attn->o) {
        module_free((Module*)attn);
        return NULL;
    }
    zoo_scale_param(attn->o->weight, out_scale);
    module_adopt((Module*)attn, (Module*)attn->q, "q");
    module_adopt((Module*)attn, (Module*)attn->k, "k");
    module_adopt((Module*)attn, (Module*)attn->v, "v");
    module_adopt((Module*)attn, (Module*)attn->o, "o");
    if (num_buckets > 0) {
        TensorConfig tcfg = {
            .dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
        int shape[2]  = {num_buckets, n_head};
        Tensor* table = tensor_zeros(shape, 2, &tcfg);
        if (!table ||
            module_add_parameter((Module*)attn, table, "relative_attention_bias", true) != 0) {
            tensor_free(table);
            module_free((Module*)attn);
            return NULL;
        }
    }
    return attn;
}

/**
 * The relative_attention_bias table owned by @p attn, or NULL.
 * @param attn (T5Attention*)
 * @return (Parameter*)
 */
static Parameter* t5_attention_rel_table(T5Attention* attn) {
    return module_get_parameter((Module*)attn, "relative_attention_bias");
}

typedef struct {
    Module base;
    RMSNorm* norm1;
    T5Attention* self_attn;
    RMSNorm* norm2;
    T5Attention* cross_attn;
    RMSNorm* norm3;
    Sequential* mlp;
} T5Block;

/**
 * T5 block: pre-RMSNorm self-attention (+ cross-attention over @p memory) and ReLU MLP, each
 * with a residual. @p bias is the stack's shared position bias, @p mask the causal mask.
 * @param block (T5Block*)
 * @param x (Tensor*)
 * @param bias (Tensor*)
 * @param mask (Tensor*)
 * @param memory (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_block_run(T5Block* block, Tensor* x, Tensor* bias, Tensor* mask, Tensor* memory) {
    Tensor* h = module_forward((Module*)block->norm1, x);
    h         = h ? t5_attention(block->self_attn, h, h, bias, mask) : NULL;
    x         = h ? uop_add(x, h) : NULL;
    if (x && block->cross_attn) {
        h = module_forward((Module*)block->norm2, x);
        h = h ? t5_attention(block->cross_attn, h, memory, NULL, NULL) : NULL;
        x = h ? uop_add(x, h) : NULL;
    }
    if (!x)
        return NULL;
    h = module_forward((Module*)(block->cross_attn ? block->norm3 : block->norm2), x);
    h = h ? module_forward((Module*)block->mlp, h) : NULL;
    return h ? uop_add(x, h) : NULL;
}

/**
 * Module forward hook of a T5 block: refuses, since a block needs its stack's shared position
 * bias (and encoder memory); run blocks through t5_encode / t5_decode.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_block_forward(Module* module, Tensor* input) {
    (void)input;
    LOG_ERROR("%s runs only inside t5_encode/t5_decode (needs the shared position bias)",
              module->name);
    return NULL;
}

/**
 * Free a T5 block's norms, attentions and MLP.
 * @param module (Module*)
 * @return (void)
 */
static void t5_block_free(Module* module) {
    T5Block* block = (T5Block*)module;
    module_free((Module*)block->norm1);
    module_free((Module*)block->self_attn);
    module_free((Module*)block->norm2);
    module_free((Module*)block->cross_attn);
    module_free((Module*)block->norm3);
    module_free((Module*)block->mlp);
    cml_free(block);
}

/**
 * Build a T5 encoder (decoder when @p decoder) block; the first block of a stack owns the
 * relative_attention_bias table.
 * @param config (const T5Config*)
 * @param decoder (bool)
 * @param first (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* t5_block_create(const T5Config* config, bool decoder, bool first, DType dtype,
                               DeviceType device) {
    T5Block* block = cml_calloc(1, sizeof(T5Block));
    if (!block)
        return NULL;
    if (module_init((Module*)block, decoder ? "T5DecoderBlock" : "T5EncoderBlock", t5_block_forward,
                    t5_block_free) != 0) {
        cml_free(block);
        return NULL;
    }
    int d            = config->d_model;
    float scale      = zoo_residual_scale(config->n_layer);
    block->norm1     = nn_rmsnorm(d, 1e-6f, dtype, device);
    block->norm2     = nn_rmsnorm(d, 1e-6f, dtype, device);
    block->self_attn = t5_attention_create(d, config->n_head, first ? config->num_buckets : 0,
                                           scale, dtype, device);
    if (decoder) {
        block->cross_attn = t5_attention_create(d, config->n_head, 0, scale, dtype, device);
        block->norm3      = nn_rmsnorm(d, 1e-6f, dtype, device);
    }
    block->mlp = nn_sequential();
    Linear* wi = nn_linear(d, config->d_ff, dtype, device, false);
    Linear* wo = nn_linear(config->d_ff, d, dtype, device, false);
    if (block->mlp) {
        sequential_add(block->mlp, (Module*)wi);
        sequential_add(block->mlp, (Module*)nn_relu(false));
        sequential_add(block->mlp, (Module*)wo);
    } else {
        module_free((Module*)wi);
        module_free((Module*)wo);
    }
    zoo_scale_param(wo ? wo->weight : NULL, scale);

    if (!block->norm1 || !block->norm2 || !block->self_attn || !block->mlp || !wi || !wo ||
        block->mlp->num_modules != 3 || (decoder && (!block->cross_attn || !block->norm3))) {
        module_free((Module*)block);
        return NULL;
    }
    module_adopt((Module*)block, (Module*)block->norm1, "norm1");
    module_adopt((Module*)block, (Module*)block->self_attn, "self_attn");
    module_adopt((Module*)block, (Module*)block->norm2, "norm2");
    if (decoder) {
        module_adopt((Module*)block, (Module*)block->cross_attn, "cross_attn");
        module_adopt((Module*)block, (Module*)block->norm3, "norm3");
    }
    module_adopt((Module*)block, (Module*)block->mlp, "mlp");
    return (Module*)block;
}

typedef struct {
    Module base;
    Embedding* shared_embed;
    ModuleList* enc_blocks;
    RMSNorm* enc_norm;
    ModuleList* dec_blocks;
    RMSNorm* dec_norm;
    int n_layer;
    int d_model;
} T5Model;

/**
 * Module forward hook: runs the T5 encoder over @p input.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_forward(Module* module, Tensor* input) { return t5_encode(module, input); }

/**
 * Free the T5 shared embedding, encoder/decoder stacks and final norms.
 * @param module (Module*)
 * @return (void)
 */
static void t5_free(Module* module) {
    T5Model* t5 = (T5Model*)module;
    module_free((Module*)t5->shared_embed);
    module_free((Module*)t5->enc_blocks);
    module_free((Module*)t5->enc_norm);
    module_free((Module*)t5->dec_blocks);
    module_free((Module*)t5->dec_norm);
    cml_free(t5);
}

/**
 * Run a block stack over embedded @p x; the first block's table yields the position bias shared
 * by every block.
 * @param blocks (ModuleList*)
 * @param n_layer (int)
 * @param x (Tensor*)
 * @param bidirectional (bool)
 * @param memory (Tensor*)
 * @return (Tensor*)
 */
static Tensor* t5_stack(ModuleList* blocks, int n_layer, Tensor* x, bool bidirectional,
                        Tensor* memory) {
    if (!x || x->ndim != 3) {
        LOG_ERROR("T5 expects token ids of shape [batch, seq]");
        return NULL;
    }
    T5Block* first = (T5Block*)module_list_get(blocks, 0);
    int seq        = x->shape[1];
    Tensor* bias   = first ? t5_position_bias(t5_attention_rel_table(first->self_attn), x->shape[0],
                                              seq, seq, bidirectional)
                           : NULL;
    if (!bias)
        return NULL;
    Tensor* mask = bidirectional ? NULL : nn_causal_mask(seq, seq);
    if (!bidirectional && !mask)
        return NULL;
    for (int i = 0; x && i < n_layer; i++)
        x = t5_block_run((T5Block*)module_list_get(blocks, i), x, bias, mask, memory);
    tensor_free(mask);
    return x;
}

/**
 * Encode token ids [B, S]: shared embedding, encoder stack, final RMSNorm.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* t5_encode(Module* module, Tensor* input) {
    T5Model* t5 = (T5Model*)module;
    if (!t5 || !input)
        return NULL;
    Tensor* x = module_forward((Module*)t5->shared_embed, input);
    x         = t5_stack(t5->enc_blocks, t5->n_layer, x, true, NULL);
    return x ? module_forward((Module*)t5->enc_norm, x) : NULL;
}

/**
 * Decode target ids [B, T] against encoder @p memory: causal decoder stack, final RMSNorm, then
 * the LM head tied to the shared embedding (inputs scaled by d_model^-0.5, as in T5 v1.0).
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
    x         = t5_stack(t5->dec_blocks, t5->n_layer, x, false, memory);
    x         = x ? module_forward((Module*)t5->dec_norm, x) : NULL;
    if (!x)
        return NULL;
    int one[3]    = {1, 1, 1};
    Tensor* scale = uop_fill(one, 3, 1.0f / sqrtf((float)t5->d_model));
    return uop_linear(uop_mul(x, scale), t5->shared_embed->weight->tensor, NULL);
}

/**
 * Build a T5 (v1.0) encoder-decoder from @p config.
 * @param config (T5Config*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_t5_create(T5Config* config, DType dtype, DeviceType device) {
    if (!config || config->n_layer <= 0 || config->n_head <= 0 ||
        config->d_model % config->n_head != 0 || config->num_buckets < 4)
        return NULL;

    T5Model* t5 = cml_calloc(1, sizeof(T5Model));
    if (!t5)
        return NULL;
    if (module_init((Module*)t5, "T5", t5_forward, t5_free) != 0) {
        cml_free(t5);
        return NULL;
    }
    t5->n_layer = config->n_layer;
    t5->d_model = config->d_model;

    t5->shared_embed = nn_embedding(config->vocab_size, config->d_model, -1, dtype, device);
    t5->enc_blocks   = nn_module_list();
    t5->dec_blocks   = nn_module_list();
    for (int i = 0; t5->enc_blocks && t5->dec_blocks && i < config->n_layer; i++) {
        module_list_append(t5->enc_blocks, t5_block_create(config, false, i == 0, dtype, device));
        module_list_append(t5->dec_blocks, t5_block_create(config, true, i == 0, dtype, device));
    }
    t5->enc_norm = nn_rmsnorm(config->d_model, 1e-6f, dtype, device);
    t5->dec_norm = nn_rmsnorm(config->d_model, 1e-6f, dtype, device);

    if (!t5->shared_embed || !t5->enc_blocks || !t5->enc_norm || !t5->dec_blocks || !t5->dec_norm ||
        t5->enc_blocks->num_modules != config->n_layer ||
        t5->dec_blocks->num_modules != config->n_layer) {
        module_free((Module*)t5);
        return NULL;
    }
    module_adopt((Module*)t5, (Module*)t5->shared_embed, "shared");
    module_adopt((Module*)t5, (Module*)t5->enc_blocks, "encoder");
    module_adopt((Module*)t5, (Module*)t5->enc_norm, "encoder_norm");
    module_adopt((Module*)t5, (Module*)t5->dec_blocks, "decoder");
    module_adopt((Module*)t5, (Module*)t5->dec_norm, "decoder_norm");

    LOG_INFO("Created T5 (%d layers, %d hidden, %d heads, %d vocab)", config->n_layer,
             config->d_model, config->n_head, config->vocab_size);
    return (Module*)t5;
}
