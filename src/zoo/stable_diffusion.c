#include "zoo/stable_diffusion.h"
#include "zoo/zoo.h"
#include "nn.h"
#include "nn/layers.h"
#include "nn/model_io.h"
#include "cml.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"
#include "ops/uops.h"

/**
 * Create a DDIM scheduler; precomputes alphas_cumprod from the SD v1 scaled-linear betas.
 * @param num_timesteps (int)
 * @param beta_start (float)
 * @param beta_end (float)
 * @return (CMLSDScheduler*)
 */
CMLSDScheduler* cml_sd_scheduler_create(int num_timesteps, float beta_start, float beta_end) {
    if (num_timesteps <= 0)
        return NULL;

    CMLSDScheduler* s = (CMLSDScheduler*)cml_calloc(1, sizeof(CMLSDScheduler));
    if (!s)
        return NULL;
    s->num_train_timesteps = num_timesteps;
    s->alphas_cumprod      = (float*)cml_malloc((size_t)num_timesteps * sizeof(float));
    if (!s->alphas_cumprod) {
        cml_free(s);
        return NULL;
    }

    float sb0 = sqrtf(beta_start), sb1 = sqrtf(beta_end);
    double cum = 1.0;
    for (int t = 0; t < num_timesteps; t++) {
        float sb =
            sb0 + (sb1 - sb0) * (num_timesteps > 1 ? (float)t / (float)(num_timesteps - 1) : 0.0f);
        float beta = sb * sb;
        cum *= (double)(1.0f - beta);
        s->alphas_cumprod[t] = (float)cum;
    }
    return s;
}

/**
 * Free a DDIM scheduler and its alphas_cumprod / timesteps buffers.
 * @param sched (CMLSDScheduler*)
 * @return (void)
 */
void cml_sd_scheduler_free(CMLSDScheduler* sched) {
    if (!sched)
        return;
    cml_free(sched->alphas_cumprod);
    cml_free(sched->timesteps);
    cml_free(sched);
}

/**
 * Select @p num_inference_steps evenly-strided descending timesteps; returns 0 on success.
 * @param sched (CMLSDScheduler*)
 * @param num_inference_steps (int)
 * @return (int)
 */
int cml_sd_scheduler_set_steps(CMLSDScheduler* sched, int num_inference_steps) {
    if (!sched || num_inference_steps <= 0 || num_inference_steps > sched->num_train_timesteps)
        return -1;
    cml_free(sched->timesteps);
    sched->timesteps = (int*)cml_malloc((size_t)num_inference_steps * sizeof(int));
    if (!sched->timesteps)
        return -1;
    int stride = sched->num_train_timesteps / num_inference_steps;
    for (int i = 0; i < num_inference_steps; i++)
        sched->timesteps[i] = (num_inference_steps - 1 - i) * stride;
    sched->num_inference_steps = num_inference_steps;
    return 0;
}

/**
 * Apply one in-place DDIM update of @p latent from predicted noise @p eps at @p step_index.
 * @param sched (CMLSDScheduler*)
 * @param eps (const float*)
 * @param latent (float*)
 * @param numel (size_t)
 * @param step_index (int)
 * @return (int)
 */
int cml_sd_scheduler_step(CMLSDScheduler* sched, const float* eps, float* latent, size_t numel,
                          int step_index) {
    if (!sched || !eps || !latent || !sched->timesteps || step_index < 0 ||
        step_index >= sched->num_inference_steps)
        return -1;

    int t = sched->timesteps[step_index];
    int t_prev =
        (step_index + 1 < sched->num_inference_steps) ? sched->timesteps[step_index + 1] : -1;

    float a_t     = sched->alphas_cumprod[t];
    float a_prev  = t_prev >= 0 ? sched->alphas_cumprod[t_prev] : 1.0f;
    float sqrt_at = sqrtf(a_t), sqrt_om_at = sqrtf(1.0f - a_t);
    float sqrt_ap = sqrtf(a_prev), sqrt_om_ap = sqrtf(1.0f - a_prev);

    for (size_t i = 0; i < numel; i++) {
        float x0  = (latent[i] - sqrt_om_at * eps[i]) / sqrt_at;
        latent[i] = sqrt_ap * x0 + sqrt_om_ap * eps[i];
    }
    return 0;
}

/**
 * Default Stable Diffusion v1 config bundling the VAE, UNet, CLIP and DDIM beta schedule.
 * @return (StableDiffusionConfig)
 */
StableDiffusionConfig stable_diffusion_v1_config(void) {
    StableDiffusionConfig cfg = {.vae           = {.latent_channels = 4,
                                                   .image_channels  = 3,
                                                   .block_channels  = {128, 256, 512, 512},
                                                   .num_levels      = 4,
                                                   .num_res_blocks  = 2,
                                                   .norm_groups     = 32,
                                                   .dtype           = DTYPE_FLOAT32,
                                                   .device          = DEVICE_CPU},
                                 .unet          = {.in_channels               = 4,
                                                   .model_channels            = 320,
                                                   .out_channels              = 4,
                                                   .num_res_blocks            = 2,
                                                   .attention_resolutions     = {4, 2, 1},
                                                   .num_attention_resolutions = 3,
                                                   .channel_mult              = {1, 2, 4, 4},
                                                   .num_channel_mult          = 4,
                                                   .num_heads                 = 8,
                                                   .context_dim               = 768,
                                                   .time_embed_dim            = 1280,
                                                   .norm_groups               = 32,
                                                   .dtype                     = DTYPE_FLOAT32,
                                                   .device                    = DEVICE_CPU},
                                 .clip          = {.vocab_size     = 49408,
                                                   .embed_dim      = 768,
                                                   .num_heads      = 12,
                                                   .num_layers     = 12,
                                                   .max_seq_len    = 77,
                                                   .projection_dim = 768,
                                                   .dtype          = DTYPE_FLOAT32,
                                                   .device         = DEVICE_CPU},
                                 .num_timesteps = 1000,
                                 .beta_start    = 0.00085f,
                                 .beta_end      = 0.012f};
    return cfg;
}

typedef enum {
    SD_RESAMPLE_NONE,
    SD_RESAMPLE_DOWN,
    SD_RESAMPLE_DOWN_ASYM,
    SD_RESAMPLE_UP
} SDResample;

typedef struct {
    Module base;
    GroupNorm* norm1;
    Conv2d* conv1;
    Linear* emb_proj;
    GroupNorm* norm2;
    Conv2d* conv2;
    Conv2d* skip;
} SDResBlock;

typedef struct {
    Module base;
    Linear* q;
    Linear* k;
    Linear* v;
    Linear* o;
    int n_head;
} SDAttention;

typedef struct {
    Module base;
    GroupNorm* norm;
    Conv2d* proj_in;
    LayerNorm* norm1;
    SDAttention* attn1;
    LayerNorm* norm2;
    SDAttention* attn2;
    LayerNorm* norm3;
    Linear* ff_proj;
    GELU* gelu;
    Linear* ff_out;
    Conv2d* proj_out;
} SDSpatialTransformer;

typedef struct {
    Module base;
    GroupNorm* norm;
    SDAttention* attn;
} SDVAEAttention;

typedef struct {
    Module base;
    SDResBlock* res;
    SDSpatialTransformer* st;
    SDVAEAttention* attn;
    Conv2d* conv;
    SDResample resample;
} SDBlock;

typedef struct {
    int in_ch;
    int out_ch;
    bool res;
    int emb_dim;
    float res_eps;
    int groups;
    int st_heads;
    int ctx_dim;
    bool vae_attn;
    SDResample resample;
    DType dtype;
    DeviceType device;
} SDBlockSpec;

/**
 * Module forward hook of a building block that needs extra inputs: refuses.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_refuse_forward(Module* module, Tensor* input) {
    (void)input;
    LOG_ERROR("%s needs the timestep embedding / text context; run it through its model",
              module->name);
    return NULL;
}

/**
 * Initialize @p m as a module named @p name with the refusing forward and @p free_fn.
 * @param m (Module*)
 * @param name (const char*)
 * @param free_fn (FreeFn)
 * @return (int)
 */
static int sd_module_init(Module* m, const char* name, FreeFn free_fn) {
    return module_init(m, name, sd_refuse_forward, free_fn);
}

/**
 * x = silu(norm(x)) followed by @p conv.
 * @param norm (GroupNorm*)
 * @param conv (Conv2d*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_norm_silu_conv(GroupNorm* norm, Conv2d* conv, Tensor* x) {
    Tensor* h = module_forward((Module*)norm, x);
    h         = h ? uop_silu(h) : NULL;
    return h ? module_forward((Module*)conv, h) : NULL;
}

/**
 * ResBlock: conv1(silu(gn1(x))) + emb_proj(silu(emb)) per channel, conv2(silu(gn2(.))), plus the
 * (1x1-projected when channels change) skip. @p emb_act is silu(time embedding) [B, emb_dim].
 * @param b (SDResBlock*)
 * @param x (Tensor*)
 * @param emb_act (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_resblock_run(SDResBlock* b, Tensor* x, Tensor* emb_act) {
    Tensor* h = sd_norm_silu_conv(b->norm1, b->conv1, x);
    if (h && b->emb_proj) {
        if (!emb_act)
            return NULL;
        Tensor* e = module_forward((Module*)b->emb_proj, emb_act);
        int e4[4] = {h->shape[0], h->shape[1], 1, 1};
        e         = e ? uop_expand_to(uop_reshape_to(e, e4, 4), h->shape, 4) : NULL;
        h         = e ? tensor_add(h, e) : NULL;
    }
    h          = h ? sd_norm_silu_conv(b->norm2, b->conv2, h) : NULL;
    Tensor* sk = h && b->skip ? module_forward((Module*)b->skip, x) : x;
    return h && sk ? tensor_add(sk, h) : NULL;
}

/**
 * Free a ResBlock's norms, convs, embedding projection and skip.
 * @param module (Module*)
 * @return (void)
 */
static void sd_resblock_free(Module* module) {
    SDResBlock* b = (SDResBlock*)module;
    module_free((Module*)b->norm1);
    module_free((Module*)b->conv1);
    module_free((Module*)b->emb_proj);
    module_free((Module*)b->norm2);
    module_free((Module*)b->conv2);
    module_free((Module*)b->skip);
    cml_free(b);
}

/**
 * Build a ResBlock in_ch -> out_ch; emb_dim > 0 adds the time-embedding projection.
 * @param s (const SDBlockSpec*)
 * @return (SDResBlock*)
 */
static SDResBlock* sd_resblock_create(const SDBlockSpec* s) {
    SDResBlock* b = cml_calloc(1, sizeof(SDResBlock));
    if (!b)
        return NULL;
    if (sd_module_init((Module*)b, "ResBlock", sd_resblock_free) != 0) {
        cml_free(b);
        return NULL;
    }
    DType dt       = s->dtype;
    DeviceType dev = s->device;
    b->norm1       = nn_groupnorm(s->groups, s->in_ch, s->res_eps, true, dt, dev);
    b->conv1       = nn_conv2d(s->in_ch, s->out_ch, 3, 1, 1, 1, true, dt, dev);
    b->norm2       = nn_groupnorm(s->groups, s->out_ch, s->res_eps, true, dt, dev);
    b->conv2       = nn_conv2d(s->out_ch, s->out_ch, 3, 1, 1, 1, true, dt, dev);
    if (s->emb_dim > 0)
        b->emb_proj = nn_linear(s->emb_dim, s->out_ch, dt, dev, true);
    if (s->in_ch != s->out_ch)
        b->skip = nn_conv2d(s->in_ch, s->out_ch, 1, 1, 0, 1, true, dt, dev);
    if (!b->norm1 || !b->conv1 || !b->norm2 || !b->conv2 || (s->emb_dim > 0 && !b->emb_proj) ||
        (s->in_ch != s->out_ch && !b->skip)) {
        module_free((Module*)b);
        return NULL;
    }
    module_adopt((Module*)b, (Module*)b->norm1, "norm1");
    module_adopt((Module*)b, (Module*)b->conv1, "conv1");
    if (b->emb_proj)
        module_adopt((Module*)b, (Module*)b->emb_proj, "time_emb_proj");
    module_adopt((Module*)b, (Module*)b->norm2, "norm2");
    module_adopt((Module*)b, (Module*)b->conv2, "conv2");
    if (b->skip)
        module_adopt((Module*)b, (Module*)b->skip, "conv_shortcut");
    return b;
}

/**
 * Split [B, S, H*Dh] into heads [B, H, S, Dh].
 * @param x (Tensor*)
 * @param n_head (int)
 * @return (Tensor*)
 */
static Tensor* sd_split_heads(Tensor* x, int n_head) {
    if (!x)
        return NULL;
    int shape[4]     = {x->shape[0], x->shape[1], n_head, x->shape[2] / n_head};
    int perm[4]      = {0, 2, 1, 3};
    PermuteParams pp = {.perm = perm, .num_dims = 4};
    return uop_permute(uop_reshape_to(x, shape, 4), &pp);
}

/**
 * Multi-head attention of @p x [B, S, D] over @p ctx [B, Sc, Dc] (self-attention when NULL),
 * softmax(q k^T / sqrt(head_dim)) v, then the output projection.
 * @param a (SDAttention*)
 * @param x (Tensor*)
 * @param ctx (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_attention_run(SDAttention* a, Tensor* x, Tensor* ctx) {
    if (!ctx)
        ctx = x;
    Tensor* q = sd_split_heads(module_forward((Module*)a->q, x), a->n_head);
    Tensor* k = sd_split_heads(module_forward((Module*)a->k, ctx), a->n_head);
    Tensor* v = sd_split_heads(module_forward((Module*)a->v, ctx), a->n_head);
    Tensor* h = q && k && v ? uop_scaled_dot_product_attention(q, k, v, NULL) : NULL;
    if (!h)
        return NULL;
    int back[4]      = {0, 2, 1, 3};
    PermuteParams pp = {.perm = back, .num_dims = 4};
    int shape[3]     = {x->shape[0], x->shape[1], h->shape[1] * h->shape[3]};
    return module_forward((Module*)a->o, uop_reshape_to(uop_permute(h, &pp), shape, 3));
}

/**
 * Free an attention's four projections.
 * @param module (Module*)
 * @return (void)
 */
static void sd_attention_free(Module* module) {
    SDAttention* a = (SDAttention*)module;
    module_free((Module*)a->q);
    module_free((Module*)a->k);
    module_free((Module*)a->v);
    module_free((Module*)a->o);
    cml_free(a);
}

/**
 * Build an attention with query width @p dim, key/value input width @p ctx_dim, @p n_head heads;
 * q/k/v carry a bias only when @p qkv_bias (the output projection always does).
 * @param dim (int)
 * @param ctx_dim (int)
 * @param n_head (int)
 * @param qkv_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (SDAttention*)
 */
static SDAttention* sd_attention_create(int dim, int ctx_dim, int n_head, bool qkv_bias,
                                        DType dtype, DeviceType device) {
    if (n_head <= 0 || dim % n_head != 0) {
        LOG_ERROR("SD attention: width %d is not divisible into %d heads", dim, n_head);
        return NULL;
    }
    SDAttention* a = cml_calloc(1, sizeof(SDAttention));
    if (!a)
        return NULL;
    if (sd_module_init((Module*)a, "Attention", sd_attention_free) != 0) {
        cml_free(a);
        return NULL;
    }
    a->n_head = n_head;
    a->q      = nn_linear(dim, dim, dtype, device, qkv_bias);
    a->k      = nn_linear(ctx_dim, dim, dtype, device, qkv_bias);
    a->v      = nn_linear(ctx_dim, dim, dtype, device, qkv_bias);
    a->o      = nn_linear(dim, dim, dtype, device, true);
    if (!a->q || !a->k || !a->v || !a->o) {
        module_free((Module*)a);
        return NULL;
    }
    module_adopt((Module*)a, (Module*)a->q, "to_q");
    module_adopt((Module*)a, (Module*)a->k, "to_k");
    module_adopt((Module*)a, (Module*)a->v, "to_v");
    module_adopt((Module*)a, (Module*)a->o, "to_out");
    return a;
}

/**
 * [B, C, H, W] -> [B, H*W, C] token layout.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_to_tokens(Tensor* x) {
    int shape[3]     = {x->shape[0], x->shape[1], x->shape[2] * x->shape[3]};
    int perm[3]      = {0, 2, 1};
    PermuteParams pp = {.perm = perm, .num_dims = 3};
    return uop_permute(uop_reshape_to(x, shape, 3), &pp);
}

/**
 * [B, H*W, C] tokens back to [B, C, H, W] using @p like for the spatial shape.
 * @param t (Tensor*)
 * @param like (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_from_tokens(Tensor* t, Tensor* like) {
    if (!t)
        return NULL;
    int perm[3]      = {0, 2, 1};
    PermuteParams pp = {.perm = perm, .num_dims = 3};
    int shape[4]     = {like->shape[0], t->shape[2], like->shape[2], like->shape[3]};
    return uop_reshape_to(uop_permute(t, &pp), shape, 4);
}

/**
 * Last-dim slice [lo, hi) of a [B, S, D] tensor.
 * @param x (Tensor*)
 * @param lo (int)
 * @param hi (int)
 * @return (Tensor*)
 */
static Tensor* sd_slice_last(Tensor* x, int lo, int hi) {
    int start[3]   = {0, 0, lo};
    int end[3]     = {x->shape[0], x->shape[1], hi};
    SliceParams sp = {.start = start, .end = end, .step = NULL, .num_dims = 3};
    return uop_slice(x, &sp);
}

/**
 * Spatial transformer: GroupNorm, 1x1 proj_in, tokens through self-attention, cross-attention to
 * @p ctx and a GEGLU feed-forward (each pre-LN with residual), 1x1 proj_out, plus the input.
 * @param st (SDSpatialTransformer*)
 * @param x (Tensor*)
 * @param ctx (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_spatial_transformer_run(SDSpatialTransformer* st, Tensor* x, Tensor* ctx) {
    if (!ctx)
        return NULL;
    Tensor* h = module_forward((Module*)st->norm, x);
    h         = h ? module_forward((Module*)st->proj_in, h) : NULL;
    h         = h ? sd_to_tokens(h) : NULL;
    Tensor* a = h ? module_forward((Module*)st->norm1, h) : NULL;
    a         = a ? sd_attention_run(st->attn1, a, NULL) : NULL;
    h         = a ? tensor_add(h, a) : NULL;
    a         = h ? module_forward((Module*)st->norm2, h) : NULL;
    a         = a ? sd_attention_run(st->attn2, a, ctx) : NULL;
    h         = a ? tensor_add(h, a) : NULL;
    a         = h ? module_forward((Module*)st->norm3, h) : NULL;
    a         = a ? module_forward((Module*)st->ff_proj, a) : NULL;
    if (!a)
        return NULL;
    int inner    = a->shape[2] / 2;
    Tensor* gate = module_forward((Module*)st->gelu, sd_slice_last(a, inner, 2 * inner));
    a            = gate ? uop_mul(sd_slice_last(a, 0, inner), gate) : NULL;
    a            = a ? module_forward((Module*)st->ff_out, a) : NULL;
    h            = a ? tensor_add(h, a) : NULL;
    h            = sd_from_tokens(h, x);
    h            = h ? module_forward((Module*)st->proj_out, h) : NULL;
    return h ? tensor_add(x, h) : NULL;
}

/**
 * Free a spatial transformer's norms, projections, attentions and feed-forward.
 * @param module (Module*)
 * @return (void)
 */
static void sd_spatial_transformer_free(Module* module) {
    SDSpatialTransformer* st = (SDSpatialTransformer*)module;
    module_free((Module*)st->norm);
    module_free((Module*)st->proj_in);
    module_free((Module*)st->norm1);
    module_free((Module*)st->attn1);
    module_free((Module*)st->norm2);
    module_free((Module*)st->attn2);
    module_free((Module*)st->norm3);
    module_free((Module*)st->ff_proj);
    module_free((Module*)st->gelu);
    module_free((Module*)st->ff_out);
    module_free((Module*)st->proj_out);
    cml_free(st);
}

/**
 * Build an SD v1 spatial transformer (depth 1) over @p ch channels with @p n_head heads and
 * cross-attention to a @p ctx_dim context.
 * @param ch (int)
 * @param n_head (int)
 * @param ctx_dim (int)
 * @param groups (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (SDSpatialTransformer*)
 */
static SDSpatialTransformer* sd_spatial_transformer_create(int ch, int n_head, int ctx_dim,
                                                           int groups, DType dt, DeviceType dev) {
    SDSpatialTransformer* st = cml_calloc(1, sizeof(SDSpatialTransformer));
    if (!st)
        return NULL;
    if (sd_module_init((Module*)st, "SpatialTransformer", sd_spatial_transformer_free) != 0) {
        cml_free(st);
        return NULL;
    }
    st->norm     = nn_groupnorm(groups, ch, 1e-6f, true, dt, dev);
    st->proj_in  = nn_conv2d(ch, ch, 1, 1, 0, 1, true, dt, dev);
    st->norm1    = nn_layernorm(ch, 1e-5f, true, dt, dev);
    st->attn1    = sd_attention_create(ch, ch, n_head, false, dt, dev);
    st->norm2    = nn_layernorm(ch, 1e-5f, true, dt, dev);
    st->attn2    = sd_attention_create(ch, ctx_dim, n_head, false, dt, dev);
    st->norm3    = nn_layernorm(ch, 1e-5f, true, dt, dev);
    st->ff_proj  = nn_linear(ch, 8 * ch, dt, dev, true);
    st->gelu     = nn_gelu(false);
    st->ff_out   = nn_linear(4 * ch, ch, dt, dev, true);
    st->proj_out = nn_conv2d(ch, ch, 1, 1, 0, 1, true, dt, dev);
    if (!st->norm || !st->proj_in || !st->norm1 || !st->attn1 || !st->norm2 || !st->attn2 ||
        !st->norm3 || !st->ff_proj || !st->gelu || !st->ff_out || !st->proj_out) {
        module_free((Module*)st);
        return NULL;
    }
    module_adopt((Module*)st, (Module*)st->norm, "norm");
    module_adopt((Module*)st, (Module*)st->proj_in, "proj_in");
    module_adopt((Module*)st, (Module*)st->norm1, "transformer_blocks.0.norm1");
    module_adopt((Module*)st, (Module*)st->attn1, "transformer_blocks.0.attn1");
    module_adopt((Module*)st, (Module*)st->norm2, "transformer_blocks.0.norm2");
    module_adopt((Module*)st, (Module*)st->attn2, "transformer_blocks.0.attn2");
    module_adopt((Module*)st, (Module*)st->norm3, "transformer_blocks.0.norm3");
    module_adopt((Module*)st, (Module*)st->ff_proj, "transformer_blocks.0.ff.net.0.proj");
    module_adopt((Module*)st, (Module*)st->ff_out, "transformer_blocks.0.ff.net.2");
    module_adopt((Module*)st, (Module*)st->proj_out, "proj_out");
    return st;
}

/**
 * VAE mid-block attention: x + proj_out(single-head attention over silu-free GroupNorm(x)).
 * @param va (SDVAEAttention*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_vae_attention_run(SDVAEAttention* va, Tensor* x) {
    Tensor* h = module_forward((Module*)va->norm, x);
    h         = h ? sd_attention_run(va->attn, sd_to_tokens(h), NULL) : NULL;
    h         = sd_from_tokens(h, x);
    return h ? tensor_add(x, h) : NULL;
}

/**
 * Free a VAE attention block.
 * @param module (Module*)
 * @return (void)
 */
static void sd_vae_attention_free(Module* module) {
    SDVAEAttention* va = (SDVAEAttention*)module;
    module_free((Module*)va->norm);
    module_free((Module*)va->attn);
    cml_free(va);
}

/**
 * Build a VAE attention block over @p ch channels (one head, biased q/k/v).
 * @param ch (int)
 * @param groups (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (SDVAEAttention*)
 */
static SDVAEAttention* sd_vae_attention_create(int ch, int groups, DType dt, DeviceType dev) {
    SDVAEAttention* va = cml_calloc(1, sizeof(SDVAEAttention));
    if (!va)
        return NULL;
    if (sd_module_init((Module*)va, "VAEAttention", sd_vae_attention_free) != 0) {
        cml_free(va);
        return NULL;
    }
    va->norm = nn_groupnorm(groups, ch, 1e-6f, true, dt, dev);
    va->attn = sd_attention_create(ch, ch, 1, true, dt, dev);
    if (!va->norm || !va->attn) {
        module_free((Module*)va);
        return NULL;
    }
    module_adopt((Module*)va, (Module*)va->norm, "group_norm");
    module_adopt((Module*)va, (Module*)va->attn, "attn");
    return va;
}

/**
 * Run a block: ResBlock, spatial transformer, VAE attention, then down/upsampling (each optional).
 * @param b (SDBlock*)
 * @param x (Tensor*)
 * @param emb_act (Tensor*)
 * @param ctx (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_block_run(SDBlock* b, Tensor* x, Tensor* emb_act, Tensor* ctx) {
    if (x && b->res)
        x = sd_resblock_run(b->res, x, emb_act);
    if (x && b->st)
        x = sd_spatial_transformer_run(b->st, x, ctx);
    if (x && b->attn)
        x = sd_vae_attention_run(b->attn, x);
    if (!x || b->resample == SD_RESAMPLE_NONE)
        return x;
    if (b->resample == SD_RESAMPLE_DOWN_ASYM) {
        int pad[8] = {0, 0, 0, 0, 0, 1, 0, 1};
        x          = uop_pad(x, pad, 4, 0.0f);
    } else if (b->resample == SD_RESAMPLE_UP) {
        int size[2] = {x->shape[2] * 2, x->shape[3] * 2};
        x           = f_interpolate(x, size, 2, UPSAMPLE_NEAREST, false);
    }
    return x ? module_forward((Module*)b->conv, x) : NULL;
}

/**
 * Module forward hook of a block: runs it without time embedding or context (VAE blocks).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_block_forward(Module* module, Tensor* input) {
    return sd_block_run((SDBlock*)module, input, NULL, NULL);
}

/**
 * Free a block's ResBlock, transformer, attention and resampling conv.
 * @param module (Module*)
 * @return (void)
 */
static void sd_block_free(Module* module) {
    SDBlock* b = (SDBlock*)module;
    module_free((Module*)b->res);
    module_free((Module*)b->st);
    module_free((Module*)b->attn);
    module_free((Module*)b->conv);
    cml_free(b);
}

/**
 * Build a block from @p s; the attention parts and resampler act on out_ch channels.
 * @param s (const SDBlockSpec*)
 * @return (Module*)
 */
static Module* sd_block_create(const SDBlockSpec* s) {
    SDBlock* b = cml_calloc(1, sizeof(SDBlock));
    if (!b)
        return NULL;
    if (module_init((Module*)b, "SDBlock", sd_block_forward, sd_block_free) != 0) {
        cml_free(b);
        return NULL;
    }
    int ch      = s->out_ch;
    b->resample = s->resample;
    bool ok     = s->res || s->in_ch == s->out_ch;
    if (ok && s->res) {
        b->res = sd_resblock_create(s);
        ok     = b->res && module_adopt((Module*)b, (Module*)b->res, "resnet") == 0;
    }
    if (ok && s->st_heads > 0) {
        b->st = sd_spatial_transformer_create(ch, s->st_heads, s->ctx_dim, s->groups, s->dtype,
                                              s->device);
        ok    = b->st && module_adopt((Module*)b, (Module*)b->st, "attention") == 0;
    }
    if (ok && s->vae_attn) {
        b->attn = sd_vae_attention_create(ch, s->groups, s->dtype, s->device);
        ok      = b->attn && module_adopt((Module*)b, (Module*)b->attn, "attention") == 0;
    }
    if (ok && s->resample != SD_RESAMPLE_NONE) {
        int stride = s->resample == SD_RESAMPLE_UP ? 1 : 2;
        int pad    = s->resample == SD_RESAMPLE_DOWN_ASYM ? 0 : 1;
        b->conv    = nn_conv2d(ch, ch, 3, stride, pad, 1, true, s->dtype, s->device);
        ok         = b->conv && module_adopt((Module*)b, (Module*)b->conv, "resample.conv") == 0;
    }
    if (!ok) {
        module_free((Module*)b);
        return NULL;
    }
    return (Module*)b;
}

/**
 * Append a block built from @p s to @p list; returns 0 on success.
 * @param list (ModuleList*)
 * @param s (const SDBlockSpec*)
 * @return (int)
 */
static int sd_append_block(ModuleList* list, const SDBlockSpec* s) {
    Module* b = sd_block_create(s);
    if (!b)
        return -1;
    if (module_list_append(list, b) != 0) {
        module_free(b);
        return -1;
    }
    return 0;
}

/**
 * Sinusoidal timestep embedding [B, dim] (LDM convention: cos half then sin half, frequencies
 * exp(-log(10000) * i / (dim/2))); @p t holds one timestep or one per batch row.
 * @param t (Tensor*)
 * @param batch (int)
 * @param dim (int)
 * @return (Tensor*)
 */
static Tensor* sd_timestep_embedding(Tensor* t, int batch, int dim) {
    if (!t || t->dtype != DTYPE_FLOAT32 || (t->numel != 1 && t->numel != (size_t)batch)) {
        LOG_ERROR("SD UNet: timesteps must be a float32 tensor with 1 or %d elements", batch);
        return NULL;
    }
    if (tensor_ensure_executed(t) != 0)
        return NULL;
    const float* tv = (const float*)tensor_data_ptr(t);
    if (!tv)
        return NULL;
    int shape[2]     = {batch, dim};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* e   = tensor_zeros(shape, 2, &cfg);
    float* data = e ? (float*)tensor_data_ptr(e) : NULL;
    if (!data) {
        tensor_free(e);
        return NULL;
    }
    int half = dim / 2;
    for (int b = 0; b < batch; b++) {
        double tb = (double)tv[t->numel == 1 ? 0 : b];
        for (int i = 0; i < half; i++) {
            double a                         = tb * exp(-log(10000.0) * (double)i / (double)half);
            data[(size_t)b * dim + i]        = (float)cos(a);
            data[(size_t)b * dim + half + i] = (float)sin(a);
        }
    }
    e->is_executed = true;
    return e;
}

typedef struct {
    Module base;
    UNetConfig cfg;
    Linear* time_fc1;
    Linear* time_fc2;
    Conv2d* conv_in;
    ModuleList* input_blocks;
    ModuleList* middle_blocks;
    ModuleList* output_blocks;
    GroupNorm* norm_out;
    Conv2d* conv_out;
} SDUNet;

/**
 * Predict the noise in @p latent [B, C, H, W] at @p timesteps given text @p context [B, S, ctx]:
 * time MLP, input blocks (skips kept), middle, output blocks over skip concatenations, out conv.
 * H and W must be divisible by 2^(levels-1). Lazy result, graph-owned until cml_reset_ir_context.
 * @param unet (Module*)
 * @param latent (Tensor*)
 * @param timesteps (Tensor*)
 * @param context (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_sd_unet_forward(Module* unet, Tensor* latent, Tensor* timesteps, Tensor* context) {
    SDUNet* u = (SDUNet*)unet;
    if (!u || !latent || !timesteps || !context)
        return NULL;
    int down = 1 << (u->cfg.num_channel_mult - 1);
    if (latent->ndim != 4 || latent->shape[1] != u->cfg.in_channels || latent->shape[2] % down ||
        latent->shape[3] % down || context->ndim != 3 || context->shape[0] != latent->shape[0] ||
        context->shape[2] != u->cfg.context_dim) {
        LOG_ERROR("SD UNet expects latent [B, %d, H, W] (H, W divisible by %d) and context "
                  "[B, S, %d]",
                  u->cfg.in_channels, down, u->cfg.context_dim);
        return NULL;
    }
    Tensor* temb = sd_timestep_embedding(timesteps, latent->shape[0], u->cfg.model_channels);
    Tensor* emb  = temb ? module_forward((Module*)u->time_fc1, temb) : NULL;
    tensor_free(temb);
    emb = emb ? module_forward((Module*)u->time_fc2, uop_silu(emb)) : NULL;
    emb = emb ? uop_silu(emb) : NULL;

    int n_in       = u->input_blocks->num_modules;
    Tensor** skips = emb ? cml_malloc((size_t)(n_in + 1) * sizeof(Tensor*)) : NULL;
    if (!skips)
        return NULL;
    int n      = 0;
    Tensor* h  = module_forward((Module*)u->conv_in, latent);
    skips[n++] = h;
    for (int i = 0; h && i < n_in; i++)
        skips[n++] = h =
            sd_block_run((SDBlock*)module_list_get(u->input_blocks, i), h, emb, context);
    for (int i = 0; h && i < u->middle_blocks->num_modules; i++)
        h = sd_block_run((SDBlock*)module_list_get(u->middle_blocks, i), h, emb, context);
    for (int i = 0; h && i < u->output_blocks->num_modules; i++) {
        Tensor* pair[2] = {h, skips[--n]};
        h               = uop_cat(pair, 2, 1);
        h = h ? sd_block_run((SDBlock*)module_list_get(u->output_blocks, i), h, emb, context)
              : NULL;
    }
    cml_free(skips);
    return h ? sd_norm_silu_conv(u->norm_out, u->conv_out, h) : NULL;
}

/**
 * Free the UNet's time MLP, convs, block lists and output norm.
 * @param module (Module*)
 * @return (void)
 */
static void sd_unet_free(Module* module) {
    SDUNet* u = (SDUNet*)module;
    module_free((Module*)u->time_fc1);
    module_free((Module*)u->time_fc2);
    module_free((Module*)u->conv_in);
    module_free((Module*)u->input_blocks);
    module_free((Module*)u->middle_blocks);
    module_free((Module*)u->output_blocks);
    module_free((Module*)u->norm_out);
    module_free((Module*)u->conv_out);
    cml_free(u);
}

/**
 * True when downsampling factor @p ds is one of the config's attention resolutions.
 * @param cfg (const UNetConfig*)
 * @param ds (int)
 * @return (bool)
 */
static bool sd_unet_has_attn(const UNetConfig* cfg, int ds) {
    for (int a = 0; a < cfg->num_attention_resolutions; a++)
        if (cfg->attention_resolutions[a] == ds)
            return true;
    return false;
}

/**
 * Fill the UNet's input, middle and output block lists (LDM openaimodel layout).
 * @param u (SDUNet*)
 * @return (int)
 */
static int sd_unet_build_blocks(SDUNet* u) {
    const UNetConfig* c = &u->cfg;
    int nr              = c->num_res_blocks;
    int* skip_ch        = cml_malloc((size_t)(c->num_channel_mult * (nr + 1) + 1) * sizeof(int));
    if (!skip_ch)
        return -1;
    SDBlockSpec s = {.emb_dim = c->time_embed_dim,
                     .res_eps = 1e-5f,
                     .groups  = c->norm_groups,
                     .ctx_dim = c->context_dim,
                     .dtype   = c->dtype,
                     .device  = c->device};
    int ch = c->model_channels, ds = 1, n = 0, rc = 0;
    skip_ch[n++] = ch;
    for (int level = 0; rc == 0 && level < c->num_channel_mult; level++) {
        for (int b = 0; rc == 0 && b < nr; b++) {
            s.in_ch  = ch;
            s.out_ch = ch = c->model_channels * c->channel_mult[level];
            s.res         = true;
            s.st_heads    = sd_unet_has_attn(c, ds) ? c->num_heads : 0;
            s.resample    = SD_RESAMPLE_NONE;
            rc            = sd_append_block(u->input_blocks, &s);
            skip_ch[n++]  = ch;
        }
        if (rc == 0 && level < c->num_channel_mult - 1) {
            s.in_ch = s.out_ch = ch;
            s.res              = false;
            s.st_heads         = 0;
            s.resample         = SD_RESAMPLE_DOWN;
            rc                 = sd_append_block(u->input_blocks, &s);
            skip_ch[n++]       = ch;
            ds *= 2;
        }
    }
    s.in_ch = s.out_ch = ch;
    s.res              = true;
    s.resample         = SD_RESAMPLE_NONE;
    s.st_heads         = c->num_heads;
    rc                 = rc ? rc : sd_append_block(u->middle_blocks, &s);
    s.st_heads         = 0;
    rc                 = rc ? rc : sd_append_block(u->middle_blocks, &s);
    for (int level = c->num_channel_mult - 1; rc == 0 && level >= 0; level--) {
        for (int b = 0; rc == 0 && b <= nr; b++) {
            s.in_ch  = ch + skip_ch[--n];
            s.out_ch = ch = c->model_channels * c->channel_mult[level];
            s.st_heads    = sd_unet_has_attn(c, ds) ? c->num_heads : 0;
            s.resample    = level > 0 && b == nr ? SD_RESAMPLE_UP : SD_RESAMPLE_NONE;
            rc            = sd_append_block(u->output_blocks, &s);
        }
        ds /= 2;
    }
    cml_free(skip_ch);
    return rc;
}

/**
 * Build the SD v1 denoising UNet (sinusoidal time MLP, ResBlocks with time injection, spatial
 * transformers with text cross-attention, skip-concatenating decoder). Its module forward
 * refuses; call cml_sd_unet_forward.
 * @param config (const UNetConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_unet(const UNetConfig* config) {
    UNetConfig cfg = config ? *config : stable_diffusion_v1_config().unet;
    int max_mult   = (int)(sizeof(cfg.channel_mult) / sizeof(cfg.channel_mult[0]));
    int max_attn = (int)(sizeof(cfg.attention_resolutions) / sizeof(cfg.attention_resolutions[0]));
    if (cfg.norm_groups <= 0)
        cfg.norm_groups = 32;
    if (cfg.num_channel_mult < 1 || cfg.num_channel_mult > max_mult ||
        cfg.num_attention_resolutions < 0 || cfg.num_attention_resolutions > max_attn ||
        cfg.num_res_blocks < 1 || cfg.model_channels <= 0 || cfg.model_channels % 2 != 0 ||
        cfg.time_embed_dim <= 0 || cfg.context_dim <= 0 || cfg.in_channels <= 0 ||
        cfg.out_channels <= 0) {
        LOG_ERROR("cml_zoo_stable_diffusion_unet: invalid config");
        return NULL;
    }
    DType dt       = cfg.dtype;
    DeviceType dev = cfg.device;

    SDUNet* u = cml_calloc(1, sizeof(SDUNet));
    if (!u)
        return NULL;
    if (sd_module_init((Module*)u, "SDUNet", sd_unet_free) != 0) {
        cml_free(u);
        return NULL;
    }
    u->cfg           = cfg;
    int mc           = cfg.model_channels;
    u->time_fc1      = nn_linear(mc, cfg.time_embed_dim, dt, dev, true);
    u->time_fc2      = nn_linear(cfg.time_embed_dim, cfg.time_embed_dim, dt, dev, true);
    u->conv_in       = nn_conv2d(cfg.in_channels, mc, 3, 1, 1, 1, true, dt, dev);
    u->input_blocks  = nn_module_list();
    u->middle_blocks = nn_module_list();
    u->output_blocks = nn_module_list();
    u->norm_out = nn_groupnorm(cfg.norm_groups, mc * cfg.channel_mult[0], 1e-5f, true, dt, dev);
    u->conv_out = nn_conv2d(mc * cfg.channel_mult[0], cfg.out_channels, 3, 1, 1, 1, true, dt, dev);
    if (!u->time_fc1 || !u->time_fc2 || !u->conv_in || !u->input_blocks || !u->middle_blocks ||
        !u->output_blocks || !u->norm_out || !u->conv_out || sd_unet_build_blocks(u) != 0) {
        module_free((Module*)u);
        return NULL;
    }
    module_adopt((Module*)u, (Module*)u->time_fc1, "time_embedding.linear_1");
    module_adopt((Module*)u, (Module*)u->time_fc2, "time_embedding.linear_2");
    module_adopt((Module*)u, (Module*)u->conv_in, "conv_in");
    module_adopt((Module*)u, (Module*)u->input_blocks, "input_blocks");
    module_adopt((Module*)u, (Module*)u->middle_blocks, "middle_block");
    module_adopt((Module*)u, (Module*)u->output_blocks, "output_blocks");
    module_adopt((Module*)u, (Module*)u->norm_out, "conv_norm_out");
    module_adopt((Module*)u, (Module*)u->conv_out, "conv_out");

    LOG_INFO("Created Stable Diffusion UNet: %d model channels, context_dim=%d", mc,
             cfg.context_dim);
    return (Module*)u;
}

typedef struct {
    Module base;
    VAEConfig cfg;
    Conv2d* enc_conv_in;
    ModuleList* enc_blocks;
    GroupNorm* enc_norm_out;
    Conv2d* enc_conv_out;
    Conv2d* quant_conv;
    Conv2d* post_quant_conv;
    Conv2d* dec_conv_in;
    ModuleList* dec_blocks;
    GroupNorm* dec_norm_out;
    Conv2d* dec_conv_out;
} SDVAE;

/**
 * Run every block of @p list over @p x (no time embedding or context).
 * @param list (ModuleList*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_run_blocks(ModuleList* list, Tensor* x) {
    for (int i = 0; x && i < list->num_modules; i++)
        x = sd_block_run((SDBlock*)module_list_get(list, i), x, NULL, NULL);
    return x;
}

/**
 * Slice channels [lo, hi) of a [B, C, H, W] tensor.
 * @param x (Tensor*)
 * @param lo (int)
 * @param hi (int)
 * @return (Tensor*)
 */
static Tensor* sd_slice_channels(Tensor* x, int lo, int hi) {
    int start[4]   = {0, lo, 0, 0};
    int end[4]     = {x->shape[0], hi, x->shape[2], x->shape[3]};
    SliceParams sp = {.start = start, .end = end, .step = NULL, .num_dims = 4};
    return uop_slice(x, &sp);
}

/**
 * VAE encoder: image [B, image_ch, H, W] -> posterior mean [B, latent_ch, H/f, W/f] (unscaled),
 * f = 2^(levels-1); *logvar_out (optional) receives the log-variance clamped to [-30, 20].
 * Multiply a sample (mean, or mean + exp(logvar/2) * noise) by CML_SD_VAE_SCALE_FACTOR before
 * the UNet. Lazy results, graph-owned until cml_reset_ir_context.
 * @param vae (Module*)
 * @param image (Tensor*)
 * @param logvar_out (Tensor**)
 * @return (Tensor*)
 */
Tensor* cml_sd_vae_encode(Module* vae, Tensor* image, Tensor** logvar_out) {
    SDVAE* v = (SDVAE*)vae;
    if (logvar_out)
        *logvar_out = NULL;
    if (!v || !image)
        return NULL;
    int f = 1 << (v->cfg.num_levels - 1);
    if (image->ndim != 4 || image->shape[1] != v->cfg.image_channels || image->shape[2] % f ||
        image->shape[3] % f) {
        LOG_ERROR("SD VAE encode expects an image [B, %d, H, W] with H, W divisible by %d",
                  v->cfg.image_channels, f);
        return NULL;
    }
    Tensor* h = module_forward((Module*)v->enc_conv_in, image);
    h         = h ? sd_run_blocks(v->enc_blocks, h) : NULL;
    h         = h ? sd_norm_silu_conv(v->enc_norm_out, v->enc_conv_out, h) : NULL;
    h         = h ? module_forward((Module*)v->quant_conv, h) : NULL;
    if (!h)
        return NULL;
    int z = v->cfg.latent_channels;
    if (logvar_out) {
        Tensor* lv  = sd_slice_channels(h, z, 2 * z);
        *logvar_out = lv ? uop_clamp(lv, -30.0f, 20.0f) : NULL;
        if (!*logvar_out)
            return NULL;
    }
    return sd_slice_channels(h, 0, z);
}

/**
 * VAE decoder: latent [B, latent_ch, h, w] already scaled by CML_SD_VAE_SCALE_FACTOR (as the UNet
 * produces) -> image [B, image_ch, h*f, w*f]. Lazy result, graph-owned until
 * cml_reset_ir_context.
 * @param vae (Module*)
 * @param latent (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_sd_vae_decode(Module* vae, Tensor* latent) {
    SDVAE* v = (SDVAE*)vae;
    if (!v || !latent)
        return NULL;
    if (latent->ndim != 4 || latent->shape[1] != v->cfg.latent_channels) {
        LOG_ERROR("SD VAE decode expects a latent [B, %d, h, w]", v->cfg.latent_channels);
        return NULL;
    }
    int one[4]  = {1, 1, 1, 1};
    Tensor* inv = uop_fill(one, 4, 1.0f / CML_SD_VAE_SCALE_FACTOR);
    Tensor* z   = inv ? uop_mul(latent, uop_expand_to(inv, latent->shape, 4)) : NULL;
    Tensor* h   = z ? module_forward((Module*)v->post_quant_conv, z) : NULL;
    h           = h ? module_forward((Module*)v->dec_conv_in, h) : NULL;
    h           = h ? sd_run_blocks(v->dec_blocks, h) : NULL;
    return h ? sd_norm_silu_conv(v->dec_norm_out, v->dec_conv_out, h) : NULL;
}

/**
 * Module forward hook: reconstruct @p input through the posterior mean (encode, scale, decode).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_vae_forward(Module* module, Tensor* input) {
    Tensor* mean = cml_sd_vae_encode(module, input, NULL);
    if (!mean)
        return NULL;
    int one[4]    = {1, 1, 1, 1};
    Tensor* scale = uop_fill(one, 4, CML_SD_VAE_SCALE_FACTOR);
    Tensor* z     = scale ? uop_mul(mean, uop_expand_to(scale, mean->shape, 4)) : NULL;
    return z ? cml_sd_vae_decode(module, z) : NULL;
}

/**
 * Free the VAE encoder and decoder layers.
 * @param module (Module*)
 * @return (void)
 */
static void sd_vae_free(Module* module) {
    SDVAE* v = (SDVAE*)module;
    module_free((Module*)v->enc_conv_in);
    module_free((Module*)v->enc_blocks);
    module_free((Module*)v->enc_norm_out);
    module_free((Module*)v->enc_conv_out);
    module_free((Module*)v->quant_conv);
    module_free((Module*)v->post_quant_conv);
    module_free((Module*)v->dec_conv_in);
    module_free((Module*)v->dec_blocks);
    module_free((Module*)v->dec_norm_out);
    module_free((Module*)v->dec_conv_out);
    cml_free(v);
}

/**
 * Fill the VAE encoder (down levels + mid) and decoder (mid + up levels) block lists.
 * @param v (SDVAE*)
 * @return (int)
 */
static int sd_vae_build_blocks(SDVAE* v) {
    const VAEConfig* c = &v->cfg;
    int last           = c->num_levels - 1;
    SDBlockSpec s      = {
             .res_eps = 1e-6f, .groups = c->norm_groups, .dtype = c->dtype, .device = c->device};
    int ch = c->block_channels[0], rc = 0;
    for (int level = 0; rc == 0 && level <= last; level++) {
        for (int b = 0; rc == 0 && b < c->num_res_blocks; b++) {
            s.in_ch  = ch;
            s.out_ch = ch = c->block_channels[level];
            s.res         = true;
            s.vae_attn    = false;
            s.resample    = SD_RESAMPLE_NONE;
            rc            = sd_append_block(v->enc_blocks, &s);
        }
        if (rc == 0 && level < last) {
            s.in_ch = s.out_ch = ch;
            s.res              = false;
            s.resample         = SD_RESAMPLE_DOWN_ASYM;
            rc                 = sd_append_block(v->enc_blocks, &s);
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        ModuleList* list = pass == 0 ? v->enc_blocks : v->dec_blocks;
        ch               = c->block_channels[last];
        s.in_ch = s.out_ch = ch;
        s.res              = true;
        s.resample         = SD_RESAMPLE_NONE;
        s.vae_attn         = true;
        rc                 = rc ? rc : sd_append_block(list, &s);
        s.vae_attn         = false;
        rc                 = rc ? rc : sd_append_block(list, &s);
    }
    for (int level = last; rc == 0 && level >= 0; level--) {
        for (int b = 0; rc == 0 && b <= c->num_res_blocks; b++) {
            s.in_ch  = ch;
            s.out_ch = ch = c->block_channels[level];
            s.res         = true;
            s.resample    = level > 0 && b == c->num_res_blocks ? SD_RESAMPLE_UP : SD_RESAMPLE_NONE;
            rc            = sd_append_block(v->dec_blocks, &s);
        }
    }
    return rc;
}

/**
 * Build the SD (AutoencoderKL) VAE: ResBlock encoder with asymmetric-pad stride-2 downsampling,
 * mid ResBlock/attention/ResBlock, mean/logvar head with quant_conv, and the mirrored decoder.
 * @param config (const VAEConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_vae(const VAEConfig* config) {
    VAEConfig cfg = config ? *config : stable_diffusion_v1_config().vae;
    int max_lv    = (int)(sizeof(cfg.block_channels) / sizeof(cfg.block_channels[0]));
    if (cfg.norm_groups <= 0)
        cfg.norm_groups = 32;
    if (cfg.num_levels < 1 || cfg.num_levels > max_lv || cfg.num_res_blocks < 1 ||
        cfg.latent_channels <= 0 || cfg.image_channels <= 0) {
        LOG_ERROR("cml_zoo_stable_diffusion_vae: invalid config");
        return NULL;
    }
    DType dt       = cfg.dtype;
    DeviceType dev = cfg.device;
    int z          = cfg.latent_channels;
    int top        = cfg.block_channels[cfg.num_levels - 1];

    SDVAE* v = cml_calloc(1, sizeof(SDVAE));
    if (!v)
        return NULL;
    if (module_init((Module*)v, "SDVAE", sd_vae_forward, sd_vae_free) != 0) {
        cml_free(v);
        return NULL;
    }
    v->cfg = cfg;
    v->enc_conv_in =
        nn_conv2d(cfg.image_channels, cfg.block_channels[0], 3, 1, 1, 1, true, dt, dev);
    v->enc_blocks      = nn_module_list();
    v->enc_norm_out    = nn_groupnorm(cfg.norm_groups, top, 1e-6f, true, dt, dev);
    v->enc_conv_out    = nn_conv2d(top, 2 * z, 3, 1, 1, 1, true, dt, dev);
    v->quant_conv      = nn_conv2d(2 * z, 2 * z, 1, 1, 0, 1, true, dt, dev);
    v->post_quant_conv = nn_conv2d(z, z, 1, 1, 0, 1, true, dt, dev);
    v->dec_conv_in     = nn_conv2d(z, top, 3, 1, 1, 1, true, dt, dev);
    v->dec_blocks      = nn_module_list();
    v->dec_norm_out    = nn_groupnorm(cfg.norm_groups, cfg.block_channels[0], 1e-6f, true, dt, dev);
    v->dec_conv_out =
        nn_conv2d(cfg.block_channels[0], cfg.image_channels, 3, 1, 1, 1, true, dt, dev);
    if (!v->enc_conv_in || !v->enc_blocks || !v->enc_norm_out || !v->enc_conv_out ||
        !v->quant_conv || !v->post_quant_conv || !v->dec_conv_in || !v->dec_blocks ||
        !v->dec_norm_out || !v->dec_conv_out || sd_vae_build_blocks(v) != 0) {
        module_free((Module*)v);
        return NULL;
    }
    module_adopt((Module*)v, (Module*)v->enc_conv_in, "encoder.conv_in");
    module_adopt((Module*)v, (Module*)v->enc_blocks, "encoder.blocks");
    module_adopt((Module*)v, (Module*)v->enc_norm_out, "encoder.conv_norm_out");
    module_adopt((Module*)v, (Module*)v->enc_conv_out, "encoder.conv_out");
    module_adopt((Module*)v, (Module*)v->quant_conv, "quant_conv");
    module_adopt((Module*)v, (Module*)v->post_quant_conv, "post_quant_conv");
    module_adopt((Module*)v, (Module*)v->dec_conv_in, "decoder.conv_in");
    module_adopt((Module*)v, (Module*)v->dec_blocks, "decoder.blocks");
    module_adopt((Module*)v, (Module*)v->dec_norm_out, "decoder.conv_norm_out");
    module_adopt((Module*)v, (Module*)v->dec_conv_out, "decoder.conv_out");

    LOG_INFO("Created Stable Diffusion VAE: %d latent channels", z);
    return (Module*)v;
}

typedef struct {
    Module base;
    Embedding* tok_emb;
    Embedding* pos_emb;
    ModuleList* blocks;
    LayerNorm* ln;
    Linear* proj;
    int max_seq_len;
} SDTextEncoder;

/**
 * CLIP text encoder forward: token ids [B, S] -> per-token hidden states [B, S, D] (token +
 * learned position embeddings, causal pre-LN QuickGELU blocks, final LN, optional projection).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* sd_text_encoder_forward(Module* module, Tensor* input) {
    SDTextEncoder* te = (SDTextEncoder*)module;
    if (!te || !input || input->ndim != 2 || input->shape[1] > te->max_seq_len) {
        LOG_ERROR("SD text encoder expects token ids [batch, seq <= %d]", te ? te->max_seq_len : 0);
        return NULL;
    }
    Tensor* x         = module_forward((Module*)te->tok_emb, input);
    Tensor* positions = x ? zoo_position_ids(0, input->shape[1]) : NULL;
    Tensor* pos       = positions ? module_forward((Module*)te->pos_emb, positions) : NULL;
    tensor_free(positions);
    x = pos ? tensor_add(x, pos) : NULL;
    for (int i = 0; x && i < te->blocks->num_modules; i++)
        x = module_forward(module_list_get(te->blocks, i), x);
    x = x ? module_forward((Module*)te->ln, x) : NULL;
    return x && te->proj ? module_forward((Module*)te->proj, x) : x;
}

/**
 * Free the text encoder's embeddings, blocks, final norm and projection.
 * @param module (Module*)
 * @return (void)
 */
static void sd_text_encoder_free(Module* module) {
    SDTextEncoder* te = (SDTextEncoder*)module;
    module_free((Module*)te->tok_emb);
    module_free((Module*)te->pos_emb);
    module_free((Module*)te->blocks);
    module_free((Module*)te->ln);
    module_free((Module*)te->proj);
    cml_free(te);
}

/**
 * Build the SD CLIP text encoder (projection only when projection_dim != embed_dim); its
 * forward maps token ids [B, S] to the [B, S, D] context the UNet cross-attends to.
 * @param config (const CLIPConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion_clip(const CLIPConfig* config) {
    CLIPConfig cfg = config ? *config : stable_diffusion_v1_config().clip;
    int d          = cfg.embed_dim;
    if (d <= 0 || cfg.num_heads <= 0 || d % cfg.num_heads != 0 || cfg.max_seq_len <= 0 ||
        cfg.vocab_size <= 0 || cfg.num_layers < 0 || cfg.projection_dim <= 0)
        return NULL;
    SDTextEncoder* te = cml_calloc(1, sizeof(SDTextEncoder));
    if (!te)
        return NULL;
    if (module_init((Module*)te, "CLIPTextEncoder", sd_text_encoder_forward,
                    sd_text_encoder_free) != 0) {
        cml_free(te);
        return NULL;
    }
    te->max_seq_len = cfg.max_seq_len;
    te->tok_emb     = nn_embedding(cfg.vocab_size, d, -1, cfg.dtype, cfg.device);
    te->pos_emb     = nn_embedding(cfg.max_seq_len, d, -1, cfg.dtype, cfg.device);
    te->blocks      = nn_module_list();
    te->ln          = nn_layernorm(d, 1e-5f, true, cfg.dtype, cfg.device);
    if (cfg.projection_dim != d)
        te->proj = nn_linear(d, cfg.projection_dim, cfg.dtype, cfg.device, false);
    for (int i = 0; te->blocks && i < cfg.num_layers; i++) {
        ZooPreNormBlock* blk = zoo_prenorm_block("CLIPTextBlock", d, cfg.num_heads, 4 * d, 1e-5f,
                                                 true, cfg.dtype, cfg.device);
        if (blk)
            blk->causal = true;
        if (!blk || module_list_append(te->blocks, (Module*)blk) != 0)
            module_free((Module*)blk);
    }
    if (!te->tok_emb || !te->pos_emb || !te->blocks || !te->ln ||
        (cfg.projection_dim != d && !te->proj) || te->blocks->num_modules != cfg.num_layers) {
        module_free((Module*)te);
        return NULL;
    }
    module_adopt((Module*)te, (Module*)te->tok_emb, "embeddings.token_embedding");
    module_adopt((Module*)te, (Module*)te->pos_emb, "embeddings.position_embedding");
    module_adopt((Module*)te, (Module*)te->blocks, "encoder.layers");
    module_adopt((Module*)te, (Module*)te->ln, "final_layer_norm");
    if (te->proj)
        module_adopt((Module*)te, (Module*)te->proj, "text_projection");

    LOG_INFO("Created CLIP text encoder: %d layers, dim=%d, vocab=%d", cfg.num_layers, d,
             cfg.vocab_size);
    return (Module*)te;
}

typedef struct {
    Module base;
    Module* text_encoder;
    Module* unet;
    Module* vae;
} SDPipeline;

/**
 * Free the pipeline's text encoder, UNet and VAE.
 * @param module (Module*)
 * @return (void)
 */
static void sd_pipeline_free(Module* module) {
    SDPipeline* p = (SDPipeline*)module;
    module_free(p->text_encoder);
    module_free(p->unet);
    module_free(p->vae);
    cml_free(p);
}

/**
 * Build the SD v1 pipeline container; children[0..2] are the text encoder, UNet and VAE. Its
 * module forward refuses (the stages take different inputs).
 * @param config (const StableDiffusionConfig*)
 * @return (Module*)
 */
Module* cml_zoo_stable_diffusion(const StableDiffusionConfig* config) {
    StableDiffusionConfig cfg = config ? *config : stable_diffusion_v1_config();
    SDPipeline* p             = cml_calloc(1, sizeof(SDPipeline));
    if (!p)
        return NULL;
    if (sd_module_init((Module*)p, "StableDiffusion", sd_pipeline_free) != 0) {
        cml_free(p);
        return NULL;
    }
    p->text_encoder = cml_zoo_stable_diffusion_clip(&cfg.clip);
    p->unet         = cml_zoo_stable_diffusion_unet(&cfg.unet);
    p->vae          = cml_zoo_stable_diffusion_vae(&cfg.vae);
    if (!p->text_encoder || !p->unet || !p->vae) {
        module_free((Module*)p);
        return NULL;
    }
    module_adopt((Module*)p, p->text_encoder, "text_encoder");
    module_adopt((Module*)p, p->unet, "unet");
    module_adopt((Module*)p, p->vae, "vae");

    LOG_INFO("Created Stable Diffusion v1: CLIP + UNet + VAE, %d timesteps", cfg.num_timesteps);
    return (Module*)p;
}

/**
 * Run the DDIM sampling loop: denoise a copy of @p initial_latent with @p unet conditioned on
 * @p context; returns the final latent (caller frees).
 * @param unet (Module*)
 * @param sched (CMLSDScheduler*)
 * @param initial_latent (Tensor*)
 * @param context (Tensor*)
 * @param num_inference_steps (int)
 * @return (Tensor*)
 */
Tensor* cml_sd_generate(Module* unet, CMLSDScheduler* sched, Tensor* initial_latent,
                        Tensor* context, int num_inference_steps) {
    if (!unet || !sched || !initial_latent || !context)
        return NULL;
    if (cml_sd_scheduler_set_steps(sched, num_inference_steps) != 0)
        return NULL;
    if (tensor_ensure_executed(initial_latent) != 0)
        return NULL;
    Tensor* latent = tensor_clone(initial_latent);
    if (!latent || tensor_ensure_executed(latent) != 0) {
        tensor_free(latent);
        return NULL;
    }
    float* ldata = (float*)tensor_data_ptr(latent);
    if (!ldata) {
        tensor_free(latent);
        return NULL;
    }
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int one = 1;
    for (int i = 0; i < num_inference_steps; i++) {
        float tv       = (float)sched->timesteps[i];
        Tensor* t      = tensor_from_data(&tv, &one, 1, &cfg);
        Tensor* x      = t ? tensor_from_data(ldata, latent->shape, latent->ndim, &cfg) : NULL;
        Tensor* eps    = x ? cml_sd_unet_forward(unet, x, t, context) : NULL;
        int rc         = eps ? tensor_ensure_executed(eps) : -1;
        const float* e = rc == 0 ? (const float*)tensor_data_ptr(eps) : NULL;
        if (e && eps->numel == latent->numel)
            rc = cml_sd_scheduler_step(sched, e, ldata, latent->numel, i);
        else
            rc = -1;
        tensor_free(t);
        tensor_free(x);
        if (rc != 0) {
            LOG_ERROR("cml_sd_generate: UNet step %d failed", i);
            tensor_free(latent);
            return NULL;
        }
    }
    return latent;
}
