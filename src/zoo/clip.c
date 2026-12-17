#include "zoo/clip.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "tensor/tensor_manipulation.h"
#include "tensor/tensor_views.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * CLIP ViT-B/32 config: 768-dim/12-layer vision, 512-dim/12-layer text, 512 embed.
 * @return (CMLCLIPConfig)
 */
CMLCLIPConfig cml_zoo_clip_config_vit_b32(void) {
    return (CMLCLIPConfig){.image_size    = 224,
                           .patch_size    = 32,
                           .vision_layers = 12,
                           .vision_heads  = 12,
                           .vision_dim    = 768,
                           .text_layers   = 12,
                           .text_heads    = 8,
                           .text_dim      = 512,
                           .vocab_size    = 49408,
                           .max_text_len  = 77,
                           .embed_dim     = 512};
}

/**
 * CLIP ViT-B/16 config: 768-dim/12-layer vision (patch 16), 512-dim text, 512 embed.
 * @return (CMLCLIPConfig)
 */
CMLCLIPConfig cml_zoo_clip_config_vit_b16(void) {
    return (CMLCLIPConfig){.image_size    = 224,
                           .patch_size    = 16,
                           .vision_layers = 12,
                           .vision_heads  = 12,
                           .vision_dim    = 768,
                           .text_layers   = 12,
                           .text_heads    = 8,
                           .text_dim      = 512,
                           .vocab_size    = 49408,
                           .max_text_len  = 77,
                           .embed_dim     = 512};
}

/**
 * CLIP ViT-L/14 config: 1024-dim/24-layer vision (patch 14), 768-dim text, 768 embed.
 * @return (CMLCLIPConfig)
 */
CMLCLIPConfig cml_zoo_clip_config_vit_l14(void) {
    return (CMLCLIPConfig){.image_size    = 224,
                           .patch_size    = 14,
                           .vision_layers = 24,
                           .vision_heads  = 16,
                           .vision_dim    = 1024,
                           .text_layers   = 12,
                           .text_heads    = 12,
                           .text_dim      = 768,
                           .vocab_size    = 49408,
                           .max_text_len  = 77,
                           .embed_dim     = 768};
}

/**
 * Build one CLIP vision transformer block (pre-norm attention + QuickGELU MLP, non-causal).
 * @param dim (int)
 * @param n_head (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_vision_block(int dim, int n_head, DType dtype, DeviceType device) {
    return (Module*)zoo_prenorm_block("CLIPVisionBlock", dim, n_head, dim * 4, 1e-5f, true, dtype,
                                      device);
}

/**
 * Build one CLIP text transformer block (pre-norm) with causal attention enabled.
 * @param dim (int)
 * @param n_head (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_text_block(int dim, int n_head, DType dtype, DeviceType device) {
    ZooPreNormBlock* block =
        zoo_prenorm_block("CLIPTextBlock", dim, n_head, dim * 4, 1e-5f, true, dtype, device);
    if (block) {
        multihead_attention_set_flash(block->attn, false, true);
        block->causal = true;
    }
    return (Module*)block;
}

typedef struct {
    Module base;

    Conv2d* vision_patch_embed;
    Parameter* vision_cls_token;
    Parameter* vision_pos_embed;
    LayerNorm* vision_ln_pre;
    ModuleList* vision_blocks;
    LayerNorm* vision_norm;
    Linear* vision_proj;

    Embedding* text_tok_embed;
    Parameter* text_pos_embed;
    ModuleList* text_blocks;
    LayerNorm* text_norm;
    Linear* text_proj;

    Parameter* logit_scale;

    int vision_dim;
    int text_dim;
    int embed_dim;
    int num_vision_patches;
    int vision_layers;
    int text_layers;
} CLIPModel;

/**
 * Module forward hook: encodes @p input as an image through the vision tower.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* clip_forward(Module* module, Tensor* input) {
    return clip_encode_image(module, input);
}

/**
 * Free the CLIP vision and text towers (patch embed, blocks, norms, projections).
 * @param module (Module*)
 * @return (void)
 */
static void clip_free(Module* module) {
    CLIPModel* clip = (CLIPModel*)module;
    if (!clip)
        return;

    if (clip->vision_patch_embed)
        module_free((Module*)clip->vision_patch_embed);
    if (clip->vision_ln_pre)
        module_free((Module*)clip->vision_ln_pre);
    if (clip->vision_blocks)
        module_free((Module*)clip->vision_blocks);
    if (clip->vision_norm)
        module_free((Module*)clip->vision_norm);
    if (clip->vision_proj)
        module_free((Module*)clip->vision_proj);

    if (clip->text_tok_embed)
        module_free((Module*)clip->text_tok_embed);
    if (clip->text_blocks)
        module_free((Module*)clip->text_blocks);
    if (clip->text_norm)
        module_free((Module*)clip->text_norm);
    if (clip->text_proj)
        module_free((Module*)clip->text_proj);

    cml_free(clip);
}

/**
 * Encode an image into the shared embedding space: patch embed, CLS+pos, ln_pre, blocks, then
 * the post-norm CLS token through the projection. Returns [B, embed_dim].
 * @param module (Module*)
 * @param image (Tensor*)
 * @return (Tensor*)
 */
Tensor* clip_encode_image(Module* module, Tensor* image) {
    CLIPModel* clip = (CLIPModel*)module;
    if (!clip || !image)
        return NULL;

    Tensor* patches = module_forward((Module*)clip->vision_patch_embed, image);
    if (!patches || patches->ndim != 4)
        return NULL;

    int batch   = patches->shape[0];
    int seq_len = clip->num_vision_patches;
    int dim     = clip->vision_dim;
    if (patches->shape[1] != dim || patches->shape[2] * patches->shape[3] != seq_len)
        return NULL;

    int flat_shape[] = {batch, dim, seq_len};
    patches          = uop_reshape_to(patches, flat_shape, 3);
    if (!patches)
        return NULL;
    patches = tensor_transpose(patches, 1, 2);
    if (!patches)
        return NULL;

    int cls_shape[] = {batch, 1, dim};
    Tensor* cls     = tensor_expand(clip->vision_cls_token->tensor, cls_shape, 3);
    if (!cls)
        return NULL;
    Tensor* tensors[] = {cls, patches};
    Tensor* x         = tensor_concat(tensors, 2, 1);
    if (!x)
        return NULL;

    x = tensor_add(x, clip->vision_pos_embed->tensor);
    if (!x)
        return NULL;

    x = module_forward((Module*)clip->vision_ln_pre, x);
    if (!x)
        return NULL;

    for (int i = 0; i < clip->vision_layers; i++) {
        Module* block = module_list_get(clip->vision_blocks, i);
        if (!block)
            return NULL;
        x = module_forward(block, x);
        if (!x)
            return NULL;
    }

    x = module_forward((Module*)clip->vision_norm, x);
    if (!x)
        return NULL;

    Tensor* pooled = zoo_first_token(x);
    if (!pooled)
        return NULL;
    return module_forward((Module*)clip->vision_proj, pooled);
}

/**
 * Encode token ids into the shared embedding space; returns [B, embed_dim].
 * @param module (Module*)
 * @param text (Tensor*)
 * @return (Tensor*)
 */
Tensor* clip_encode_text(Module* module, Tensor* text) {
    CLIPModel* clip = (CLIPModel*)module;
    if (!clip || !text || text->ndim < 1 || text->ndim > 2)
        return NULL;

    int seq_len = text->shape[text->ndim - 1];
    int batch   = text->ndim == 2 ? text->shape[0] : 1;
    if (seq_len <= 0 || seq_len > clip->text_pos_embed->tensor->shape[1]) {
        LOG_ERROR("CLIP: text length %d exceeds context %d", seq_len,
                  clip->text_pos_embed->tensor->shape[1]);
        return NULL;
    }

    int tok_shape[] = {batch, seq_len};
    Tensor* tokens  = uop_reshape_to(text, tok_shape, 2);
    if (!tokens)
        return NULL;

    Tensor* x = module_forward((Module*)clip->text_tok_embed, tokens);
    if (!x)
        return NULL;

    Tensor* pos = tensor_narrow(clip->text_pos_embed->tensor, 1, 0, seq_len);
    if (!pos)
        return NULL;
    x = tensor_add(x, pos);
    if (!x)
        return NULL;

    for (int i = 0; i < clip->text_layers; i++) {
        Module* block = module_list_get(clip->text_blocks, i);
        if (!block)
            return NULL;
        x = module_forward(block, x);
        if (!x)
            return NULL;
    }

    x = module_forward((Module*)clip->text_norm, x);
    if (!x)
        return NULL;

    int idx_shape[]   = {batch};
    TensorConfig icfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* eot_rows = tensor_empty(idx_shape, 1, &icfg);
    if (!eot_rows)
        return NULL;
    float* rows = (float*)tensor_data_ptr(eot_rows);
    if (!rows) {
        tensor_free(eot_rows);
        return NULL;
    }
    tensor_ensure_executed(text);
    for (int b = 0; b < batch; b++) {
        int best     = 0;
        float best_v = tensor_get_float(text, (size_t)b * seq_len);
        for (int t = 1; t < seq_len; t++) {
            float v = tensor_get_float(text, (size_t)b * seq_len + t);
            if (v > best_v) {
                best_v = v;
                best   = t;
            }
        }
        rows[b] = (float)(b * seq_len + best);
    }
    eot_rows->is_executed = true;

    int flat_shape[] = {batch * seq_len, clip->text_dim};
    Tensor* flat     = uop_reshape_to(x, flat_shape, 2);
    Tensor* pooled   = flat ? uop_gather(flat, eot_rows, 0) : NULL;
    tensor_free(eot_rows);
    if (!pooled)
        return NULL;
    return module_forward((Module*)clip->text_proj, pooled);
}

/**
 * Symmetric InfoNCE loss over image/text embedding similarities scaled by 1/@p temperature.
 * @param image_embeds (Tensor*)
 * @param text_embeds (Tensor*)
 * @param temperature (float)
 * @return (Tensor*)
 */
Tensor* clip_contrastive_loss(Tensor* image_embeds, Tensor* text_embeds, float temperature) {
    if (!image_embeds || !text_embeds)
        return NULL;

    Tensor* text_t = tensor_transpose(text_embeds, 0, 1);
    if (!text_t)
        return NULL;

    Tensor* logits = tensor_matmul(image_embeds, text_t);
    if (!logits)
        return NULL;

    TensorConfig tcfg = {.dtype = image_embeds->dtype, .device = image_embeds->device};
    int scale_shape[] = {1};
    Tensor* scale     = tensor_full(scale_shape, 1, &tcfg, 1.0f / temperature);
    if (!scale)
        return NULL;

    logits = tensor_mul(logits, scale);
    if (!logits || logits->ndim != 2 || logits->shape[0] != logits->shape[1])
        return NULL;

    int n                = logits->shape[0];
    Tensor* softmax_rows = tensor_softmax(logits, 1);
    Tensor* softmax_cols = tensor_softmax(logits, 0);
    if (!softmax_rows || !softmax_cols)
        return NULL;

    Tensor* log_rows = tensor_log(softmax_rows);
    Tensor* log_cols = tensor_log(softmax_cols);
    if (!log_rows || !log_cols)
        return NULL;

    Tensor* log_sum = tensor_add(log_rows, log_cols);
    if (!log_sum)
        return NULL;

    int eye_shape[]   = {n, n};
    TensorConfig ecfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* eye = tensor_empty(eye_shape, 2, &ecfg);
    if (!eye)
        return NULL;
    float* eye_data = (float*)tensor_data_ptr(eye);
    if (!eye_data) {
        tensor_free(eye);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            eye_data[(size_t)i * n + j] = i == j ? 1.0f : 0.0f;
    eye->is_executed = true;

    Tensor* diag = tensor_mul(log_sum, eye);
    tensor_free(eye);
    if (!diag)
        return NULL;

    Tensor* total = tensor_sum(diag, -1, false);
    if (!total)
        return NULL;

    int result_shape[] = {1};
    Tensor* coef       = tensor_full(result_shape, 1, &tcfg, -0.5f / (float)n);
    if (!coef)
        return NULL;
    return tensor_mul(total, coef);
}

/**
 * Build a dual-encoder CLIP model from @p config: ViT vision tower, text tower, learnable temp.
 * @param config (CMLCLIPConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_clip_create(CMLCLIPConfig* config, DType dtype, DeviceType device) {
    if (!config)
        return NULL;

    CLIPModel* clip = cml_malloc(sizeof(CLIPModel));
    if (!clip)
        return NULL;

    if (module_init((Module*)clip, "CLIP", clip_forward, clip_free) != 0) {
        cml_free(clip);
        return NULL;
    }

    int num_patches =
        (config->image_size / config->patch_size) * (config->image_size / config->patch_size);

    clip->vision_dim         = config->vision_dim;
    clip->text_dim           = config->text_dim;
    clip->embed_dim          = config->embed_dim;
    clip->num_vision_patches = num_patches;
    clip->vision_layers      = config->vision_layers;
    clip->text_layers        = config->text_layers;

    clip->vision_patch_embed = nn_conv2d(3, config->vision_dim, config->patch_size,
                                         config->patch_size, 0, 1, false, dtype, device);

    TensorConfig tcfg = {
        .dtype  = dtype,
        .device = device,
    };

    int cls_shape[] = {1, 1, config->vision_dim};
    Tensor* cls_t   = tensor_zeros(cls_shape, 3, &tcfg);
    module_add_parameter((Module*)clip, cls_t, "vision_cls_token", true);
    clip->vision_cls_token = module_get_parameter((Module*)clip, "vision_cls_token");

    int vpos_shape[] = {1, num_patches + 1, config->vision_dim};
    Tensor* vpos_t   = tensor_zeros(vpos_shape, 3, &tcfg);
    module_add_parameter((Module*)clip, vpos_t, "vision_pos_embed", true);
    clip->vision_pos_embed = module_get_parameter((Module*)clip, "vision_pos_embed");

    clip->vision_ln_pre = nn_layernorm(config->vision_dim, 1e-5f, true, dtype, device);

    clip->vision_blocks = nn_module_list();
    for (int i = 0; i < config->vision_layers; i++)
        module_list_append(
            clip->vision_blocks,
            create_vision_block(config->vision_dim, config->vision_heads, dtype, device));

    clip->vision_norm = nn_layernorm(config->vision_dim, 1e-5f, true, dtype, device);
    clip->vision_proj = nn_linear(config->vision_dim, config->embed_dim, dtype, device, false);

    clip->text_tok_embed = nn_embedding(config->vocab_size, config->text_dim, -1, dtype, device);

    int tpos_shape[] = {1, config->max_text_len, config->text_dim};
    Tensor* tpos_t   = tensor_zeros(tpos_shape, 3, &tcfg);
    module_add_parameter((Module*)clip, tpos_t, "text_pos_embed", true);
    clip->text_pos_embed = module_get_parameter((Module*)clip, "text_pos_embed");

    clip->text_blocks = nn_module_list();
    for (int i = 0; i < config->text_layers; i++)
        module_list_append(clip->text_blocks,
                           create_text_block(config->text_dim, config->text_heads, dtype, device));

    clip->text_norm = nn_layernorm(config->text_dim, 1e-5f, true, dtype, device);
    clip->text_proj = nn_linear(config->text_dim, config->embed_dim, dtype, device, false);

    int scale_shape[] = {1};
    Tensor* scale_t   = tensor_full(scale_shape, 1, &tcfg, logf(1.0f / 0.07f));
    module_add_parameter((Module*)clip, scale_t, "logit_scale", true);
    clip->logit_scale = module_get_parameter((Module*)clip, "logit_scale");

    if (!clip->vision_patch_embed || !clip->vision_cls_token || !clip->vision_pos_embed ||
        !clip->vision_ln_pre || !clip->vision_blocks || !clip->vision_norm || !clip->vision_proj ||
        !clip->text_tok_embed || !clip->text_pos_embed || !clip->text_blocks || !clip->text_norm ||
        !clip->text_proj || clip->vision_blocks->num_modules != config->vision_layers ||
        clip->text_blocks->num_modules != config->text_layers) {
        module_free((Module*)clip);
        return NULL;
    }
    module_adopt((Module*)clip, (Module*)clip->vision_patch_embed, "vision_patch_embed");
    module_adopt((Module*)clip, (Module*)clip->vision_ln_pre, "vision_ln_pre");
    module_adopt((Module*)clip, (Module*)clip->vision_blocks, "vision_blocks");
    module_adopt((Module*)clip, (Module*)clip->vision_norm, "vision_norm");
    module_adopt((Module*)clip, (Module*)clip->vision_proj, "vision_proj");
    module_adopt((Module*)clip, (Module*)clip->text_tok_embed, "text_tok_embed");
    module_adopt((Module*)clip, (Module*)clip->text_blocks, "text_blocks");
    module_adopt((Module*)clip, (Module*)clip->text_norm, "text_norm");
    module_adopt((Module*)clip, (Module*)clip->text_proj, "text_proj");

    LOG_INFO("Created CLIP (vision: %dL/%dd/patch%d, text: %dL/%dd, embed=%d)",
             config->vision_layers, config->vision_dim, config->patch_size, config->text_layers,
             config->text_dim, config->embed_dim);
    return (Module*)clip;
}
