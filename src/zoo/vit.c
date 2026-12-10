#include "zoo/vit.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "autograd/forward_ops.h"
#include "tensor/tensor_manipulation.h"
#include "tensor/tensor_views.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Config for ViT-Tiny/16 (hidden 192, 12 layers, 3 heads, MLP 768).
 * @return (ViTConfig)
 */
ViTConfig cml_zoo_vit_config_tiny(void) {
    return (ViTConfig){.image_size  = 224,
                       .patch_size  = 16,
                       .num_classes = 1000,
                       .n_layer     = 12,
                       .n_head      = 3,
                       .hidden_size = 192,
                       .mlp_dim     = 768};
}

/**
 * Config for ViT-Small/16 (hidden 384, 12 layers, 6 heads, MLP 1536).
 * @return (ViTConfig)
 */
ViTConfig cml_zoo_vit_config_small(void) {
    return (ViTConfig){.image_size  = 224,
                       .patch_size  = 16,
                       .num_classes = 1000,
                       .n_layer     = 12,
                       .n_head      = 6,
                       .hidden_size = 384,
                       .mlp_dim     = 1536};
}

/**
 * Config for ViT-Base/16 (hidden 768, 12 layers, 12 heads, MLP 3072).
 * @return (ViTConfig)
 */
ViTConfig cml_zoo_vit_config_base(void) {
    return (ViTConfig){.image_size  = 224,
                       .patch_size  = 16,
                       .num_classes = 1000,
                       .n_layer     = 12,
                       .n_head      = 12,
                       .hidden_size = 768,
                       .mlp_dim     = 3072};
}

/**
 * Config for ViT-Large/16 (hidden 1024, 24 layers, 16 heads, MLP 4096).
 * @return (ViTConfig)
 */
ViTConfig cml_zoo_vit_config_large(void) {
    return (ViTConfig){.image_size  = 224,
                       .patch_size  = 16,
                       .num_classes = 1000,
                       .n_layer     = 24,
                       .n_head      = 16,
                       .hidden_size = 1024,
                       .mlp_dim     = 4096};
}

/**
 * Build one ViT transformer encoder block as a shared pre-norm attention+MLP block.
 * @param hidden_size (int)
 * @param n_head (int)
 * @param mlp_dim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_vit_block(int hidden_size, int n_head, int mlp_dim, DType dtype,
                                DeviceType device) {
    return (Module*)zoo_prenorm_block("ViTBlock", hidden_size, n_head, mlp_dim, 1e-6f, false, dtype,
                                      device);
}

typedef struct {
    Module base;
    Conv2d* patch_embed;
    Parameter* cls_token;
    Parameter* pos_embed;
    ModuleList* blocks;
    LayerNorm* norm;
    Linear* head;
    int num_patches;
    int hidden_size;
    int n_layer;
} ViTModel;

/**
 * Forward: patch-embed, prepend CLS token, add pos embed, run blocks, norm, classify the CLS token.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* vit_forward(Module* module, Tensor* input) {
    ViTModel* vit = (ViTModel*)module;
    if (!vit || !input)
        return NULL;

    Tensor* patches = module_forward((Module*)vit->patch_embed, input);
    if (!patches || patches->ndim != 4)
        return NULL;

    int batch   = patches->shape[0];
    int seq_len = vit->num_patches;
    int dim     = vit->hidden_size;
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
    Tensor* cls     = tensor_expand(vit->cls_token->tensor, cls_shape, 3);
    if (!cls)
        return NULL;
    Tensor* tensors[] = {cls, patches};
    Tensor* x         = tensor_concat(tensors, 2, 1);
    if (!x)
        return NULL;

    x = tensor_add(x, vit->pos_embed->tensor);
    if (!x)
        return NULL;

    for (int i = 0; i < vit->n_layer; i++) {
        Module* block = module_list_get(vit->blocks, i);
        if (!block)
            return NULL;
        x = module_forward(block, x);
        if (!x)
            return NULL;
    }

    x = module_forward((Module*)vit->norm, x);
    if (!x)
        return NULL;

    Tensor* cls_out = zoo_first_token(x);
    if (!cls_out)
        return NULL;
    return module_forward((Module*)vit->head, cls_out);
}

/**
 * Free the ViT patch embed, encoder blocks, final norm and classification head.
 * @param module (Module*)
 * @return (void)
 */
static void vit_free(Module* module) {
    ViTModel* vit = (ViTModel*)module;
    if (!vit)
        return;
    if (vit->patch_embed)
        module_free((Module*)vit->patch_embed);
    if (vit->blocks)
        module_free((Module*)vit->blocks);
    if (vit->norm)
        module_free((Module*)vit->norm);
    if (vit->head)
        module_free((Module*)vit->head);
    cml_free(vit);
}

/**
 * Build a Vision Transformer from @p config: conv patch embed, CLS and pos params, N blocks,
 * final norm and classification head.
 * @param config (ViTConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_vit_create(ViTConfig* config, DType dtype, DeviceType device) {
    if (!config)
        return NULL;

    ViTModel* vit = cml_malloc(sizeof(ViTModel));
    if (!vit)
        return NULL;

    if (module_init((Module*)vit, "ViT", vit_forward, vit_free) != 0) {
        cml_free(vit);
        return NULL;
    }

    int num_patches =
        (config->image_size / config->patch_size) * (config->image_size / config->patch_size);

    vit->hidden_size = config->hidden_size;
    vit->num_patches = num_patches;
    vit->n_layer     = config->n_layer;

    vit->patch_embed = nn_conv2d(3, config->hidden_size, config->patch_size, config->patch_size, 0,
                                 1, true, dtype, device);

    TensorConfig tcfg  = {.dtype = dtype, .device = device};
    int cls_shape[]    = {1, 1, config->hidden_size};
    Tensor* cls_tensor = tensor_zeros(cls_shape, 3, &tcfg);
    vit->cls_token     = NULL;
    module_add_parameter((Module*)vit, cls_tensor, "cls_token", true);
    vit->cls_token = module_get_parameter((Module*)vit, "cls_token");

    int pos_shape[]    = {1, num_patches + 1, config->hidden_size};
    Tensor* pos_tensor = tensor_zeros(pos_shape, 3, &tcfg);
    module_add_parameter((Module*)vit, pos_tensor, "pos_embed", true);
    vit->pos_embed = module_get_parameter((Module*)vit, "pos_embed");

    vit->blocks = nn_module_list();
    for (int i = 0; i < config->n_layer; i++)
        module_list_append(vit->blocks, create_vit_block(config->hidden_size, config->n_head,
                                                         config->mlp_dim, dtype, device));

    vit->norm = nn_layernorm(config->hidden_size, 1e-6f, true, dtype, device);
    vit->head = nn_linear(config->hidden_size, config->num_classes, dtype, device, true);

    if (!vit->patch_embed || !vit->cls_token || !vit->pos_embed || !vit->blocks || !vit->norm ||
        !vit->head || vit->blocks->num_modules != config->n_layer) {
        module_free((Module*)vit);
        return NULL;
    }
    zoo_adopt_params((Module*)vit, (Module*)vit->patch_embed, "patch_embed");
    zoo_adopt_params((Module*)vit, (Module*)vit->blocks, "blocks");
    zoo_adopt_params((Module*)vit, (Module*)vit->norm, "norm");
    zoo_adopt_params((Module*)vit, (Module*)vit->head, "head");

    LOG_INFO("Created ViT (%d layers, %d hidden, %d heads, patch=%d)", config->n_layer,
             config->hidden_size, config->n_head, config->patch_size);
    return (Module*)vit;
}
