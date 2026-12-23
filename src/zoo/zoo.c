#include "zoo/zoo.h"
#include "autograd/forward_ops.h"
#include <math.h>
#include "ops/uops.h"
#include "zoo/resnet.h"
#include "zoo/gpt2.h"
#include "zoo/bert.h"
#include "zoo/vit.h"
#include "zoo/clip.h"
#include "zoo/t5.h"
#include "zoo/unet.h"
#include "zoo/unet3d.h"
#include "zoo/rnnt.h"
#include "nn.h"
#include "nn/layers.h"
#include "nn/model_io.h"
#include "core/logging.h"
#include "core/config.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>
#include "core/dynlib.h"
#include "tensor/tensor_views.h"
#include "datasets/datasets.h"
#include "alloc/cml_allocator.h"

static const char* g_weights_base_url = "https://weights.cml-lib.org/v1";
static char g_weights_dir[512]        = "";

static const char* zoo_model_names[] = {
    [CML_ZOO_MLP_MNIST]      = "mlp_mnist",
    [CML_ZOO_MLP_CIFAR10]    = "mlp_cifar10",
    [CML_ZOO_RESNET18]       = "resnet18",
    [CML_ZOO_RESNET34]       = "resnet34",
    [CML_ZOO_RESNET50]       = "resnet50",
    [CML_ZOO_VGG11]          = "vgg11",
    [CML_ZOO_VGG16]          = "vgg16",
    [CML_ZOO_GPT2_SMALL]     = "gpt2_small",
    [CML_ZOO_GPT2_MEDIUM]    = "gpt2_medium",
    [CML_ZOO_GPT2_LARGE]     = "gpt2_large",
    [CML_ZOO_GPT2_XL]        = "gpt2_xl",
    [CML_ZOO_BERT_TINY]      = "bert_tiny",
    [CML_ZOO_BERT_MINI]      = "bert_mini",
    [CML_ZOO_BERT_SMALL]     = "bert_small",
    [CML_ZOO_BERT_BASE]      = "bert_base",
    [CML_ZOO_BERT_LARGE]     = "bert_large",
    [CML_ZOO_VIT_TINY]       = "vit_tiny",
    [CML_ZOO_VIT_SMALL]      = "vit_small",
    [CML_ZOO_VIT_BASE]       = "vit_base",
    [CML_ZOO_VIT_LARGE]      = "vit_large",
    [CML_ZOO_CLIP_VIT_B32]   = "clip_vit_b32",
    [CML_ZOO_CLIP_VIT_B16]   = "clip_vit_b16",
    [CML_ZOO_CLIP_VIT_L14]   = "clip_vit_l14",
    [CML_ZOO_T5_SMALL]       = "t5_small",
    [CML_ZOO_T5_BASE]        = "t5_base",
    [CML_ZOO_T5_LARGE]       = "t5_large",
    [CML_ZOO_UNET_DEFAULT]   = "unet_default",
    [CML_ZOO_CONVNEXT_TINY]  = "convnext_tiny",
    [CML_ZOO_CONVNEXT_SMALL] = "convnext_small",
    [CML_ZOO_CONVNEXT_BASE]  = "convnext_base",
    [CML_ZOO_CONVNEXT_LARGE] = "convnext_large",
    [CML_ZOO_INCEPTION_V3]   = "inception_v3",
    [CML_ZOO_RETINANET]      = "retinanet",
    [CML_ZOO_MASK_RCNN]      = "mask_rcnn",
    [CML_ZOO_UNET3D]         = "unet3d",
    [CML_ZOO_RNNT]           = "rnnt",
};

/**
 * Default zoo config: no pretrained weights, default classes, FP32 on CPU.
 * @return (CMLZooConfig)
 */
CMLZooConfig cml_zoo_default_config(void) {
    CMLZooConfig cfg = {.pretrained  = false,
                        .num_classes = 0,
                        .dtype       = DTYPE_FLOAT32,
                        .device      = DEVICE_CPU,
                        .weights_dir = NULL};
    return cfg;
}

/**
 * Return the registry slug for @p model (e.g. "resnet50"), or "unknown" if out of range.
 * @param model (CMLZooModel)
 * @return (const char*)
 */
const char* cml_zoo_model_name(CMLZooModel model) {
    if (model >= CML_ZOO_MODEL_COUNT)
        return "unknown";
    return zoo_model_names[model];
}

/**
 * Return the weights cache directory, $HOME/.cml/weights or one under the temp directory.
 * @return (const char*)
 */
const char* cml_zoo_get_weights_dir(void) {
    if (g_weights_dir[0] == '\0') {
        const char* home = getenv("HOME");
        if (!home || !home[0])
            home = cml_temp_dir();
        snprintf(g_weights_dir, sizeof(g_weights_dir), "%s/.cml/weights", home);
    }
    return g_weights_dir;
}

/**
 * Override the base URL that pretrained weights are downloaded from.
 * @param base_url (const char*)
 * @return (void)
 */
void cml_zoo_set_weights_url(const char* base_url) {
    if (base_url)
        g_weights_base_url = base_url;
}

/**
 * Fetch @p model's weights into @p weights_dir (curl/wget), using the cache if present.
 * @param model (CMLZooModel)
 * @param weights_dir (const char*)
 * @return (const char*)
 */
const char* cml_zoo_download_weights(CMLZooModel model, const char* weights_dir) {
    if (model >= CML_ZOO_MODEL_COUNT)
        return NULL;

    const char* dir = weights_dir ? weights_dir : cml_zoo_get_weights_dir();
    cml_dataset_mkdirs(dir);

    static char path[1024];
    const char* name = cml_zoo_model_name(model);
    if (snprintf(path, sizeof(path), "%s/%s.bin", dir, name) >= (int)sizeof(path))
        return NULL;

    struct stat st;
    if (stat(path, &st) == 0 && st.st_size > 0) {
        LOG_INFO("Weights already cached: %s", path);
        return path;
    }

    char url[1024];
    if (snprintf(url, sizeof(url), "%s/%s.bin", g_weights_base_url, name) >= (int)sizeof(url))
        return NULL;

    LOG_INFO("Downloading weights: %s -> %s", url, path);
    int result = cml_dataset_fetch_url(url, path, 0);

    if (result != 0) {
        LOG_WARNING("Failed to download weights for %s (this is expected for custom models)", name);
        return NULL;
    }

    LOG_INFO("Weights downloaded: %s", path);
    return path;
}

/**
 * Load serialized weights from @p weights_path into @p module; 0 on success, -1 on error.
 * @param module (Module*)
 * @param weights_path (const char*)
 * @return (int)
 */
int cml_zoo_load_weights(Module* module, const char* weights_path) {
    if (!module || !weights_path) {
        LOG_ERROR("Invalid arguments to cml_zoo_load_weights");
        return -1;
    }

    return model_load(module, weights_path);
}

/**
 * Build a 784->256->128->classes MLP for MNIST, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_mlp_mnist(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 10;

    Sequential* model = nn_sequential();
    sequential_add(model, (Module*)nn_linear(784, 256, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(256, 128, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(128, num_classes, cfg.dtype, cfg.device, true));

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_MLP_MNIST, cfg.weights_dir);
        if (path)
            model_load((Module*)model, path);
    }

    LOG_INFO("Created MLP-MNIST: 784->256->128->%d", num_classes);
    return (Module*)model;
}

/**
 * Build a 3072->512->256->classes MLP for CIFAR-10, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_mlp_cifar10(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 10;

    Sequential* model = nn_sequential();
    sequential_add(model, (Module*)nn_linear(3072, 512, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(512, 256, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(256, num_classes, cfg.dtype, cfg.device, true));

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_MLP_CIFAR10, cfg.weights_dir);
        if (path)
            model_load((Module*)model, path);
    }

    LOG_INFO("Created MLP-CIFAR10: 3072->512->256->%d", num_classes);
    return (Module*)model;
}

/**
 * Build a simplified ResNet basic block (two 3x3 conv+BN layers) as a Sequential.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param stride (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_resnet_block(int in_channels, int out_channels, int stride, DType dtype,
                                   DeviceType device) {
    Sequential* block = nn_sequential();

    sequential_add(block, (Module*)nn_conv2d(in_channels, out_channels, 3, stride, 1, 1, false,
                                             dtype, device));
    sequential_add(block,
                   (Module*)nn_batchnorm2d(out_channels, 1e-5f, 0.1f, true, true, dtype, device));
    sequential_add(block, (Module*)nn_relu(false));
    sequential_add(
        block, (Module*)nn_conv2d(out_channels, out_channels, 3, 1, 1, 1, false, dtype, device));
    sequential_add(block,
                   (Module*)nn_batchnorm2d(out_channels, 1e-5f, 0.1f, true, true, dtype, device));

    return (Module*)block;
}

static Module* create_resnet(const int* layers, int num_layers, const CMLZooConfig* cfg_ptr)
    __attribute__((unused));
/**
 * Assemble a generic ResNet from per-stage block counts: stem, residual stages, pool and FC.
 * @param layers (const int*)
 * @param num_layers (int)
 * @param cfg_ptr (const CMLZooConfig*)
 * @return (Module*)
 */
static Module* create_resnet(const int* layers, int num_layers, const CMLZooConfig* cfg_ptr) {
    CMLZooConfig cfg = cfg_ptr ? *cfg_ptr : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Sequential* model = nn_sequential();

    sequential_add(model, (Module*)nn_conv2d(3, 64, 7, 2, 3, 1, false, cfg.dtype, cfg.device));
    sequential_add(model,
                   (Module*)nn_batchnorm2d(64, 1e-5f, 0.1f, true, true, cfg.dtype, cfg.device));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_maxpool2d(3, 2, 1, 1, false));

    int channels[] = {64, 128, 256, 512};
    for (int layer = 0; layer < num_layers && layer < 4; layer++) {
        int in_ch  = (layer == 0) ? 64 : channels[layer - 1];
        int out_ch = channels[layer];

        for (int block = 0; block < layers[layer]; block++) {
            int stride   = (block == 0 && layer > 0) ? 2 : 1;
            int block_in = (block == 0) ? in_ch : out_ch;
            sequential_add(model,
                           create_resnet_block(block_in, out_ch, stride, cfg.dtype, cfg.device));
            sequential_add(model, (Module*)nn_relu(false));
        }
    }

    sequential_add(model, (Module*)nn_avgpool2d(7, 1, 0, false, true));
    sequential_add(model, (Module*)nn_linear(512, num_classes, cfg.dtype, cfg.device, true));

    return (Module*)model;
}

/**
 * Zoo entry for ResNet-18: build via the resnet module, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_resnet18(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Module* model = cml_zoo_resnet18_create(num_classes, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_RESNET18, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for ResNet-34: build via the resnet module, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_resnet34(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Module* model = cml_zoo_resnet34_create(num_classes, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_RESNET34, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for ResNet-50: build via the resnet module, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_resnet50(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Module* model = cml_zoo_resnet50_create(num_classes, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_RESNET50, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Build a VGG network from a layer spec (0 marks a maxpool) plus the standard FC classifier.
 * @param layer_cfg (const int*)
 * @param num_blocks (int)
 * @param cfg_ptr (const CMLZooConfig*)
 * @return (Module*)
 */
static Module* create_vgg(const int* layer_cfg, int num_blocks, const CMLZooConfig* cfg_ptr) {
    CMLZooConfig cfg = cfg_ptr ? *cfg_ptr : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Sequential* model = nn_sequential();

    int in_channels = 3;
    for (int i = 0; i < num_blocks; i++) {
        if (layer_cfg[i] == 0) {
            sequential_add(model, (Module*)nn_maxpool2d(2, 2, 0, 1, false));
        } else {
            sequential_add(model, (Module*)nn_conv2d(in_channels, layer_cfg[i], 3, 1, 1, 1, true,
                                                     cfg.dtype, cfg.device));
            sequential_add(model, (Module*)nn_relu(false));
            in_channels = layer_cfg[i];
        }
    }

    sequential_add(model, (Module*)nn_adaptive_avgpool2d(7, 7));
    sequential_add(model, (Module*)nn_flatten(1, -1));

    sequential_add(model, (Module*)nn_linear(512 * 7 * 7, 4096, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(4096, 4096, cfg.dtype, cfg.device, true));
    sequential_add(model, (Module*)nn_relu(false));
    sequential_add(model, (Module*)nn_linear(4096, num_classes, cfg.dtype, cfg.device, true));

    return (Module*)model;
}

/**
 * Zoo entry for VGG-11, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vgg11(const CMLZooConfig* config) {
    int layer_cfg[] = {64, 0, 128, 0, 256, 256, 0, 512, 512, 0, 512, 512, 0};
    Module* model   = create_vgg(layer_cfg, 13, config);

    if (config && config->pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_VGG11, config->weights_dir);
        if (path)
            model_load(model, path);
    }

    LOG_INFO("Created VGG-11");
    return model;
}

/**
 * Zoo entry for VGG-16, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vgg16(const CMLZooConfig* config) {
    int layer_cfg[] = {64, 64,  0,   128, 128, 0,   256, 256, 256,
                       0,  512, 512, 512, 0,   512, 512, 512, 0};
    Module* model   = create_vgg(layer_cfg, 18, config);

    if (config && config->pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_VGG16, config->weights_dir);
        if (path)
            model_load(model, path);
    }

    LOG_INFO("Created VGG-16");
    return model;
}

/**
 * Shared helper: build a GPT-2 from @p gpt2_cfg and optionally load @p zoo_model weights.
 * @param gpt2_cfg (GPT2Config)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_gpt2_from_config(GPT2Config gpt2_cfg, const CMLZooConfig* config,
                                       CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();

    Module* model = cml_zoo_gpt2_create(&gpt2_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for GPT-2 small.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_gpt2_small(const CMLZooConfig* config) {
    return create_gpt2_from_config(cml_zoo_gpt2_config_small(), config, CML_ZOO_GPT2_SMALL);
}

/**
 * Zoo entry for GPT-2 medium.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_gpt2_medium(const CMLZooConfig* config) {
    return create_gpt2_from_config(cml_zoo_gpt2_config_medium(), config, CML_ZOO_GPT2_MEDIUM);
}

/**
 * Zoo entry for GPT-2 large.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_gpt2_large(const CMLZooConfig* config) {
    return create_gpt2_from_config(cml_zoo_gpt2_config_large(), config, CML_ZOO_GPT2_LARGE);
}

/**
 * Zoo entry for GPT-2 XL.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_gpt2_xl(const CMLZooConfig* config) {
    return create_gpt2_from_config(cml_zoo_gpt2_config_xl(), config, CML_ZOO_GPT2_XL);
}

/**
 * Shared helper: build a BERT from @p bert_cfg and optionally load @p zoo_model weights.
 * @param bert_cfg (BERTConfig)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_bert_from_config(BERTConfig bert_cfg, const CMLZooConfig* config,
                                       CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();

    Module* model = cml_zoo_bert_create(&bert_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for BERT-Tiny.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_bert_tiny(const CMLZooConfig* config) {
    return create_bert_from_config(cml_zoo_bert_config_tiny(), config, CML_ZOO_BERT_TINY);
}

/**
 * Zoo entry for BERT-Mini.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_bert_mini(const CMLZooConfig* config) {
    return create_bert_from_config(cml_zoo_bert_config_mini(), config, CML_ZOO_BERT_MINI);
}

/**
 * Zoo entry for BERT-Small.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_bert_small(const CMLZooConfig* config) {
    return create_bert_from_config(cml_zoo_bert_config_small(), config, CML_ZOO_BERT_SMALL);
}

/**
 * Zoo entry for BERT-Base.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_bert_base(const CMLZooConfig* config) {
    return create_bert_from_config(cml_zoo_bert_config_base(), config, CML_ZOO_BERT_BASE);
}

/**
 * Zoo entry for BERT-Large.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_bert_large(const CMLZooConfig* config) {
    return create_bert_from_config(cml_zoo_bert_config_large(), config, CML_ZOO_BERT_LARGE);
}

/**
 * Shared helper: build a ViT from @p vit_cfg (honoring num_classes override) and load weights.
 * @param vit_cfg (ViTConfig)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_vit_from_config(ViTConfig vit_cfg, const CMLZooConfig* config,
                                      CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    if (cfg.num_classes > 0)
        vit_cfg.num_classes = cfg.num_classes;

    Module* model = cml_zoo_vit_create(&vit_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for ViT-Tiny/16.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vit_tiny(const CMLZooConfig* config) {
    return create_vit_from_config(cml_zoo_vit_config_tiny(), config, CML_ZOO_VIT_TINY);
}

/**
 * Zoo entry for ViT-Small/16.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vit_small(const CMLZooConfig* config) {
    return create_vit_from_config(cml_zoo_vit_config_small(), config, CML_ZOO_VIT_SMALL);
}

/**
 * Zoo entry for ViT-Base/16.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vit_base(const CMLZooConfig* config) {
    return create_vit_from_config(cml_zoo_vit_config_base(), config, CML_ZOO_VIT_BASE);
}

/**
 * Zoo entry for ViT-Large/16.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_vit_large(const CMLZooConfig* config) {
    return create_vit_from_config(cml_zoo_vit_config_large(), config, CML_ZOO_VIT_LARGE);
}

/**
 * Shared helper: build a CLIP from @p clip_cfg and optionally load @p zoo_model weights.
 * @param clip_cfg (CMLCLIPConfig)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_clip_from_config(CMLCLIPConfig clip_cfg, const CMLZooConfig* config,
                                       CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();

    Module* model = cml_zoo_clip_create(&clip_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for CLIP ViT-B/32.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_clip_vit_b32(const CMLZooConfig* config) {
    return create_clip_from_config(cml_zoo_clip_config_vit_b32(), config, CML_ZOO_CLIP_VIT_B32);
}

/**
 * Zoo entry for CLIP ViT-B/16.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_clip_vit_b16(const CMLZooConfig* config) {
    return create_clip_from_config(cml_zoo_clip_config_vit_b16(), config, CML_ZOO_CLIP_VIT_B16);
}

/**
 * Zoo entry for CLIP ViT-L/14.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_clip_vit_l14(const CMLZooConfig* config) {
    return create_clip_from_config(cml_zoo_clip_config_vit_l14(), config, CML_ZOO_CLIP_VIT_L14);
}

/**
 * Shared helper: build a T5 from @p t5_cfg and optionally load @p zoo_model weights.
 * @param t5_cfg (T5Config)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_t5_from_config(T5Config t5_cfg, const CMLZooConfig* config,
                                     CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();

    Module* model = cml_zoo_t5_create(&t5_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for T5-Small.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_t5_small(const CMLZooConfig* config) {
    return create_t5_from_config(cml_zoo_t5_config_small(), config, CML_ZOO_T5_SMALL);
}

/**
 * Zoo entry for T5-Base.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_t5_base(const CMLZooConfig* config) {
    return create_t5_from_config(cml_zoo_t5_config_base(), config, CML_ZOO_T5_BASE);
}

/**
 * Zoo entry for T5-Large.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_t5_large(const CMLZooConfig* config) {
    return create_t5_from_config(cml_zoo_t5_config_large(), config, CML_ZOO_T5_LARGE);
}

/**
 * Zoo entry for the default 2D U-Net, honoring num_classes and optional pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_unet_default(const CMLZooConfig* config) {
    CMLZooConfig cfg       = config ? *config : cml_zoo_default_config();
    CMLUNetConfig unet_cfg = cml_zoo_unet_config_default();
    if (cfg.num_classes > 0)
        unet_cfg.num_classes = cfg.num_classes;

    Module* model = cml_zoo_unet_create(&unet_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_UNET_DEFAULT, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Shared helper: build a ConvNeXt from @p cnx_cfg and optionally load @p zoo_model weights.
 * @param cnx_cfg (ConvNeXtConfig)
 * @param config (const CMLZooConfig*)
 * @param zoo_model (CMLZooModel)
 * @return (Module*)
 */
static Module* create_convnext(ConvNeXtConfig cnx_cfg, const CMLZooConfig* config,
                               CMLZooModel zoo_model) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Module* model = cml_zoo_convnext_create(&cnx_cfg, num_classes, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(zoo_model, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for ConvNeXt-Tiny.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_convnext_tiny(const CMLZooConfig* config) {
    return create_convnext(cml_zoo_convnext_config_tiny(), config, CML_ZOO_CONVNEXT_TINY);
}

/**
 * Zoo entry for ConvNeXt-Small.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_convnext_small(const CMLZooConfig* config) {
    return create_convnext(cml_zoo_convnext_config_small(), config, CML_ZOO_CONVNEXT_SMALL);
}

/**
 * Zoo entry for ConvNeXt-Base.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_convnext_base(const CMLZooConfig* config) {
    return create_convnext(cml_zoo_convnext_config_base(), config, CML_ZOO_CONVNEXT_BASE);
}

/**
 * Zoo entry for ConvNeXt-Large.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_convnext_large(const CMLZooConfig* config) {
    return create_convnext(cml_zoo_convnext_config_large(), config, CML_ZOO_CONVNEXT_LARGE);
}

/**
 * Zoo entry for Inception-v3, honoring num_classes and optional pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_inception_v3(const CMLZooConfig* config) {
    CMLZooConfig cfg = config ? *config : cml_zoo_default_config();
    int num_classes  = cfg.num_classes > 0 ? cfg.num_classes : 1000;

    Module* model = cml_zoo_inception_v3_create(num_classes, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_INCEPTION_V3, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for RetinaNet, honoring num_classes and optional pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_retinanet(const CMLZooConfig* config) {
    CMLZooConfig cfg       = config ? *config : cml_zoo_default_config();
    RetinaNetConfig rt_cfg = cml_zoo_retinanet_default_config();
    if (cfg.num_classes > 0)
        rt_cfg.num_classes = cfg.num_classes;

    Module* model = cml_zoo_retinanet_create(&rt_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_RETINANET, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for Mask R-CNN, honoring num_classes and optional pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_mask_rcnn(const CMLZooConfig* config) {
    CMLZooConfig cfg      = config ? *config : cml_zoo_default_config();
    MaskRCNNConfig mr_cfg = cml_zoo_mask_rcnn_default_config();
    if (cfg.num_classes > 0)
        mr_cfg.num_classes = cfg.num_classes;

    Module* model = cml_zoo_mask_rcnn_create(&mr_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_MASK_RCNN, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for the default 3D U-Net, honoring num_classes and optional pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_unet3d(const CMLZooConfig* config) {
    CMLZooConfig cfg       = config ? *config : cml_zoo_default_config();
    CMLUNet3DConfig u3_cfg = cml_zoo_unet3d_config_default();
    if (cfg.num_classes > 0)
        u3_cfg.num_classes = cfg.num_classes;

    Module* model = cml_zoo_unet3d_create(&u3_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_UNET3D, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Zoo entry for the default RNN-T, optionally loading pretrained weights.
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_rnnt(const CMLZooConfig* config) {
    CMLZooConfig cfg     = config ? *config : cml_zoo_default_config();
    CMLRNNTConfig rt_cfg = cml_zoo_rnnt_config_default();

    Module* model = cml_zoo_rnnt_create(&rt_cfg, cfg.dtype, cfg.device);
    if (!model)
        return NULL;

    if (cfg.pretrained) {
        const char* path = cml_zoo_download_weights(CML_ZOO_RNNT, cfg.weights_dir);
        if (path)
            model_load(model, path);
    }

    return model;
}

/**
 * Dispatch to the appropriate builder for @p model; returns NULL for an unknown id.
 * @param model (CMLZooModel)
 * @param config (const CMLZooConfig*)
 * @return (Module*)
 */
Module* cml_zoo_create(CMLZooModel model, const CMLZooConfig* config) {
    switch (model) {
    case CML_ZOO_MLP_MNIST:
        return cml_zoo_mlp_mnist(config);
    case CML_ZOO_MLP_CIFAR10:
        return cml_zoo_mlp_cifar10(config);
    case CML_ZOO_RESNET18:
        return cml_zoo_resnet18(config);
    case CML_ZOO_RESNET34:
        return cml_zoo_resnet34(config);
    case CML_ZOO_RESNET50:
        return cml_zoo_resnet50(config);
    case CML_ZOO_VGG11:
        return cml_zoo_vgg11(config);
    case CML_ZOO_VGG16:
        return cml_zoo_vgg16(config);
    case CML_ZOO_GPT2_SMALL:
        return cml_zoo_gpt2_small(config);
    case CML_ZOO_GPT2_MEDIUM:
        return cml_zoo_gpt2_medium(config);
    case CML_ZOO_GPT2_LARGE:
        return cml_zoo_gpt2_large(config);
    case CML_ZOO_GPT2_XL:
        return cml_zoo_gpt2_xl(config);
    case CML_ZOO_BERT_TINY:
        return cml_zoo_bert_tiny(config);
    case CML_ZOO_BERT_MINI:
        return cml_zoo_bert_mini(config);
    case CML_ZOO_BERT_SMALL:
        return cml_zoo_bert_small(config);
    case CML_ZOO_BERT_BASE:
        return cml_zoo_bert_base(config);
    case CML_ZOO_BERT_LARGE:
        return cml_zoo_bert_large(config);
    case CML_ZOO_VIT_TINY:
        return cml_zoo_vit_tiny(config);
    case CML_ZOO_VIT_SMALL:
        return cml_zoo_vit_small(config);
    case CML_ZOO_VIT_BASE:
        return cml_zoo_vit_base(config);
    case CML_ZOO_VIT_LARGE:
        return cml_zoo_vit_large(config);
    case CML_ZOO_CLIP_VIT_B32:
        return cml_zoo_clip_vit_b32(config);
    case CML_ZOO_CLIP_VIT_B16:
        return cml_zoo_clip_vit_b16(config);
    case CML_ZOO_CLIP_VIT_L14:
        return cml_zoo_clip_vit_l14(config);
    case CML_ZOO_T5_SMALL:
        return cml_zoo_t5_small(config);
    case CML_ZOO_T5_BASE:
        return cml_zoo_t5_base(config);
    case CML_ZOO_T5_LARGE:
        return cml_zoo_t5_large(config);
    case CML_ZOO_UNET_DEFAULT:
        return cml_zoo_unet_default(config);
    case CML_ZOO_CONVNEXT_TINY:
        return cml_zoo_convnext_tiny(config);
    case CML_ZOO_CONVNEXT_SMALL:
        return cml_zoo_convnext_small(config);
    case CML_ZOO_CONVNEXT_BASE:
        return cml_zoo_convnext_base(config);
    case CML_ZOO_CONVNEXT_LARGE:
        return cml_zoo_convnext_large(config);
    case CML_ZOO_INCEPTION_V3:
        return cml_zoo_inception_v3(config);
    case CML_ZOO_RETINANET:
        return cml_zoo_retinanet(config);
    case CML_ZOO_MASK_RCNN:
        return cml_zoo_mask_rcnn(config);
    case CML_ZOO_UNET3D:
        return cml_zoo_unet3d(config);
    case CML_ZOO_RNNT:
        return cml_zoo_rnnt(config);
    default:
        LOG_ERROR("Unknown zoo model: %d", model);
        return NULL;
    }
}

/**
 * Pre-norm transformer block forward: residual self-attention then residual GELU MLP.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* zoo_prenorm_block_forward(Module* module, Tensor* input) {
    ZooPreNormBlock* block = (ZooPreNormBlock*)module;
    if (!block || !input)
        return NULL;

    Tensor* normed = module_forward((Module*)block->norm1, input);
    if (!normed)
        return NULL;

    Tensor* mask = NULL;
    if (block->causal) {
        int seq = input->shape[input->ndim - 2];
        mask    = nn_causal_mask(seq, seq);
        if (!mask)
            return NULL;
    }

    Tensor* attn_out = multihead_attention_forward(block->attn, normed, normed, normed, mask);
    tensor_free(mask);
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
 * Free a shared pre-norm block's two norms, attention and MLP.
 * @param module (Module*)
 * @return (void)
 */
static void zoo_prenorm_block_free(Module* module) {
    ZooPreNormBlock* block = (ZooPreNormBlock*)module;
    if (!block)
        return;
    if (block->norm1)
        module_free((Module*)block->norm1);
    if (block->attn)
        module_free((Module*)block->attn);
    if (block->norm2)
        module_free((Module*)block->norm2);
    if (block->mlp)
        module_free((Module*)block->mlp);
    cml_free(block);
}

/**
 * QuickGELU forward: x * sigmoid(1.702 * x).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* zoo_quick_gelu_forward(Module* module, Tensor* input) {
    (void)module;
    return uop_quick_gelu(input);
}

/**
 * Free a QuickGELU module.
 * @param module (Module*)
 * @return (void)
 */
static void zoo_quick_gelu_free(Module* module) { cml_free(module); }

/**
 * Build a parameterless QuickGELU activation module (OpenAI CLIP's MLP activation).
 * @return (Module*)
 */
static Module* zoo_quick_gelu(void) {
    Module* m = cml_malloc(sizeof(Module));
    if (!m)
        return NULL;
    if (module_init(m, "QuickGELU", zoo_quick_gelu_forward, zoo_quick_gelu_free) != 0) {
        cml_free(m);
        return NULL;
    }
    return m;
}

/**
 * Build a reusable pre-norm transformer block (LN+MHA+LN+GELU MLP) shared by ViT/CLIP/etc.
 * @param name (const char*)
 * @param dim (int)
 * @param n_head (int)
 * @param mlp_dim (int)
 * @param norm_eps (float)
 * @param quick_gelu (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (ZooPreNormBlock*)
 */
ZooPreNormBlock* zoo_prenorm_block(const char* name, int dim, int n_head, int mlp_dim,
                                   float norm_eps, bool quick_gelu, DType dtype,
                                   DeviceType device) {
    return zoo_prenorm_block_ex(name, dim, n_head, mlp_dim, norm_eps, quick_gelu, true, dtype,
                                device);
}

/**
 * As zoo_prenorm_block; with key_bias false the attention's key projection has no bias.
 * @param name (const char*)
 * @param dim (int)
 * @param n_head (int)
 * @param mlp_dim (int)
 * @param norm_eps (float)
 * @param quick_gelu (bool)
 * @param key_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (ZooPreNormBlock*)
 */
ZooPreNormBlock* zoo_prenorm_block_ex(const char* name, int dim, int n_head, int mlp_dim,
                                      float norm_eps, bool quick_gelu, bool key_bias, DType dtype,
                                      DeviceType device) {
    ZooPreNormBlock* block = cml_malloc(sizeof(ZooPreNormBlock));
    if (!block)
        return NULL;

    if (module_init((Module*)block, name, zoo_prenorm_block_forward, zoo_prenorm_block_free) != 0) {
        cml_free(block);
        return NULL;
    }

    block->causal = false;
    block->norm1  = nn_layernorm(dim, norm_eps, true, dtype, device);
    block->attn   = nn_multihead_attention_ex(dim, n_head, 0.0f, key_bias, dtype, device);
    block->norm2  = nn_layernorm(dim, norm_eps, true, dtype, device);

    block->mlp = nn_sequential();
    sequential_add(block->mlp, (Module*)nn_linear(dim, mlp_dim, dtype, device, true));
    sequential_add(block->mlp, quick_gelu ? zoo_quick_gelu() : (Module*)nn_gelu(false));
    sequential_add(block->mlp, (Module*)nn_linear(mlp_dim, dim, dtype, device, true));

    if (!block->norm1 || !block->attn || !block->norm2 || !block->mlp) {
        module_free((Module*)block);
        return NULL;
    }
    module_adopt((Module*)block, (Module*)block->norm1, "norm1");
    module_adopt((Module*)block, (Module*)block->attn, "attn");
    module_adopt((Module*)block, (Module*)block->norm2, "norm2");
    module_adopt((Module*)block, (Module*)block->mlp, "mlp");

    return block;
}

/**
 * GPT-2-style residual init scale 1/sqrt(2*n_layer) to keep deep stacks from exploding.
 * @param n_layer (int)
 * @return (float)
 */
float zoo_residual_scale(int n_layer) {
    return n_layer > 1 ? 1.0f / sqrtf(2.0f * (float)n_layer) : 1.0f;
}

/**
 * [1, seq] float32 CPU index tensor start..start+seq-1 for position-embedding lookups.
 * @param start (int)
 * @param seq (int)
 * @return (Tensor*)
 */
Tensor* zoo_position_ids(int start, int seq) {
    if (seq <= 0 || start < 0)
        return NULL;
    int shape[2]     = {1, seq};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* ids = tensor_empty(shape, 2, &cfg);
    if (!ids)
        return NULL;
    float* data = (float*)tensor_data_ptr(ids);
    if (!data) {
        tensor_free(ids);
        return NULL;
    }
    for (int i = 0; i < seq; i++)
        data[i] = (float)(start + i);
    ids->is_executed = true;
    return ids;
}

/**
 * Select token 0 along the sequence axis (second-to-last dim) and drop that axis.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* zoo_first_token(Tensor* x) {
    if (!x || x->ndim < 2)
        return NULL;
    Tensor* tok = tensor_narrow(x, x->ndim - 2, 0, 1);
    if (!tok || x->ndim == 2)
        return tok;
    int shape[8];
    if (x->ndim - 1 > 8)
        return NULL;
    for (int d = 0, o = 0; d < x->ndim; d++)
        if (d != x->ndim - 2)
            shape[o++] = x->shape[d];
    return uop_reshape_to(tok, shape, x->ndim - 1);
}

/**
 * Split [B, S, H*D] into attention heads [B, H, S, D].
 * @param x (Tensor*)
 * @param n_head (int)
 * @return (Tensor*)
 */
Tensor* zoo_split_heads(Tensor* x, int n_head) {
    if (!x)
        return NULL;
    int shape[4]     = {x->shape[0], x->shape[1], n_head, x->shape[2] / n_head};
    int perm[4]      = {0, 2, 1, 3};
    PermuteParams pp = {.perm = perm, .num_dims = 4};
    return uop_permute(uop_reshape_to(x, shape, 4), &pp);
}

/**
 * Copy floats into a caller-owned CPU tensor.
 * @param data (const float*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*) - NULL when the first dimension is 0
 */
Tensor* zoo_host_tensor(const float* data, const int* shape, int ndim) {
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return shape[0] > 0 ? tensor_from_data(data, shape, ndim, &tc) : NULL;
}

/**
 * Multiply every element of @p param's tensor by @p scale in place (no-op if scale == 1).
 * @param param (Parameter*)
 * @param scale (float)
 * @return (void)
 */
void zoo_scale_param(Parameter* param, float scale) {
    if (!param || !param->tensor || scale == 1.0f || param->tensor->dtype != DTYPE_FLOAT32)
        return;
    float* w = (float*)tensor_data_ptr(param->tensor);
    if (!w)
        return;
    for (size_t i = 0; i < param->tensor->numel; i++)
        w[i] *= scale;
}

/**
 * FPN top-down merge: project @p c through @p lateral and add the upsampled coarser level.
 * @param lateral (Module*)
 * @param c (Tensor*)
 * @param p_coarser (Tensor*)
 * @return (Tensor*)
 */
static Tensor* zoo_fpn_topdown_add(Module* lateral, Tensor* c, Tensor* p_coarser) {
    Tensor* lat = module_forward(lateral, c);
    if (!lat)
        return NULL;
    int out_size[2] = {lat->shape[2], lat->shape[3]};
    Tensor* up      = f_interpolate(p_coarser, out_size, 2, UPSAMPLE_NEAREST, false);
    if (!up)
        return NULL;
    return uop_add(lat, up);
}

typedef struct {
    Module base;
    Module* stage[5];
} ZooResNetBody;

/**
 * Run the ResNet-50 body and return C5.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* resnet_body_forward(Module* module, Tensor* input) {
    Tensor* c[4];
    return zoo_resnet50_body_features(module, input, c) == 0 ? c[3] : NULL;
}

/**
 * Free the ResNet-50 body stem and stages.
 * @param module (Module*)
 * @return (void)
 */
static void resnet_body_free(Module* module) {
    ZooResNetBody* body = (ZooResNetBody*)module;
    for (int i = 0; i < 5; i++)
        module_free(body->stage[i]);
    cml_free(body);
}

/**
 * ResNet-50 feature body (7x7 stem + maxpool, bottleneck stages 3,4,6,3) without pool/fc.
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* zoo_resnet50_body(DType dtype, DeviceType device) {
    ZooResNetBody* body = cml_calloc(1, sizeof(ZooResNetBody));
    if (!body)
        return NULL;
    if (module_init((Module*)body, "ResNet50Body", resnet_body_forward, resnet_body_free) != 0) {
        cml_free(body);
        return NULL;
    }
    Sequential* stem = nn_sequential();
    body->stage[0]   = (Module*)stem;
    if (stem) {
        sequential_add(stem, (Module*)nn_conv2d(3, 64, 7, 2, 3, 1, false, dtype, device));
        sequential_add(stem, (Module*)nn_batchnorm2d(64, 1e-5f, 0.1f, true, true, dtype, device));
        sequential_add(stem, (Module*)nn_relu(false));
        sequential_add(stem, (Module*)nn_maxpool2d(3, 2, 1, 1, false));
    }
    body->stage[1]       = zoo_bottleneck_stage(3, 64, 64, 256, 1, dtype, device);
    body->stage[2]       = zoo_bottleneck_stage(4, 256, 128, 512, 2, dtype, device);
    body->stage[3]       = zoo_bottleneck_stage(6, 512, 256, 1024, 2, dtype, device);
    body->stage[4]       = zoo_bottleneck_stage(3, 1024, 512, 2048, 2, dtype, device);
    const char* names[5] = {"stem", "layer1", "layer2", "layer3", "layer4"};
    for (int i = 0; i < 5; i++) {
        if (!body->stage[i] || module_adopt((Module*)body, body->stage[i], names[i]) != 0) {
            module_free((Module*)body);
            return NULL;
        }
    }
    return (Module*)body;
}

/**
 * Run a zoo_resnet50_body and write C2..C5 (strides 4, 8, 16, 32) to @p c[0..3].
 * @param body (Module*)
 * @param input (Tensor*)
 * @param c (Tensor**)
 * @return (int)
 */
int zoo_resnet50_body_features(Module* body, Tensor* input, Tensor** c) {
    if (!body || !input || !c)
        return -1;
    ZooResNetBody* b = (ZooResNetBody*)body;
    Tensor* x        = module_forward(b->stage[0], input);
    for (int i = 0; i < 4; i++) {
        x    = x ? module_forward(b->stage[i + 1], x) : NULL;
        c[i] = x;
    }
    return x ? 0 : -1;
}

typedef struct {
    Module base;
    int num_levels;
    Module* inner[ZOO_FPN_MAX_LEVELS];
    Module* layer[ZOO_FPN_MAX_LEVELS];
} ZooFPN;

/**
 * Single-input FPN forward: the coarsest level's lateral and output convs.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* fpn_forward(Module* module, Tensor* input) {
    ZooFPN* fpn = (ZooFPN*)module;
    int top     = fpn->num_levels - 1;
    Tensor* lat = module_forward(fpn->inner[top], input);
    return lat ? module_forward(fpn->layer[top], lat) : NULL;
}

/**
 * Free the FPN lateral and output convolutions.
 * @param module (Module*)
 * @return (void)
 */
static void fpn_free(Module* module) {
    ZooFPN* fpn = (ZooFPN*)module;
    for (int i = 0; i < fpn->num_levels; i++) {
        module_free(fpn->inner[i]);
        module_free(fpn->layer[i]);
    }
    cml_free(fpn);
}

/**
 * Create a feature pyramid with 1x1 lateral and 3x3 output convs per level; NULL on failure.
 * @param in_channels (const int*)
 * @param num_levels (int)
 * @param first_level (int) - number used in the first level's parameter names
 * @param out_channels (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* zoo_fpn_create(const int* in_channels, int num_levels, int first_level, int out_channels,
                       DType dtype, DeviceType device) {
    if (!in_channels || num_levels <= 0 || num_levels > ZOO_FPN_MAX_LEVELS || out_channels <= 0)
        return NULL;
    ZooFPN* fpn = cml_calloc(1, sizeof(ZooFPN));
    if (!fpn)
        return NULL;
    if (module_init((Module*)fpn, "FPN", fpn_forward, fpn_free) != 0) {
        cml_free(fpn);
        return NULL;
    }
    fpn->num_levels = num_levels;
    for (int i = 0; i < num_levels; i++) {
        char inner_name[16], layer_name[16];
        snprintf(inner_name, sizeof(inner_name), "inner%d", first_level + i);
        snprintf(layer_name, sizeof(layer_name), "layer%d", first_level + i);
        fpn->inner[i] =
            (Module*)nn_conv2d(in_channels[i], out_channels, 1, 1, 0, 1, true, dtype, device);
        fpn->layer[i] =
            (Module*)nn_conv2d(out_channels, out_channels, 3, 1, 1, 1, true, dtype, device);
        if (!fpn->inner[i] || !fpn->layer[i] ||
            module_adopt((Module*)fpn, fpn->inner[i], inner_name) != 0 ||
            module_adopt((Module*)fpn, fpn->layer[i], layer_name) != 0) {
            module_free((Module*)fpn);
            return NULL;
        }
    }
    return (Module*)fpn;
}

/**
 * Top-down FPN pass: @p c[0..n-1] (finest first) to smoothed outputs @p p[0..n-1].
 * @param fpn (Module*)
 * @param c (Tensor**)
 * @param p (Tensor**)
 * @return (int)
 */
int zoo_fpn_features(Module* fpn, Tensor** c, Tensor** p) {
    if (!fpn || !c || !p)
        return -1;
    ZooFPN* f = (ZooFPN*)fpn;
    int top   = f->num_levels - 1;
    for (int i = 0; i <= top; i++)
        p[i] = NULL;
    Tensor* merged = module_forward(f->inner[top], c[top]);
    p[top]         = merged ? module_forward(f->layer[top], merged) : NULL;
    for (int i = top - 1; i >= 0 && merged; i--) {
        merged = zoo_fpn_topdown_add(f->inner[i], c[i], merged);
        p[i]   = merged ? module_forward(f->layer[i], merged) : NULL;
    }
    for (int i = 0; i <= top; i++)
        if (!p[i])
            return -1;
    return 0;
}
