#ifndef CML_ZOO_H
#define CML_ZOO_H

#include "nn.h"
#include "nn/layers.h"
#include "tensor/tensor.h"
#include "zoo/resnet.h"
#include "zoo/gpt2.h"
#include "zoo/bert.h"
#include "zoo/vit.h"
#include "zoo/clip.h"
#include "zoo/t5.h"
#include "zoo/unet.h"
#include "zoo/unet3d.h"
#include "zoo/rnnt.h"
#include "zoo/convnext.h"
#include "zoo/inception.h"
#include "zoo/retinanet.h"
#include "zoo/mask_rcnn.h"
#include "zoo/efficientnet.h"
#include "zoo/whisper.h"
#include "zoo/stable_diffusion.h"
#include "zoo/yolov8.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CML_ZOO_MLP_MNIST = 0,
    CML_ZOO_MLP_CIFAR10,
    CML_ZOO_RESNET18,
    CML_ZOO_RESNET34,
    CML_ZOO_RESNET50,
    CML_ZOO_VGG11,
    CML_ZOO_VGG16,
    CML_ZOO_GPT2_SMALL,
    CML_ZOO_GPT2_MEDIUM,
    CML_ZOO_GPT2_LARGE,
    CML_ZOO_GPT2_XL,
    CML_ZOO_BERT_TINY,
    CML_ZOO_BERT_MINI,
    CML_ZOO_BERT_SMALL,
    CML_ZOO_BERT_BASE,
    CML_ZOO_BERT_LARGE,
    CML_ZOO_VIT_TINY,
    CML_ZOO_VIT_SMALL,
    CML_ZOO_VIT_BASE,
    CML_ZOO_VIT_LARGE,
    CML_ZOO_CLIP_VIT_B32,
    CML_ZOO_CLIP_VIT_B16,
    CML_ZOO_CLIP_VIT_L14,
    CML_ZOO_T5_SMALL,
    CML_ZOO_T5_BASE,
    CML_ZOO_T5_LARGE,
    CML_ZOO_UNET_DEFAULT,
    CML_ZOO_CONVNEXT_TINY,
    CML_ZOO_CONVNEXT_SMALL,
    CML_ZOO_CONVNEXT_BASE,
    CML_ZOO_CONVNEXT_LARGE,
    CML_ZOO_INCEPTION_V3,
    CML_ZOO_RETINANET,
    CML_ZOO_MASK_RCNN,
    CML_ZOO_UNET3D,
    CML_ZOO_RNNT,
    CML_ZOO_MODEL_COUNT
} CMLZooModel;

typedef struct {
    bool pretrained;
    int num_classes;
    DType dtype;
    DeviceType device;
    const char* weights_dir;
} CMLZooConfig;

CMLZooConfig cml_zoo_default_config(void);

Module* cml_zoo_mlp_mnist(const CMLZooConfig* config);

Module* cml_zoo_mlp_cifar10(const CMLZooConfig* config);

Module* cml_zoo_resnet18(const CMLZooConfig* config);

Module* cml_zoo_resnet34(const CMLZooConfig* config);

Module* cml_zoo_resnet50(const CMLZooConfig* config);

Module* cml_zoo_vgg11(const CMLZooConfig* config);

Module* cml_zoo_vgg16(const CMLZooConfig* config);

Module* cml_zoo_gpt2_small(const CMLZooConfig* config);

Module* cml_zoo_gpt2_medium(const CMLZooConfig* config);

Module* cml_zoo_gpt2_large(const CMLZooConfig* config);

Module* cml_zoo_gpt2_xl(const CMLZooConfig* config);

Module* cml_zoo_bert_tiny(const CMLZooConfig* config);

Module* cml_zoo_bert_mini(const CMLZooConfig* config);

Module* cml_zoo_bert_small(const CMLZooConfig* config);

Module* cml_zoo_bert_base(const CMLZooConfig* config);

Module* cml_zoo_bert_large(const CMLZooConfig* config);

Module* cml_zoo_vit_tiny(const CMLZooConfig* config);

Module* cml_zoo_vit_small(const CMLZooConfig* config);

Module* cml_zoo_vit_base(const CMLZooConfig* config);

Module* cml_zoo_vit_large(const CMLZooConfig* config);

Module* cml_zoo_clip_vit_b32(const CMLZooConfig* config);

Module* cml_zoo_clip_vit_b16(const CMLZooConfig* config);

Module* cml_zoo_clip_vit_l14(const CMLZooConfig* config);

Module* cml_zoo_t5_small(const CMLZooConfig* config);

Module* cml_zoo_t5_base(const CMLZooConfig* config);

Module* cml_zoo_t5_large(const CMLZooConfig* config);

Module* cml_zoo_unet_default(const CMLZooConfig* config);

Module* cml_zoo_convnext_tiny(const CMLZooConfig* config);

Module* cml_zoo_convnext_small(const CMLZooConfig* config);

Module* cml_zoo_convnext_base(const CMLZooConfig* config);

Module* cml_zoo_convnext_large(const CMLZooConfig* config);

Module* cml_zoo_inception_v3(const CMLZooConfig* config);

Module* cml_zoo_retinanet(const CMLZooConfig* config);

Module* cml_zoo_mask_rcnn(const CMLZooConfig* config);

Module* cml_zoo_unet3d(const CMLZooConfig* config);

Module* cml_zoo_rnnt(const CMLZooConfig* config);

typedef struct {
    Module base;
    LayerNorm* norm1;
    MultiHeadAttention* attn;
    LayerNorm* norm2;
    Sequential* mlp;
    bool causal;
} ZooPreNormBlock;

/**
 * Build a pre-norm transformer block with a GELU MLP.
 * @param name (const char*)
 * @param dim (int)
 * @param n_head (int)
 * @param mlp_dim (int) - hidden width of the MLP
 * @param norm_eps (float) - epsilon of the layer norms
 * @param quick_gelu (bool) - use QuickGELU
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (ZooPreNormBlock*) - NULL on allocation failure
 */
ZooPreNormBlock* zoo_prenorm_block(const char* name, int dim, int n_head, int mlp_dim,
                                   float norm_eps, bool quick_gelu, DType dtype, DeviceType device);

/**
 * As zoo_prenorm_block; with key_bias false the attention's key projection has no bias (Whisper).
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
                                      DeviceType device);

/**
 * Residual self-attention over norm1 then residual MLP over norm2; NULL on failure.
 * @param input (Tensor*)
 * @param norm1 (Module*)
 * @param attn (MultiHeadAttention*)
 * @param norm2 (Module*)
 * @param mlp (Module*)
 * @param causal (bool)
 * @return (Tensor*)
 */
Tensor* zoo_prenorm_residual(Tensor* input, Module* norm1, MultiHeadAttention* attn, Module* norm2,
                             Module* mlp, bool causal);

/**
 * Embed an image as [batch, 1 + num_patches, dim]: class token, then patches, plus positions.
 * @param patch_embed (Conv2d*)
 * @param image (Tensor*)
 * @param num_patches (int)
 * @param dim (int)
 * @param cls_token (const Parameter*)
 * @param pos_embed (const Parameter*)
 * @return (Tensor*)
 */
Tensor* zoo_patch_tokens(Conv2d* patch_embed, Tensor* image, int num_patches, int dim,
                         const Parameter* cls_token, const Parameter* pos_embed);

/**
 * [1, seq] float32 CPU index tensor 0..seq-1 (offset by @p start) for position embeddings.
 * @param start (int)
 * @param seq (int)
 * @return (Tensor*)
 */
Tensor* zoo_position_ids(int start, int seq);

/**
 * Select the first token along the sequence axis: [B, S, D] -> [B, D], [S, D] -> [1, D].
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* zoo_first_token(Tensor* x);

/**
 * Split [B, S, H*D] into attention heads [B, H, S, D].
 * @param x (Tensor*)
 * @param n_head (int)
 * @return (Tensor*)
 */
Tensor* zoo_split_heads(Tensor* x, int n_head);

/**
 * Copy floats into a caller-owned CPU tensor.
 * @param data (const float*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*) - NULL when the first dimension is 0
 */
Tensor* zoo_host_tensor(const float* data, const int* shape, int ndim);

/**
 * Stack of torchvision-style bottleneck residual blocks; the first applies stride/projection.
 * @param num_blocks (int)
 * @param in_channels (int)
 * @param mid_channels (int)
 * @param out_channels (int)
 * @param stride (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* zoo_bottleneck_stage(int num_blocks, int in_channels, int mid_channels, int out_channels,
                             int stride, DType dtype, DeviceType device);

/**
 * GPT-2 residual init scale 1/sqrt(2 * n_layer), or 1.0 for a single layer.
 * @param n_layer (int)
 * @return (float)
 */
float zoo_residual_scale(int n_layer);

/**
 * Multiply `param`'s float data in place by `scale`; a NULL param is a no-op.
 * @param param (Parameter*)
 * @param scale (float)
 * @return (void)
 */
void zoo_scale_param(Parameter* param, float scale);

#define ZOO_FPN_MAX_LEVELS 5

/**
 * ResNet-50 feature body (stem, layer1..layer4) without the pooling/classifier head.
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* zoo_resnet50_body(DType dtype, DeviceType device);

/**
 * Run a zoo_resnet50_body, writing C2..C5 (256/512/1024/2048 channels, strides 4..32) to c[0..3].
 * @param body (Module*)
 * @param input (Tensor*)
 * @param c (Tensor**)
 * @return (int)
 */
int zoo_resnet50_body_features(Module* body, Tensor* input, Tensor** c);

/**
 * torchvision-style FPN: 1x1 laterals "inner<l>" and 3x3 outputs "layer<l>", l = first_level + i.
 * @param in_channels (const int*)
 * @param num_levels (int)
 * @param first_level (int)
 * @param out_channels (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* zoo_fpn_create(const int* in_channels, int num_levels, int first_level, int out_channels,
                       DType dtype, DeviceType device);

/**
 * Top-down FPN pass over c[0..n-1] (finest first), writing the smoothed levels to p[0..n-1].
 * @param fpn (Module*)
 * @param c (Tensor**)
 * @param p (Tensor**)
 * @return (int)
 */
int zoo_fpn_features(Module* fpn, Tensor** c, Tensor** p);

Module* cml_zoo_create(CMLZooModel model, const CMLZooConfig* config);

const char* cml_zoo_model_name(CMLZooModel model);

const char* cml_zoo_download_weights(CMLZooModel model, const char* weights_dir);

int cml_zoo_load_weights(Module* module, const char* weights_path);

void cml_zoo_set_weights_url(const char* base_url);

const char* cml_zoo_get_weights_dir(void);

#ifdef __cplusplus
}
#endif

#endif
