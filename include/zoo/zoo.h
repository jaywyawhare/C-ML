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
 * Build a pre-norm block named `name` with a GELU (or QuickGELU) MLP of width
 * `mlp_dim` and layer norms at `norm_eps`. Returns NULL on allocation failure.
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
                                   float norm_eps, bool quick_gelu, DType dtype, DeviceType device);

/**
 * Re-export `child`'s parameters on `parent` as "<prefix>.<param>", aliasing the tensors.
 * @param parent (Module*)
 * @param child (Module*)
 * @param prefix (const char*)
 * @return (int)
 */
int zoo_adopt_params(Module* parent, Module* child, const char* prefix);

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

/**
 * One FPN top-down step: the lateral 1x1 conv of this level's backbone feature
 * plus the coarser pyramid level, nearest-upsampled to this level's size.
 * @param lateral (Module*)
 * @param c (Tensor*)
 * @param p_coarser (Tensor*)
 * @return (Tensor*)
 */
Tensor* zoo_fpn_topdown_add(Module* lateral, Tensor* c, Tensor* p_coarser);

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
