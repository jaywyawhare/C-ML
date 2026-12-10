#ifndef CML_AUTOGRAD_LOSS_FUNCTIONS_H
#define CML_AUTOGRAD_LOSS_FUNCTIONS_H

#include "autograd.h"
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

struct Tensor;

struct Tensor* tensor_mse_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_mae_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_bce_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_cross_entropy_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_huber_loss(struct Tensor* input, struct Tensor* target, float delta);

struct Tensor* tensor_kl_div_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_hinge_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_focal_loss(struct Tensor* input, struct Tensor* target, float alpha,
                                 float gamma);

struct Tensor* tensor_dice_loss(struct Tensor* input, struct Tensor* target, float eps);

struct Tensor* tensor_smooth_l1_loss(struct Tensor* input, struct Tensor* target, float beta);

struct Tensor* tensor_sparse_cross_entropy_loss(struct Tensor* input, struct Tensor* target);

struct Tensor* tensor_triplet_margin_loss(struct Tensor* anchor, struct Tensor* positive,
                                          struct Tensor* negative, float margin);

struct Tensor* tensor_cosine_embedding_loss(struct Tensor* x1, struct Tensor* x2,
                                            struct Tensor* target, float margin);

struct Tensor* tensor_nll_loss(struct Tensor* log_probs, struct Tensor* targets);

struct Tensor* tensor_cross_entropy_loss_smooth(struct Tensor* input, struct Tensor* target,
                                                float label_smoothing);
struct Tensor* tensor_sparse_cross_entropy_loss_smooth(struct Tensor* input, struct Tensor* target,
                                                       float label_smoothing);

#ifdef __cplusplus
}
#endif

#endif
