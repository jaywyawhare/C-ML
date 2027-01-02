#ifndef CML_CORE_UOPS_H
#define CML_CORE_UOPS_H

#include "tensor/tensor.h"
#include "core/threefry.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CML_UOP_KIND_UNARY,
    CML_UOP_KIND_BINARY,
    CML_UOP_KIND_TERNARY,
    CML_UOP_KIND_REDUCE,
    CML_UOP_KIND_MOVEMENT,
    CML_UOP_KIND_CREATION,
    CML_UOP_KIND_COMPOSITE,
    CML_UOP_KIND_OTHER,
} CMLUOpKind;

#define CML_UOP_LIST(X)                                                                            \
    X(ADD, "ADD", BINARY, 2)                                                                       \
    X(SUB, "SUB", BINARY, 2)                                                                       \
    X(MUL, "MUL", BINARY, 2)                                                                       \
    X(DIV, "DIV", BINARY, 2)                                                                       \
    X(MAX, "MAX", BINARY, 2)                                                                       \
    X(CMPLT, "CMPLT", BINARY, 2)                                                                   \
    X(NEG, "NEG", UNARY, 1)                                                                        \
    X(EXP, "EXP", UNARY, 1)                                                                        \
    X(LOG, "LOG", UNARY, 1)                                                                        \
    X(SQRT, "SQRT", UNARY, 1)                                                                      \
    X(RECIP, "RECIP", UNARY, 1)                                                                    \
    X(ABS, "ABS", UNARY, 1)                                                                        \
    X(SIN, "SIN", UNARY, 1)                                                                        \
    X(COS, "COS", UNARY, 1)                                                                        \
    X(TAN, "TAN", UNARY, 1)                                                                        \
    X(TANH, "TANH", UNARY, 1)                                                                      \
    X(SIGMOID, "SIGMOID", UNARY, 1)                                                                \
    X(POW, "POW", BINARY, 2)                                                                       \
    X(SUM, "SUM", REDUCE, 1)                                                                       \
    X(MAX_REDUCE, "MAX_REDUCE", REDUCE, 1)                                                         \
    X(MEAN, "MEAN", REDUCE, 1)                                                                     \
    X(RESHAPE, "RESHAPE", MOVEMENT, 1)                                                             \
    X(PERMUTE, "PERMUTE", MOVEMENT, 1)                                                             \
    X(EXPAND, "EXPAND", MOVEMENT, 1)                                                               \
    X(STRIDE, "STRIDE", MOVEMENT, 1)                                                               \
    X(SLICE, "SLICE", MOVEMENT, 1)                                                                 \
    X(SIGN, "SIGN", UNARY, 1)                                                                      \
    X(FLOOR, "FLOOR", UNARY, 1)                                                                    \
    X(CEIL, "CEIL", UNARY, 1)                                                                      \
    X(ROUND, "ROUND", UNARY, 1)                                                                    \
    X(LOG2, "LOG2", UNARY, 1)                                                                      \
    X(EXP2, "EXP2", UNARY, 1)                                                                      \
    X(ASIN, "ASIN", UNARY, 1)                                                                      \
    X(ACOS, "ACOS", UNARY, 1)                                                                      \
    X(ATAN, "ATAN", UNARY, 1)                                                                      \
    X(SQUARE, "SQUARE", UNARY, 1)                                                                  \
    X(RSQRT, "RSQRT", UNARY, 1)                                                                    \
    X(ERF, "ERF", UNARY, 1)                                                                        \
    X(CLAMP, "CLAMP", UNARY, 1)                                                                    \
    X(PROD, "PROD", REDUCE, 1)                                                                     \
    X(ARGMAX, "ARGMAX", REDUCE, 1)                                                                 \
    X(ARGMIN, "ARGMIN", REDUCE, 1)                                                                 \
    X(CUMSUM, "CUMSUM", OTHER, 1)                                                                  \
    X(MATMUL, "MATMUL", COMPOSITE, 2)                                                              \
    X(CONV2D, "CONV2D", COMPOSITE, -1)                                                             \
    X(WHERE, "WHERE", TERNARY, 3)                                                                  \
    X(FILL, "FILL", CREATION, 0)                                                                   \
    X(GATHER, "GATHER", OTHER, 2)                                                                  \
    X(TRIU, "TRIU", OTHER, 1)                                                                      \
    X(TRIL, "TRIL", OTHER, 1)                                                                      \
    X(PAD, "PAD", OTHER, 1)                                                                        \
    X(SORT, "SORT", OTHER, 1)                                                                      \
    X(ARGSORT, "ARGSORT", OTHER, 1)                                                                \
    X(TOPK, "TOPK", OTHER, 1)                                                                      \
    X(CUMPROD, "CUMPROD", OTHER, 1)                                                                \
    X(BITWISE_AND, "BITWISE_AND", BINARY, 2)                                                       \
    X(BITWISE_OR, "BITWISE_OR", BINARY, 2)                                                         \
    X(BITWISE_XOR, "BITWISE_XOR", BINARY, 2)                                                       \
    X(BITWISE_NOT, "BITWISE_NOT", UNARY, 1)                                                        \
    X(NONZERO, "NONZERO", OTHER, 1)                                                                \
    X(MASKED_FILL, "MASKED_FILL", OTHER, 2)                                                        \
    X(LOG10, "LOG10", UNARY, 1)                                                                    \
    X(SINH, "SINH", UNARY, 1)                                                                      \
    X(COSH, "COSH", UNARY, 1)                                                                      \
    X(ASINH, "ASINH", UNARY, 1)                                                                    \
    X(ACOSH, "ACOSH", UNARY, 1)                                                                    \
    X(ATANH, "ATANH", UNARY, 1)                                                                    \
    X(TRUNC, "TRUNC", UNARY, 1)                                                                    \
    X(ISINF, "ISINF", UNARY, 1)                                                                    \
    X(ISNAN, "ISNAN", UNARY, 1)                                                                    \
    X(ISFINITE, "ISFINITE", UNARY, 1)                                                              \
    X(LOGICAL_NOT, "LOGICAL_NOT", UNARY, 1)                                                        \
    X(IDIV, "IDIV", BINARY, 2)                                                                     \
    X(MOD, "MOD", BINARY, 2)                                                                       \
    X(MINIMUM, "MINIMUM", BINARY, 2)                                                               \
    X(COPYSIGN, "COPYSIGN", BINARY, 2)                                                             \
    X(LOGADDEXP, "LOGADDEXP", BINARY, 2)                                                           \
    X(LSHIFT, "LSHIFT", BINARY, 2)                                                                 \
    X(RSHIFT, "RSHIFT", BINARY, 2)                                                                 \
    X(LOGICAL_AND, "LOGICAL_AND", BINARY, 2)                                                       \
    X(LOGICAL_OR, "LOGICAL_OR", BINARY, 2)                                                         \
    X(CMPEQ, "CMPEQ", BINARY, 2)                                                                   \
    X(CMPNE, "CMPNE", BINARY, 2)                                                                   \
    X(CMPLE, "CMPLE", BINARY, 2)                                                                   \
    X(CMPGT, "CMPGT", BINARY, 2)                                                                   \
    X(CMPGE, "CMPGE", BINARY, 2)                                                                   \
    X(MIN_REDUCE, "MIN_REDUCE", REDUCE, 1)                                                         \
    X(VAR, "VAR", REDUCE, 1)                                                                       \
    X(STD, "STD", REDUCE, 1)                                                                       \
    X(ANY, "ANY", REDUCE, 1)                                                                       \
    X(ALL, "ALL", REDUCE, 1)                                                                       \
    X(LOGSUMEXP, "LOGSUMEXP", REDUCE, 1)                                                           \
    X(CUMMAX, "CUMMAX", OTHER, 1)                                                                  \
    X(CUMMIN, "CUMMIN", OTHER, 1)                                                                  \
    X(CAT, "CAT", MOVEMENT, -1)                                                                    \
    X(STACK, "STACK", MOVEMENT, -1)                                                                \
    X(SCATTER, "SCATTER", OTHER, 3)                                                                \
    X(ROLL, "ROLL", OTHER, 1)                                                                      \
    X(FLATTEN, "FLATTEN", MOVEMENT, 1)                                                             \
    X(UNFLATTEN, "UNFLATTEN", MOVEMENT, 1)                                                         \
    X(DIAG, "DIAG", OTHER, 1)                                                                      \
    X(ONE_HOT, "ONE_HOT", OTHER, 1)                                                                \
    X(ERFC, "ERFC", UNARY, 1)                                                                      \
    X(LOGCUMSUMEXP, "LOGCUMSUMEXP", OTHER, 1)                                                      \
    X(LERP, "LERP", TERNARY, 3)                                                                    \
    X(TILE, "TILE", OTHER, 1)                                                                      \
    X(REPEAT_INTERLEAVE, "REPEAT_INTERLEAVE", OTHER, 1)                                            \
    X(TRACE, "TRACE", OTHER, 1)                                                                    \
    X(SHRINK, "SHRINK", MOVEMENT, 1)                                                               \
    X(RELU, "RELU", UNARY, 1)                                                                      \
    X(RELU6, "RELU6", UNARY, 1)                                                                    \
    X(HARD_SIGMOID, "HARD_SIGMOID", UNARY, 1)                                                      \
    X(HARD_TANH, "HARD_TANH", UNARY, 1)                                                            \
    X(CELU, "CELU", UNARY, 1)                                                                      \
    X(QUICK_GELU, "QUICK_GELU", UNARY, 1)                                                          \
    X(SOFTPLUS, "SOFTPLUS", UNARY, 1)                                                              \
    X(SOFTSIGN, "SOFTSIGN", UNARY, 1)                                                              \
    X(LOGSIGMOID, "LOGSIGMOID", UNARY, 1)                                                          \
    X(UNFOLD, "UNFOLD", COMPOSITE, 1)                                                              \
    X(ELU, "ELU", UNARY, 1)                                                                        \
    X(SELU, "SELU", UNARY, 1)                                                                      \
    X(GELU, "GELU", UNARY, 1)                                                                      \
    X(LEAKY_RELU, "LEAKY_RELU", UNARY, 1)                                                          \
    X(MISH, "MISH", UNARY, 1)                                                                      \
    X(SILU, "SILU", UNARY, 1)                                                                      \
    X(HARDSWISH, "HARDSWISH", UNARY, 1)                                                            \
    X(MASKED_SELECT, "MASKED_SELECT", OTHER, 2)                                                    \
    X(SPLIT, "SPLIT", OTHER, 1)                                                                    \
    X(CHUNK, "CHUNK", OTHER, 1)                                                                    \
    X(MESHGRID, "MESHGRID", OTHER, -1)                                                             \
    X(DIAGONAL, "DIAGONAL", OTHER, 1)                                                              \
    X(LINEAR, "LINEAR", COMPOSITE, -1)                                                             \
    X(MAXPOOL2D, "MAXPOOL2D", COMPOSITE, 1)                                                        \
    X(AVGPOOL2D, "AVGPOOL2D", COMPOSITE, 1)                                                        \
    X(CONV3D, "CONV3D", COMPOSITE, -1)                                                             \
    X(CONV_TRANSPOSE2D, "CONV_TRANSPOSE2D", COMPOSITE, -1)                                         \
    X(CONV_TRANSPOSE3D, "CONV_TRANSPOSE3D", COMPOSITE, -1)                                         \
    X(CONST, "CONST", CREATION, 0)                                                                 \
    X(RAND_UNIFORM, "RAND_UNIFORM", CREATION, 0)                                                   \
    X(RAND_NORMAL, "RAND_NORMAL", CREATION, 0)                                                     \
    X(ARANGE_OP, "ARANGE_OP", CREATION, 0)                                                         \
    X(EYE_OP, "EYE_OP", CREATION, 0)                                                               \
    X(RAND_INT, "RAND_INT", CREATION, 0)                                                           \
    X(ALLOC, "ALLOC", CREATION, 0)                                                                 \
    X(SGD_STEP, "SGD_STEP", COMPOSITE, -1)                                                         \
    X(ADAM_STEP, "ADAM_STEP", COMPOSITE, -1)                                                       \
    X(FOLD, "FOLD", COMPOSITE, 1)                                                                  \
    X(SCATTER_ADD, "SCATTER_ADD", OTHER, 2)                                                        \
    X(FUSED_ELEMENTWISE, "FUSED_ELEMENTWISE", COMPOSITE, -1)                                       \
    X(IM2COL, "IM2COL", COMPOSITE, 1)                                                              \
    X(COL2IM, "COL2IM", COMPOSITE, 1)                                                              \
    X(SPMM, "SPMM", COMPOSITE, 5)                                                                  \
    X(FLIP, "FLIP", OTHER, 1)                                                                      \
    X(GRU_CELL, "GRU_CELL", COMPOSITE, 3)                                                          \
    X(GRU_CELL_BWD, "GRU_CELL_BWD", COMPOSITE, 4)                                                  \
    X(LSTM_CELL, "LSTM_CELL", COMPOSITE, 2)                                                        \
    X(LSTM_CELL_BWD, "LSTM_CELL_BWD", COMPOSITE, 3)                                                \
    X(RNN_CELL, "RNN_CELL", COMPOSITE, 2)                                                          \
    X(RNN_CELL_BWD, "RNN_CELL_BWD", COMPOSITE, 2)                                                  \
    X(LAYERNORM, "LAYERNORM", COMPOSITE, -1)                                                       \
    X(LAYERNORM_BWD, "LAYERNORM_BWD", COMPOSITE, -1)                                               \
    X(RMSNORM, "RMSNORM", COMPOSITE, 2)                                                            \
    X(RMSNORM_BWD, "RMSNORM_BWD", COMPOSITE, 3)                                                    \
    X(SOFTMAX, "SOFTMAX", COMPOSITE, 1)                                                            \
    X(SOFTMAX_BWD, "SOFTMAX_BWD", COMPOSITE, 2)                                                    \
    X(LOG_SOFTMAX, "LOG_SOFTMAX", COMPOSITE, 1)                                                    \
    X(LOG_SOFTMAX_BWD, "LOG_SOFTMAX_BWD", COMPOSITE, 2)                                            \
    X(SDPA, "SDPA", COMPOSITE, -1)                                                                 \
    X(CAST, "CAST", OTHER, 1)                                                                      \
    X(CHANNEL_NORM, "CHANNEL_NORM", COMPOSITE, -1)                                                 \
    X(MAX_REDUCE_BWD, "MAX_REDUCE_BWD", COMPOSITE, 3)

#define CML_UOP_ENUM_ENTRY(e, name, kind, arity) UOP_##e,
typedef enum { CML_UOP_LIST(CML_UOP_ENUM_ENTRY) UOP_COUNT } UOpType;
#undef CML_UOP_ENUM_ENTRY

CMLUOpKind uop_kind(UOpType type);
int uop_arity(UOpType type);

typedef struct {
    UOpType type;
    Tensor** inputs;
    int num_inputs;
    Tensor* output;
    void* params;
} UOp;

Tensor* uop_create_and_execute(UOpType type, Tensor** inputs, int num_inputs, void* params);

Tensor* uop_add(Tensor* a, Tensor* b);
Tensor* uop_sub(Tensor* a, Tensor* b);
Tensor* uop_mul(Tensor* a, Tensor* b);
Tensor* uop_div(Tensor* a, Tensor* b);
Tensor* uop_max(Tensor* a, Tensor* b);
Tensor* uop_cmplt(Tensor* a, Tensor* b);
Tensor* uop_neg(Tensor* a);
Tensor* uop_exp(Tensor* a);
Tensor* uop_log(Tensor* a);
Tensor* uop_sqrt(Tensor* a);
Tensor* uop_recip(Tensor* a);
Tensor* uop_abs(Tensor* a);
Tensor* uop_sin(Tensor* a);
Tensor* uop_cos(Tensor* a);
Tensor* uop_tan(Tensor* a);
Tensor* uop_pow(Tensor* a, Tensor* b);

typedef struct {
    int* dims;
    int num_dims;
    bool keepdim;
} ReduceParams;

Tensor* uop_sum(Tensor* a, ReduceParams* params);
Tensor* uop_max_reduce(Tensor* a, ReduceParams* params);
Tensor* uop_mean(Tensor* a, ReduceParams* params);

typedef struct {
    int* new_shape;
    int new_ndim;
} ShapeParams;

typedef ShapeParams ReshapeParams;
typedef ShapeParams ExpandParams;

typedef struct {
    int* perm;
    int num_dims;
} PermuteParams;

typedef struct {
    size_t* new_strides;
    int num_dims;
} StrideParams;

typedef struct {
    int* start;
    int* end;
    int* step;
    int num_dims;
} SliceParams;

Tensor* uop_reshape(Tensor* a, ReshapeParams* params);
Tensor* uop_permute(Tensor* a, PermuteParams* params);
Tensor* uop_expand(Tensor* a, ExpandParams* params);
Tensor* uop_slice(Tensor* a, SliceParams* params);
Tensor* uop_matmul(Tensor* a, Tensor* b);
Tensor* uop_linear(Tensor* input, Tensor* weight, Tensor* bias);

/**
 * GRU cell gates (f32): h_new = (1-z)*n + z*hidden.
 * @param ih (Tensor*) - input projections for r, z and n
 * @param hh (Tensor*) - hidden projections for r, z and n
 * @param hidden (Tensor*) - previous hidden state
 * @return (Tensor*)
 */
Tensor* uop_gru_cell(Tensor* ih, Tensor* hh, Tensor* hidden);
/**
 * Adjoint of uop_gru_cell: packs [dih(3H) | dhh(3H) | dhidden(H)] into [B,7H].
 * @param grad_h (Tensor*)
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @param hidden (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_gru_cell_bwd(Tensor* grad_h, Tensor* ih, Tensor* hh, Tensor* hidden);

/**
 * LSTM cell gates (f32): c_new = f*c_prev + i*g, h_new = o*tanh(c_new).
 * @param gates (Tensor*) - [B, 4H] = (i, f, g, o)
 * @param c_prev (Tensor*) - [B, H]
 * @return (Tensor*) - [B, 2H] = [h_new | c_new]
 */
Tensor* uop_lstm_cell(Tensor* gates, Tensor* c_prev);
/**
 * Gradient of uop_lstm_cell.
 * @param grad_packed (Tensor*) - [B, 2H] = [grad_h_new | grad_c_new]
 * @param gates (Tensor*)
 * @param c_prev (Tensor*)
 * @return (Tensor*) - [B, 5H] = [dgates (4H) | dc_prev (H)]
 */
Tensor* uop_lstm_cell_bwd(Tensor* grad_packed, Tensor* gates, Tensor* c_prev);

/**
 * Fused RNN (tanh) cell: h_new = tanh(ih + hh), all [B,H].
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_rnn_cell(Tensor* ih, Tensor* hh);
/**
 * Adjoint: da = grad_h * (1 - h_new^2) [B,H], the shared grad for ih and hh.
 * @param grad_h (Tensor*)
 * @param h_new (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_rnn_cell_bwd(Tensor* grad_h, Tensor* h_new);

/**
 * LayerNorm over the last axis: (x - mean) / sqrt(var + eps) * gamma + beta.
 * @param x (Tensor*)
 * @param gamma (Tensor*) - NULL for no scale
 * @param beta (Tensor*) - NULL for no offset
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_layernorm(Tensor* x, Tensor* gamma, Tensor* beta, float eps);
/**
 * Gradient of uop_layernorm.
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param gamma (Tensor*) - may be NULL
 * @param eps (float)
 * @return (Tensor*) - flat [rows*D + 2D] = [dx | dgamma | dbeta]
 */
Tensor* uop_layernorm_bwd(Tensor* grad_y, Tensor* x, Tensor* gamma, float eps);

/**
 * RMSNorm over the last axis: x / sqrt(mean(x^2) + eps) * weight.
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_rmsnorm(Tensor* x, Tensor* weight, float eps);
/**
 * Gradient of uop_rmsnorm.
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*) - flat [rows*D + D] = [dx | dweight]
 */
Tensor* uop_rmsnorm_bwd(Tensor* grad_y, Tensor* x, Tensor* weight, float eps);

/**
 * Fused softmax over the last dim (f32).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softmax_lastdim(Tensor* x);
/**
 * Adjoint of uop_softmax_lastdim: dx = y*(grad_y - rowsum(grad_y*y)) [.,D].
 * @param grad_y (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softmax_bwd(Tensor* grad_y, Tensor* y);

/**
 * Fused log-softmax over the last dim (f32): y = x - max - log(sum exp(x-max)).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_log_softmax_lastdim(Tensor* x);
/**
 * Adjoint of uop_log_softmax_lastdim: dx = grad_y - exp(y)*rowsum(grad_y).
 * @param grad_y (Tensor*)
 * @param y (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_log_softmax_bwd(Tensor* grad_y, Tensor* y);

/**
 * Reshape @p a to @p new_shape; NULL-propagating.
 * @param a (Tensor*)
 * @param new_shape (const int*)
 * @param new_ndim (int)
 * @return (Tensor*)
 */
Tensor* uop_reshape_to(Tensor* a, const int* new_shape, int new_ndim);
Tensor* uop_expand_to(Tensor* a, const int* new_shape, int new_ndim);
Tensor* uop_mean_dim(Tensor* a, int dim, bool keepdim);
Tensor* uop_sum_dim(Tensor* a, int dim, bool keepdim);
Tensor* uop_max_reduce_dim(Tensor* a, int dim, bool keepdim);

typedef struct {
    int* kernel_size;
    int* stride;
    int* padding;
    int* dilation;
    int groups;
    bool bias;
    bool use_winograd;
} Conv2DParams;

typedef struct {
    int kernel_size[2];
    int stride[2];
    int padding[2];
    int dilation[2];
    bool ceil_mode;
    bool count_include_pad;
} Pool2DParams;

typedef struct {
    int kernel_size[3];
    int stride[3];
    int padding[3];
    int dilation[3];
    bool use_bias;
} Conv3DParams;

typedef struct {
    int kernel_size[2];
    int stride[2];
    int padding[2];
    int output_padding[2];
    int dilation[2];
    bool use_bias;
    int groups;
} ConvTranspose2DParams;

typedef struct {
    int kernel_size[3];
    int stride[3];
    int padding[3];
    int output_padding[3];
    int dilation[3];
    bool use_bias;
} ConvTranspose3DParams;

typedef struct {
    Tensor* cond;
    Tensor* a;
    Tensor* b;
} WhereParams;

typedef struct {
    float value;
    int* shape;
    int ndim;
    DType dtype;
    DeviceType device;
} FillParams;

typedef struct {
    int dim;
} GatherParams;

typedef struct {
    float min_val;
    float max_val;
} ClampParams;

typedef struct {
    int dim;
} CumsumParams;

typedef struct {
    int diagonal;
} TriParams;

typedef enum { PAD_CONSTANT = 0, PAD_REFLECT, PAD_REPLICATE } PadMode;

typedef struct {
    int* pad_widths;
    int num_dims;
    float value;
    PadMode mode;
} PadParams;

typedef struct {
    int dim;
    bool descending;
} SortParams;

typedef struct {
    int k;
    int dim;
    bool largest;
    bool indices;
} TopkParams;

typedef struct {
    float value;
} MaskedFillParams;

typedef struct {
    void* data;
    size_t data_size;
    DType dtype;
    DeviceType device;
    int* shape;
    int ndim;
} ConstParams;

typedef struct {
    DType dtype;
    DeviceType device;
    CMLRNGState rng;
} RandParams;

typedef struct {
    float start;
    float end;
    float step;
    DType dtype;
    DeviceType device;
} ArangeParams;

typedef struct {
    int n;
    DType dtype;
    DeviceType device;
} EyeParams;

typedef struct {
    int low;
    int high;
    DType dtype;
    DeviceType device;
    CMLRNGState rng;
} RandIntParams;

typedef struct {
    int* shape;
    int ndim;
    DType dtype;
    DeviceType device;
} AllocParams;

typedef struct {
    float lr;
    float momentum;
    float weight_decay;
    float dampening;
    bool nesterov;
} SgdStepParams;

typedef struct {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    int step;
    bool amsgrad;
} AdamStepParams;

/**
 * Lazy - data filled on execution
 * @param shape (int*)
 * @param ndim (int)
 * @param value (float)
 * @return (Tensor*)
 */
Tensor* uop_fill(int* shape, int ndim, float value);
/**
 * Like uop_fill but with explicit dtype and device
 * @param shape (int*)
 * @param ndim (int)
 * @param value (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_fill_ex(int* shape, int ndim, float value, DType dtype, DeviceType device);
/**
 * Constant tensor from existing data (data is copied)
 * @param data (const void*)
 * @param data_size (size_t)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_const(const void* data, size_t data_size, int* shape, int ndim, DType dtype,
                  DeviceType device);
/**
 * Random uniform [0, 1)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_uniform(int* shape, int ndim, DType dtype, DeviceType device);
/**
 * Random normal N(0, 1)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_normal(int* shape, int ndim, DType dtype, DeviceType device);
/**
 * Range tensor: values start, start+step, ... < end
 * @param start (float)
 * @param end (float)
 * @param step (float)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_arange_op(float start, float end, float step, DType dtype, DeviceType device);
/**
 * n×n identity matrix
 * @param n (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_eye_op(int n, DType dtype, DeviceType device);
/**
 * Random integers in [low, high)
 * @param low (int)
 * @param high (int)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_rand_int(int low, int high, int* shape, int ndim, DType dtype, DeviceType device);

/**
 * Lazy uninitialized allocation (shape/dtype deferred to execution)
 * @param shape (int*)
 * @param ndim (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Tensor*)
 */
Tensor* uop_alloc(int* shape, int ndim, DType dtype, DeviceType device);

/**
 * In-graph SGD update: outputs updated param (inputs: param, grad[, momentum_buf])
 * @param param (Tensor*)
 * @param grad (Tensor*)
 * @param momentum_buf (Tensor*)
 * @param p (SgdStepParams*)
 * @return (Tensor*)
 */
Tensor* uop_sgd_step(Tensor* param, Tensor* grad, Tensor* momentum_buf, SgdStepParams* p);

/**
 * Adam update as a graph op.
 * @param param (Tensor*)
 * @param grad (Tensor*)
 * @param exp_avg (Tensor*) - first moment
 * @param exp_avg_sq (Tensor*) - second moment
 * @param max_exp_avg_sq (Tensor*) - running maximum for AMSGrad, else NULL
 * @param p (AdamStepParams*) - copied
 * @return (Tensor*) - updated parameter, NULL on error
 */
Tensor* uop_adam_step(Tensor* param, Tensor* grad, Tensor* exp_avg, Tensor* exp_avg_sq,
                      Tensor* max_exp_avg_sq, AdamStepParams* p);
Tensor* uop_conv2d(Tensor* input, Tensor* weight, Tensor* bias, Conv2DParams* params);
/**
 * Pooled output length of one axis; a ceil_mode window must start inside the padded input.
 * @param in_size (int)
 * @param kernel (int)
 * @param stride (int)
 * @param padding (int)
 * @param dilation (int)
 * @param ceil_mode (bool)
 * @return (int)
 */
static inline int cml_pool_out_dim(int in_size, int kernel, int stride, int padding, int dilation,
                                   bool ceil_mode) {
    int numer = in_size + 2 * padding - dilation * (kernel - 1) - 1;
    if (numer < 0 && !ceil_mode)
        return 0;
    int out = numer / stride + 1;
    if (ceil_mode && (numer % stride) != 0) {
        out++;
        if ((out - 1) * stride >= in_size + padding)
            out--;
    }
    return out;
}

Tensor* uop_maxpool2d(Tensor* input, Pool2DParams* params);
Tensor* uop_avgpool2d(Tensor* input, Pool2DParams* params);
Tensor* uop_conv3d(Tensor* input, Tensor* weight, Tensor* bias, Conv3DParams* params);
Tensor* uop_conv_transpose2d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose2DParams* params);
Tensor* uop_conv_transpose3d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose3DParams* params);
Tensor* uop_where(WhereParams* params);

/**
 * Gather along @p dim with 1D indices; output shape is indices.shape plus input.shape[dim+1:].
 * @param input (Tensor*)
 * @param indices (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_gather(Tensor* input, Tensor* indices, int dim);

Tensor* uop_relu(Tensor* x);
Tensor* uop_sigmoid(Tensor* x);
Tensor* uop_tanh(Tensor* x);
Tensor* uop_gelu(Tensor* x);
Tensor* uop_softmax(Tensor* x, int dim);

/**
 * max(x, alpha * x) = x if x > 0, else alpha * x
 * @param x (Tensor*)
 * @param negative_slope (float)
 * @return (Tensor*)
 */
Tensor* uop_leaky_relu(Tensor* x, float negative_slope);

Tensor* uop_sign(Tensor* a);
Tensor* uop_floor(Tensor* a);
Tensor* uop_ceil(Tensor* a);
Tensor* uop_round(Tensor* a);
Tensor* uop_log2(Tensor* a);
Tensor* uop_exp2(Tensor* a);
Tensor* uop_asin(Tensor* a);
Tensor* uop_acos(Tensor* a);
Tensor* uop_atan(Tensor* a);
Tensor* uop_square(Tensor* a);
Tensor* uop_rsqrt(Tensor* a);
Tensor* uop_erf(Tensor* a);
Tensor* uop_clamp(Tensor* a, float min_val, float max_val);
Tensor* uop_prod(Tensor* a, ReduceParams* params);
Tensor* uop_argmax(Tensor* a, ReduceParams* params);
Tensor* uop_argmin(Tensor* a, ReduceParams* params);
Tensor* uop_cumsum(Tensor* a, int dim);
Tensor* uop_triu(Tensor* a, int diagonal);
Tensor* uop_tril(Tensor* a, int diagonal);
Tensor* uop_pad(Tensor* a, int* pad_widths, int num_dims, float value);
Tensor* uop_sort(Tensor* a, int dim, bool descending);
Tensor* uop_argsort(Tensor* a, int dim, bool descending);
Tensor* uop_topk(Tensor* a, int k, int dim, bool largest, Tensor** indices_out);
Tensor* uop_cumprod(Tensor* a, int dim);
Tensor* uop_bitwise_and(Tensor* a, Tensor* b);
Tensor* uop_bitwise_or(Tensor* a, Tensor* b);
Tensor* uop_bitwise_xor(Tensor* a, Tensor* b);
Tensor* uop_bitwise_not(Tensor* a);

/**
 * Returns indices of non-zero elements as [N, ndim] tensor
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_nonzero(Tensor* a);
Tensor* uop_masked_fill(Tensor* a, Tensor* mask, float value);
Tensor* uop_log10(Tensor* a);
Tensor* uop_sinh(Tensor* a);
Tensor* uop_cosh(Tensor* a);
Tensor* uop_asinh(Tensor* a);
Tensor* uop_acosh(Tensor* a);
Tensor* uop_atanh(Tensor* a);
Tensor* uop_trunc(Tensor* a);
Tensor* uop_isinf(Tensor* a);
Tensor* uop_isnan(Tensor* a);
Tensor* uop_isfinite(Tensor* a);
Tensor* uop_logical_not(Tensor* a);
Tensor* uop_idiv(Tensor* a, Tensor* b);
Tensor* uop_mod(Tensor* a, Tensor* b);
Tensor* uop_minimum(Tensor* a, Tensor* b);
Tensor* uop_copysign(Tensor* a, Tensor* b);

/**
 * log(exp(a) + exp(b)) numerically stable
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_logaddexp(Tensor* a, Tensor* b);
Tensor* uop_lshift(Tensor* a, Tensor* b);
Tensor* uop_rshift(Tensor* a, Tensor* b);
Tensor* uop_logical_and(Tensor* a, Tensor* b);
Tensor* uop_logical_or(Tensor* a, Tensor* b);
Tensor* uop_cmpeq(Tensor* a, Tensor* b);
Tensor* uop_cmpne(Tensor* a, Tensor* b);
Tensor* uop_cmple(Tensor* a, Tensor* b);
Tensor* uop_cmpgt(Tensor* a, Tensor* b);
Tensor* uop_cmpge(Tensor* a, Tensor* b);
Tensor* uop_min_reduce(Tensor* a, ReduceParams* params);
Tensor* uop_var(Tensor* a, ReduceParams* params);
Tensor* uop_std(Tensor* a, ReduceParams* params);
Tensor* uop_any(Tensor* a, ReduceParams* params);
Tensor* uop_all(Tensor* a, ReduceParams* params);

/**
 * log(sum(exp(a))) along dimension(s)
 * @param a (Tensor*)
 * @param params (ReduceParams*)
 * @return (Tensor*)
 */
Tensor* uop_logsumexp(Tensor* a, ReduceParams* params);
Tensor* uop_cummax(Tensor* a, int dim);
Tensor* uop_cummin(Tensor* a, int dim);

typedef struct {
    int dim;
    int num_tensors;
} CatParams;

typedef struct {
    int dim;
    int num_tensors;
} StackParams;

typedef struct {
    int dim;
} ScatterParams;

typedef struct {
    int shift;
    int dim;
} RollParams;

typedef struct {
    int dim;
} FlipParams;

typedef struct {
    DType dtype;
} CastParams;

typedef struct {
    int start_dim;
    int end_dim;
} FlattenParams;

typedef struct {
    int dim;
    int* sizes;
    int num_sizes;
} UnflattenParams;

typedef struct {
    int offset;
    int dim1;
    int dim2;
} DiagParams;

typedef struct {
    int num_classes;
} OneHotParams;

Tensor* uop_cat(Tensor** tensors, int num_tensors, int dim);
Tensor* uop_stack(Tensor** tensors, int num_tensors, int dim);
Tensor* uop_scatter(Tensor* a, int dim, Tensor* index, Tensor* src);
Tensor* uop_roll(Tensor* a, int shift, int dim);
Tensor* uop_flip(Tensor* a, int dim);
Tensor* uop_flatten(Tensor* a, int start_dim, int end_dim);
Tensor* uop_unflatten(Tensor* a, int dim, int* sizes, int num_sizes);

/**
 * For 1D: creates diagonal matrix. For 2D: extracts diagonal.
 * @param a (Tensor*)
 * @param offset (int)
 * @return (Tensor*)
 */
Tensor* uop_diag(Tensor* a, int offset);
Tensor* uop_one_hot(Tensor* a, int num_classes);

/**
 * softmax(Q*K^T / sqrt(d)) * V
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_scaled_dot_product_attention(Tensor* q, Tensor* k, Tensor* v, Tensor* mask);
/**
 * Scaled dot-product attention with an additive bias on the scores.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*) - same shape as the scores, added before mask and softmax
 * @return (Tensor*)
 */
Tensor* uop_scaled_dot_product_attention_bias(Tensor* q, Tensor* k, Tensor* v, Tensor* mask,
                                              Tensor* attn_bias);

typedef struct {
    int* repeats;
    int num_dims;
} TileParams;

typedef struct {
    int repeats;
    int dim;
} RepeatInterleaveParams;

typedef struct {
    int* starts;
    int* ends;
    int num_dims;
} ShrinkParams;

/**
 * Lazy complementary error function erfc(a), evaluated directly (not as 1 - erf(a)).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_erfc(Tensor* a);

/**
 * Lazy elementwise conversion of a to dtype; integer-to-integer conversions are exact.
 * @param a (Tensor*)
 * @param dtype (DType)
 * @return (Tensor*)
 */
Tensor* uop_cast(Tensor* a, DType dtype);

/**
 * a + t*(b-a)
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param t (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_lerp(Tensor* a, Tensor* b, Tensor* t);
Tensor* uop_tile(Tensor* a, int* repeats, int num_dims);
Tensor* uop_repeat_interleave(Tensor* a, int repeats, int dim);
Tensor* uop_trace(Tensor* a);
Tensor* uop_shrink(Tensor* a, int* starts, int* ends, int num_dims);

/**
 * log(cumsum(exp(a))) along dimension
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* uop_logcumsumexp(Tensor* a, int dim);

/**
 * min(max(x, 0), 6)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_relu6(Tensor* x);

/**
 * clamp((x + 3) / 6, 0, 1)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hard_sigmoid(Tensor* x);

/**
 * clamp(x, -1, 1)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hard_tanh(Tensor* x);

/**
 * max(0,x) + min(0, alpha*(exp(x/alpha)-1))
 * @param x (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* uop_celu(Tensor* x, float alpha);

/**
 * x * sigmoid(1.702 * x)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_quick_gelu(Tensor* x);

/**
 * log(1 + exp(x))
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softplus(Tensor* x);

/**
 * x / (1 + |x|)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_softsign(Tensor* x);

/**
 * log(sigmoid(x)) = -softplus(-x)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_logsigmoid(Tensor* x);

typedef struct {
    float eps;
} LayerNormUOpParams;

typedef enum {
    CHANNEL_NORM_MEAN,
    CHANNEL_NORM_VAR,
    CHANNEL_NORM_APPLY,
    CHANNEL_NORM_SUMS,
    CHANNEL_NORM_DX,
} ChannelNormPart;

typedef struct {
    ChannelNormPart part;
    int groups;
    float eps;
} ChannelNormUOpParams;

typedef struct {
    size_t len;
    size_t inner;
} MaxReduceBwdParams;

typedef struct {
    float scale;
    bool has_mask;
    bool has_bias;
    int packed_heads;
} SDPAUOpParams;

/**
 * Whether the float32 convolution kernels cover these operands.
 * @param x (const Tensor*)
 * @param w (const Tensor*)
 * @return (bool)
 */
bool cml_conv_has_f32_kernel(const Tensor* x, const Tensor* w);

/**
 * One pass of batch (groups = 0), group or instance normalization of a float32 [N, C, ...] tensor.
 * @param part (ChannelNormPart) - statistic, output or gradient to compute
 * @param inputs (Tensor**) - [grad,] x[, mean[, var]][, sums][, weight[, bias]], as part reads them
 * @param num_inputs (int)
 * @param groups (int) - channel groups per sample, or 0 for channels pooled over the batch
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_channel_norm(ChannelNormPart part, Tensor** inputs, int num_inputs, int groups,
                         float eps);

/**
 * Gradient of a float32 single-axis maximum, split evenly between tied elements.
 * @param grad (Tensor*) - gradient of the maximum
 * @param x (Tensor*) - reduced tensor
 * @param max (Tensor*) - its maximum
 * @param params (const ReduceParams*)
 * @return (Tensor*) - NULL when the reduction is not over a single axis
 */
Tensor* uop_max_reduce_bwd(Tensor* grad, Tensor* x, Tensor* max, const ReduceParams* params);

/**
 * Fused scaled-dot-product attention over [B,H,S,D] with optional mask and additive bias.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param bias (Tensor*)
 * @param scale (float)
 * @return (Tensor*)
 */
Tensor* uop_sdpa(Tensor* q, Tensor* k, Tensor* v, Tensor* mask, Tensor* bias, float scale);

/**
 * Multi-head attention over projected float32 [B,S,H*D] operands, without splitting the heads out.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param heads (int) - stored as packed_heads, which is 0 for [B,H,S,D] operands
 * @param mask (Tensor*) - broadcasts to [B,H,Sq,Sk]; nonzero entries are masked out
 * @param bias (Tensor*) - broadcasts to [B,H,Sq,Sk]; gets no gradient
 * @return (Tensor*)
 */
Tensor* uop_sdpa_packed(Tensor* q, Tensor* k, Tensor* v, int heads, Tensor* mask, Tensor* bias);

typedef struct {
    int kernel_size;
    int stride;
} UnfoldParams;

typedef struct {
    int kernel_size;
    int stride;
    int output_len;
} FoldParams;

typedef struct {
    int M;
    int K;
} SpMMParams;

typedef struct {
    int dim;
    int dim_size;
} ScatterAddParams;

typedef struct {
    int kh, kw;
    int sh, sw;
    int ph, pw;
    int dh, dw;
} Im2colParams;

typedef struct {
    int kh, kw, sh, sw, ph, pw, dh, dw;
    int C, H, W;
} Col2imParams;

#define FUSED_UNUSED_REF (-1000000)
typedef struct {
    int num_steps;
    UOpType* op;
    int* a;
    int* b;
    int* c;
    float* konst;
    int num_in;
    int64_t** in_map;
} FusedElementwiseParams;

#define MATMUL_ACC_REF (-2000000)

Tensor* uop_unfold(Tensor* a, int kernel_size, int stride);
/**
 * col2im: [..., num_windows, kernel_size] -> [..., output_len] by scatter-add.
 * @param a (Tensor*)
 * @param kernel_size (int)
 * @param stride (int)
 * @param output_len (int)
 * @return (Tensor*)
 */
Tensor* uop_fold(Tensor* a, int kernel_size, int stride, int output_len);
/**
 * Sum src slices into a zero tensor: out[index[i], ..] += src[i, ..] along dim.
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param dim (int)
 * @param dim_size (int) - size of dim in the output
 * @return (Tensor*) - shape of src with dim resized to dim_size
 */
Tensor* uop_scatter_add(Tensor* index, Tensor* src, int dim, int dim_size);
/**
 * Fused 2D im2col / its adjoint col2im (see Im2colParams / Col2imParams).
 * @param x (Tensor*)
 * @param params (Im2colParams*)
 * @return (Tensor*)
 */
Tensor* uop_im2col(Tensor* x, Im2colParams* params);
Tensor* uop_col2im(Tensor* g, Col2imParams* params);
void uop_var_mean(Tensor* a, ReduceParams* params, Tensor** out_var, Tensor** out_mean);
void uop_std_mean(Tensor* a, ReduceParams* params, Tensor** out_std, Tensor** out_mean);

/**
 * x > 0 ? x : alpha*(exp(x)-1)
 * @param x (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* uop_elu(Tensor* x, float alpha);

/**
 * scale * elu(x, alpha), scale=1.0507, alpha=1.6733
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_selu(Tensor* x);

/**
 * x * tanh(softplus(x)) = x * tanh(ln(1+exp(x)))
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_mish(Tensor* x);

/**
 * x * sigmoid(x)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_silu(Tensor* x);

/**
 * x > 3 ? x : x < -3 ? 0 : x*(x+3)/6
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_hardswish(Tensor* x);

/**
 * Returns 1D tensor of elements where mask is true
 * @param a (Tensor*)
 * @param mask (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_masked_select(Tensor* a, Tensor* mask);
Tensor** uop_split(Tensor* a, int split_size, int dim, int* num_splits);
Tensor** uop_chunk(Tensor* a, int chunks, int dim, int* num_chunks);
Tensor** uop_meshgrid(Tensor** tensors, int num_tensors, int* num_outputs);
Tensor* uop_diagonal(Tensor* a, int offset, int dim1, int dim2);
Tensor* uop_pad_reflect(Tensor* a, int* pad_widths, int num_dims);
Tensor* uop_pad_replicate(Tensor* a, int* pad_widths, int num_dims);

#ifdef __cplusplus
}
#endif

#endif
