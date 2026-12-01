/*
 * Micro-Operations (UOps) - Minimal set of fundamental operations
 *
 * C-ML provides a minimal set of uops that can be composed to build
 * complex operations.
 *
 * Philosophy:
 * - Minimal set of fundamental operations
 * - High-level layers built from uops
 * - IR generation for different accelerators
 * - Direct uops access for researchers
 */

#ifndef CML_CORE_UOPS_H
#define CML_CORE_UOPS_H

#include "tensor/tensor.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    // Elementwise Binary Ops
    UOP_ADD = 0, // a + b
    UOP_SUB,     // a - b
    UOP_MUL,     // a * b
    UOP_DIV,     // a / b
    UOP_MAX,     // max(a, b)
    UOP_CMPLT,   // a < b (returns 0 or 1)

    // Elementwise Unary Ops
    UOP_NEG,     // -a
    UOP_EXP,     // exp(a)
    UOP_LOG,     // log(a)
    UOP_SQRT,    // sqrt(a)
    UOP_RECIP,   // 1 / a
    UOP_ABS,     // |a|
    UOP_SIN,     // sin(a)
    UOP_COS,     // cos(a)
    UOP_TAN,     // tan(a)
    UOP_TANH,    // tanh(a)
    UOP_SIGMOID, // sigmoid(a)
    UOP_POW,     // a ^ b

    // Reduction Ops
    UOP_SUM,        // sum along dimension(s)
    UOP_MAX_REDUCE, // max along dimension(s)
    UOP_MEAN,       // mean along dimension(s)

    // Movement Ops (views, no data copy)
    UOP_RESHAPE, // reshape (view)
    UOP_PERMUTE, // permute dimensions (view)
    UOP_EXPAND,  // broadcast to shape (view)
    UOP_STRIDE,  // change stride (view)
    UOP_SLICE,   // slice tensor (view)

    // Additional Unary Ops
    UOP_SIGN,   // sign(a): -1, 0, or 1
    UOP_FLOOR,  // floor(a)
    UOP_CEIL,   // ceil(a)
    UOP_ROUND,  // round(a)
    UOP_LOG2,   // log2(a)
    UOP_EXP2,   // 2^a
    UOP_ASIN,   // asin(a)
    UOP_ACOS,   // acos(a)
    UOP_ATAN,   // atan(a)
    UOP_SQUARE, // a * a
    UOP_RSQRT,  // 1 / sqrt(a)
    UOP_ERF,    // erf(a)
    UOP_CLAMP,  // clamp(a, min, max)

    // Additional Reduction Ops
    UOP_PROD,   // product along dimension(s)
    UOP_ARGMAX, // argmax along dimension
    UOP_ARGMIN, // argmin along dimension
    UOP_CUMSUM, // cumulative sum along dimension

    // Special Ops
    UOP_MATMUL, // matrix multiplication
    UOP_CONV2D, // 2D convolution
    UOP_WHERE,  // conditional: where(cond, a, b)
    UOP_FILL,   // fill tensor with constant value
    UOP_GATHER, // gather elements by index: out[i] = input[i, indices[i]]
    UOP_TRIU,   // upper triangular
    UOP_TRIL,   // lower triangular
    UOP_PAD,    // pad tensor

    // Sorting Ops
    UOP_SORT,    // sort along dimension
    UOP_ARGSORT, // indices that would sort
    UOP_TOPK,    // top-k elements along dimension

    // Cumulative Ops
    UOP_CUMPROD, // cumulative product along dimension

    // Bitwise Ops
    UOP_BITWISE_AND,
    UOP_BITWISE_OR,
    UOP_BITWISE_XOR,
    UOP_BITWISE_NOT,

    // Masking Ops
    UOP_NONZERO,     // indices of non-zero elements
    UOP_MASKED_FILL, // fill where mask is true

    // Additional Unary Ops
    UOP_LOG10,       // log10(a)
    UOP_SINH,        // sinh(a)
    UOP_COSH,        // cosh(a)
    UOP_ASINH,       // asinh(a)
    UOP_ACOSH,       // acosh(a)
    UOP_ATANH,       // atanh(a)
    UOP_TRUNC,       // truncate to integer
    UOP_ISINF,       // test for infinity (returns 0 or 1)
    UOP_ISNAN,       // test for NaN (returns 0 or 1)
    UOP_ISFINITE,    // test for finite (returns 0 or 1)
    UOP_LOGICAL_NOT, // logical NOT (returns 0 or 1)

    // Additional Binary Ops
    UOP_IDIV, // integer division: floor(a / b)
    /* NOTE: fmod semantics (sign follows the dividend), pinned by an explicit
     * expectation table in tests/test_numerical_ops.c. This does NOT pair with
     * UOP_IDIV's floor division: a == b*idiv(a,b) + mod(a,b) fails whenever the
     * operand signs differ (e.g. a=-7, b=2 gives -4 and -1, reconstructing -9).
     * numpy resolves this by pairing floor_divide with remainder and keeping
     * fmod separate; this op set has only one of each, so the two conventions
     * are mixed. Changing either is a user-visible semantic decision. */
    UOP_MOD,         // modulo: a % b (fmodf)
    UOP_MINIMUM,     // min(a, b)
    UOP_COPYSIGN,    // copysign(a, b)
    UOP_LOGADDEXP,   // log(exp(a) + exp(b))
    UOP_LSHIFT,      // a << b (left bit shift)
    UOP_RSHIFT,      // a >> b (right bit shift)
    UOP_LOGICAL_AND, // a && b (returns 0 or 1)
    UOP_LOGICAL_OR,  // a || b (returns 0 or 1)

    // Comparison Ops
    UOP_CMPEQ, // a == b (returns 0 or 1)
    UOP_CMPNE, // a != b (returns 0 or 1)
    UOP_CMPLE, // a <= b (returns 0 or 1)
    UOP_CMPGT, // a > b (returns 0 or 1)
    UOP_CMPGE, // a >= b (returns 0 or 1)

    // Additional Reduction Ops
    UOP_MIN_REDUCE, // min along dimension(s)
    UOP_VAR,        // variance along dimension(s)
    UOP_STD,        // standard deviation along dimension(s)
    UOP_ANY,        // logical OR reduce along dimension(s)
    UOP_ALL,        // logical AND reduce along dimension(s)
    UOP_LOGSUMEXP,  // log(sum(exp(a))) along dimension(s)
    UOP_CUMMAX,     // cumulative max along dimension
    UOP_CUMMIN,     // cumulative min along dimension

    // Movement/Shape Ops
    UOP_CAT,       // concatenate tensors along dimension
    UOP_STACK,     // stack tensors along new dimension
    UOP_SCATTER,   // scatter elements by index
    UOP_ROLL,      // circular shift along dimension
    UOP_FLATTEN,   // collapse dimensions into one
    UOP_UNFLATTEN, // expand a dimension into multiple
    UOP_DIAG,      // create/extract diagonal
    UOP_ONE_HOT,   // one-hot encoding

    // Additional Unary Ops
    UOP_ERFC,         // complementary error function erfc(a)
    UOP_LOGCUMSUMEXP, // log(cumsum(exp(a))) along dimension

    // Additional Binary Ops
    UOP_LERP, // linear interpolation: a + t*(b-a)

    // Additional Movement/Shape Ops
    UOP_TILE,              // repeat tensor along dimensions
    UOP_REPEAT_INTERLEAVE, // repeat elements along dimension
    UOP_TRACE,             // sum of diagonal elements
    UOP_SHRINK,            // shrink tensor (slice with start/end per dim)

    // Activation Ops
    UOP_RELU,         // max(x, 0)
    UOP_RELU6,        // min(max(x, 0), 6)
    UOP_HARD_SIGMOID, // clamp((x + 3) / 6, 0, 1)
    UOP_HARD_TANH,    // clamp(x, -1, 1)
    UOP_CELU,         // max(0,x) + min(0, alpha*(exp(x/alpha)-1))
    UOP_QUICK_GELU,   // x * sigmoid(1.702 * x)
    UOP_SOFTPLUS,     // log(1 + exp(x))
    UOP_SOFTSIGN,     // x / (1 + |x|)
    UOP_LOGSIGMOID,   // log(sigmoid(x))

    // Additional Ops
    UOP_UNFOLD, // sliding window extraction (im2col-like)

    // Additional Activation Ops
    UOP_ELU,        // x > 0 ? x : alpha*(exp(x)-1)
    UOP_SELU,       // scale*(x > 0 ? x : alpha*(exp(x)-1))
    UOP_GELU,       // x * Phi(x) (Gaussian Error Linear Unit)
    UOP_LEAKY_RELU, // x > 0 ? x : alpha*x
    UOP_MISH,       // x * tanh(softplus(x))
    UOP_SILU,       // x * sigmoid(x) (swish)
    UOP_HARDSWISH,  // x > 3 ? x : x < -3 ? 0 : x*(x+3)/6

    // Masking/Selection Ops
    UOP_MASKED_SELECT, // select elements where mask is true

    // Movement/Shape Ops
    UOP_SPLIT,    // split tensor into chunks along dim
    UOP_CHUNK,    // split tensor into N chunks along dim
    UOP_MESHGRID, // create coordinate matrices from vectors
    UOP_DIAGONAL, // extract diagonal with offset, dim1, dim2

    // Fused Ops
    UOP_LINEAR,           // fused linear: output = input @ weight^T + bias
    UOP_MAXPOOL2D,        // 2D max pooling
    UOP_AVGPOOL2D,        // 2D average pooling
    UOP_CONV3D,           // 3D convolution
    UOP_CONV_TRANSPOSE2D, // 2D transposed convolution
    UOP_CONV_TRANSPOSE3D, // 3D transposed convolution

    // Lazy creation ops (zero-input; all computation deferred to realization)
    UOP_CONST,        // constant tensor from a data array (ConstParams)
    UOP_RAND_UNIFORM, // random uniform [0, 1)  (RandParams)
    UOP_RAND_NORMAL,  // random normal  N(0,1)  (RandParams)
    UOP_ARANGE_OP,    // range tensor start:step:end  (ArangeParams)
    UOP_EYE_OP,       // n×n identity matrix  (EyeParams)
    UOP_RAND_INT,     // random integers [low, high)  (RandIntParams)

    // Lazy allocation op (zero-input; allocates uninitialized buffer at execution)
    UOP_ALLOC, // allocate buffer, shape/dtype from params (AllocParams)

    // In-graph optimizer steps (inputs: param, grad[, moment states...])
    UOP_SGD_STEP,  // SGD / SGD-momentum in-place update  (SgdStepParams)
    UOP_ADAM_STEP, // Adam in-place update                (AdamStepParams)

    UOP_FOLD,              // col2im: adjoint of UNFOLD (scatter-add windows) (FoldParams)
    UOP_SCATTER_ADD,       // index_add: adjoint of GATHER (scatter-ADD rows)  (ScatterAddParams)
    UOP_FUSED_ELEMENTWISE, // one fused kernel for an elementwise chain (FusedElementwiseParams)

    UOP_IM2COL, // fused 2D im2col: [N,C,H,W] -> [N*OH*OW, C*kh*kw] (Im2colParams)
    UOP_COL2IM, // adjoint of IM2COL: scatter-add cols back to [N,C,H,W] (Col2imParams)

    /* Sparse COO @ dense matmul (built by sparse_matmul). Inputs:
     * {indices [nnz,2] int32, values [nnz], dense B [K,N], rows [nnz] int32,
     *  cols [nnz] int32}. Rows/cols are the split coordinate columns, kept as
     * eager tensors so the VJP can gather/scatter with the primitive uops. */
    UOP_SPMM, // C = A_coo @ B  (SpMMParams)

    UOP_FLIP, // reverse along dimension (FlipParams) - appended here to
              // keep existing UOp enum values stable

    /* Fused GRU cell gate math. GRU_CELL: inputs {ih [B,3H], hh [B,3H],
     * hidden [B,H]} -> h_new [B,H] in one kernel. GRU_CELL_BWD: inputs
     * {grad_h_new [B,H], ih, hh, hidden} -> packed grads [B,7H] =
     * [dih(3H) | dhh(3H) | dhidden(H)]. Appended to keep enum values stable. */
    UOP_GRU_CELL,
    UOP_GRU_CELL_BWD,

    /* Fused LSTM cell gate math. LSTM_CELL: inputs {gates [B,4H], c_prev [B,H]}
     * -> packed [B,2H] = [h_new | c_new]. LSTM_CELL_BWD: inputs {grad_packed
     * [B,2H], gates, c_prev} -> packed grads [B,5H] = [dgates(4H) | dc_prev(H)]. */
    UOP_LSTM_CELL,
    UOP_LSTM_CELL_BWD,

    /* Fused RNN (tanh) cell. RNN_CELL: inputs {ih [B,H], hh [B,H]} ->
     * h_new = tanh(ih+hh) [B,H]. RNN_CELL_BWD: inputs {grad_h [B,H], h_new
     * [B,H]} -> da = grad_h*(1-h_new^2) [B,H] (same grad for ih and hh). */
    UOP_RNN_CELL,
    UOP_RNN_CELL_BWD,

    /* Fused LayerNorm over the last dim. LAYERNORM: inputs {x [.,D], gamma [D]
     * (optional), beta [D] (optional)} -> y [.,D]. LAYERNORM_BWD: inputs {grad_y,
     * x, gamma(optional)} -> packed [dx (rows*D) | dgamma (D) | dbeta (D)]. */
    UOP_LAYERNORM,
    UOP_LAYERNORM_BWD,

    /* Fused RMSNorm over the last dim. RMSNORM: inputs {x [.,D], weight [D]} ->
     * y = x * rsqrt(mean(x^2) + eps) * weight [.,D]. RMSNORM_BWD: inputs {grad_y,
     * x, weight} -> packed [dx (rows*D) | dweight (D)]. */
    UOP_RMSNORM,
    UOP_RMSNORM_BWD,

    /* Fused softmax over the last dim. SOFTMAX: x [.,D] -> y [.,D].
     * SOFTMAX_BWD: {grad_y, y} -> dx = y*(grad_y - rowsum(grad_y*y)) [.,D]. */
    UOP_SOFTMAX,
    UOP_SOFTMAX_BWD,

    /* Fused log-softmax over the last dim. LOG_SOFTMAX: x [.,D] -> y [.,D]
     * (y = x - max - log(sum exp(x-max))). LOG_SOFTMAX_BWD: {grad_y, y} ->
     * dx = grad_y - exp(y)*rowsum(grad_y). */
    UOP_LOG_SOFTMAX,
    UOP_LOG_SOFTMAX_BWD,

    /* Fused scaled-dot-product attention (flash-style tiled online softmax).
     * SDPA: inputs {q [B,H,Sq,D], k,v [B,H,Sk,D], mask?, bias?} -> O [B,H,Sq,D],
     * O = softmax(scale*q@k^T [+bias] [masked]) @ v, computed without
     * materializing the [.,Sq,Sk] scores. Backward is the primitive attention
     * VJP (see autodiff.c), so no dedicated SDPA_BWD executor is needed. */
    UOP_SDPA,

    UOP_COUNT // Total count
} UOpType;

typedef struct {
    UOpType type;
    Tensor** inputs;
    int num_inputs;
    Tensor* output;
    void* params; // Operation-specific parameters
} UOp;

int uop_execute(UOp* uop);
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
    int* dims;    // Dimensions to reduce (NULL = all)
    int num_dims; // Number of dimensions
    bool keepdim; // Keep reduced dimensions
} ReduceParams;

Tensor* uop_sum(Tensor* a, ReduceParams* params);
Tensor* uop_max_reduce(Tensor* a, ReduceParams* params);
Tensor* uop_mean(Tensor* a, ReduceParams* params);

/* Reshape and expand carry the same payload; one struct under two names keeps
 * both call-site spellings working and lets them share a builder. */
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
Tensor* uop_stride(Tensor* a, StrideParams* params);
Tensor* uop_slice(Tensor* a, SliceParams* params);
Tensor* uop_matmul(Tensor* a, Tensor* b);
Tensor* uop_linear(Tensor* input, Tensor* weight, Tensor* bias);

/**
 * Fused GRU cell gate math (f32). h_new = (1-z)*n + z*hidden with
 * r=sigmoid(ih_r+hh_r), z=sigmoid(ih_z+hh_z), n=tanh(ih_n+r*hh_n).
 * @param ih (Tensor*)
 * @param hh (Tensor*)
 * @param hidden (Tensor*)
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
 * Fused LSTM cell gate math (f32). gates [B,4H] = (i,f,g,o); c_new = f*c_prev +
 * i*g, h_new = o*tanh(c_new). Returns packed [B,2H] = [h_new | c_new].
 * @param gates (Tensor*)
 * @param c_prev (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_lstm_cell(Tensor* gates, Tensor* c_prev);
/**
 * Adjoint of uop_lstm_cell: packs [dgates(4H) | dc_prev(H)] into [B,5H].
 * grad_packed is [B,2H] = [grad_h_new | grad_c_new].
 * @param grad_packed (Tensor*)
 * @param gates (Tensor*)
 * @param c_prev (Tensor*)
 * @return (Tensor*)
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
 * Fused LayerNorm over the last dim (f32). gamma/beta may be NULL (no affine).
 * y = (x - mean) / sqrt(var + eps) * gamma + beta.
 * @param x (Tensor*)
 * @param gamma (Tensor*)
 * @param beta (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_layernorm(Tensor* x, Tensor* gamma, Tensor* beta, float eps);
/**
 * Adjoint of uop_layernorm: packs [dx (rows*D) | dgamma (D) | dbeta (D)] into a
 * flat [rows*D + 2D] buffer. gamma may be NULL.
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param gamma (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_layernorm_bwd(Tensor* grad_y, Tensor* x, Tensor* gamma, float eps);

/**
 * Fused RMSNorm over the last dim: y = x * rsqrt(mean(x^2) + eps) * weight.
 * Computes in f32; half inputs/outputs are cast at the boundary.
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
 */
Tensor* uop_rmsnorm(Tensor* x, Tensor* weight, float eps);
/**
 * Adjoint of uop_rmsnorm: packs [dx (rows*D) | dweight (D)] into a flat
 * [rows*D + D] buffer.
 * @param grad_y (Tensor*)
 * @param x (Tensor*)
 * @param weight (Tensor*)
 * @param eps (float)
 * @return (Tensor*)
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
 * Shorthands for the shape/reduce ops whose params struct is otherwise rebuilt
 * by hand at every call site. Each is a NULL-propagating pass-through, so a
 * chain of them only needs one check at the end.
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
    bool use_winograd; /* set by uop_conv2d when Winograd is applicable */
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
    float value;       // Value to fill
    int* shape;        // Output shape
    int ndim;          // Number of dimensions
    DType dtype;       // Output dtype  (0 = DTYPE_FLOAT32)
    DeviceType device; // Output device (0 = DEVICE_CPU)
} FillParams;

typedef struct {
    int dim; // Dimension to gather along (-1 for last dim)
} GatherParams;

typedef struct {
    float min_val;
    float max_val;
} ClampParams;

typedef struct {
    int dim; // Dimension for cumulative op
} CumsumParams;

typedef struct {
    int diagonal; // Offset from main diagonal (0 = main, positive = above, negative = below)
} TriParams;

typedef enum {
    PAD_CONSTANT = 0, // Fill with constant value
    PAD_REFLECT,      // Reflect at boundary (e.g. [a,b,c,d] -> [c,b,a,b,c,d,c,b])
    PAD_REPLICATE     // Replicate edge values (e.g. [a,b,c,d] -> [a,a,a,b,c,d,d,d])
} PadMode;

typedef struct {
    int* pad_widths; // [before_0, after_0, before_1, after_1, ...]
    int num_dims;
    float value;  // Pad value (usually 0)
    PadMode mode; // Padding mode (default: PAD_CONSTANT)
} PadParams;

typedef struct {
    int dim;
    bool descending;
} SortParams;

typedef struct {
    int k;
    int dim;
    bool largest;
} TopkParams;

typedef struct {
    float value;
} MaskedFillParams;

/* Parameters for lazy creation ops */
typedef struct {
    void* data;       // Copied constant data (heap-owned by the node)
    size_t data_size; // Size in bytes
    DType dtype;
    DeviceType device;
    int* shape;
    int ndim;
} ConstParams;

typedef struct {
    DType dtype;
    DeviceType device;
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
} RandIntParams;

typedef struct {
    int* shape;
    int ndim;
    DType dtype;
    DeviceType device;
} AllocParams;

typedef struct {
    float lr;
    float momentum; /* 0 = plain SGD */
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
    int step; /* current step count (for bias correction) */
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
 * In-graph Adam update: outputs updated param (inputs: param, grad, exp_avg,
 * exp_avg_sq[, max_exp_avg_sq for amsgrad])
 * @param param (Tensor*)
 * @param grad (Tensor*)
 * @param exp_avg (Tensor*)
 * @param exp_avg_sq (Tensor*)
 * @param max_exp_avg_sq (Tensor*)
 * @param p (AdamStepParams*)
 * @return (Tensor*)
 */
Tensor* uop_adam_step(Tensor* param, Tensor* grad, Tensor* exp_avg, Tensor* exp_avg_sq,
                      Tensor* max_exp_avg_sq, AdamStepParams* p);
Tensor* uop_conv2d(Tensor* input, Tensor* weight, Tensor* bias, Conv2DParams* params);
Tensor* uop_maxpool2d(Tensor* input, Pool2DParams* params);
Tensor* uop_avgpool2d(Tensor* input, Pool2DParams* params);
Tensor* uop_conv3d(Tensor* input, Tensor* weight, Tensor* bias, Conv3DParams* params);
Tensor* uop_conv_transpose2d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose2DParams* params);
Tensor* uop_conv_transpose3d(Tensor* input, Tensor* weight, Tensor* bias,
                             ConvTranspose3DParams* params);
Tensor* uop_where(WhereParams* params);

/**
 * indices must be 1D. Output shape is indices.shape plus input.shape[dim+1:].
 * For 2D input [N, C], indices [N], dim=1: out[i] = input[i, indices[i]] (shape [N]).
 * For 2D input [V, D], indices [N], dim=0: embedding rows (shape [N, D]).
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
    int dim;         // Dimension to concatenate along
    int num_tensors; // Number of input tensors
} CatParams;

typedef struct {
    int dim;         // Dimension to stack along
    int num_tensors; // Number of input tensors
} StackParams;

typedef struct {
    int dim; // Dimension to scatter along
} ScatterParams;

typedef struct {
    int shift; // Number of positions to roll
    int dim;   // Dimension to roll along
} RollParams;

typedef struct {
    int dim; // Dimension to reverse along
} FlipParams;

typedef struct {
    int start_dim; // First dimension to flatten
    int end_dim;   // Last dimension to flatten
} FlattenParams;

typedef struct {
    int dim;       // Dimension to unflatten
    int* sizes;    // New sizes for the unflattened dimension
    int num_sizes; // Number of new sizes
} UnflattenParams;

typedef struct {
    int offset; // Diagonal offset (0=main, positive=above, negative=below)
    int dim1;   // First axis of the plane the diagonal is taken from
    int dim2;   // Second axis; dropped from the output, dim1's slot holds the diagonal
} DiagParams;

typedef struct {
    int num_classes; // Number of classes (-1 = auto from max value)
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
 * SDPA with an additive attention bias (e.g. T5 relative position bias) added
 * to the scaled logits before masking/softmax; bias shape must match scores.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param attn_bias (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_scaled_dot_product_attention_bias(Tensor* q, Tensor* k, Tensor* v, Tensor* mask,
                                              Tensor* attn_bias);

typedef struct {
    int* repeats; // Number of repeats per dimension
    int num_dims; // Number of dimensions
} TileParams;

typedef struct {
    int repeats; // Number of times to repeat each element
    int dim;     // Dimension along which to repeat
} RepeatInterleaveParams;

typedef struct {
    int* starts; // Start index per dimension
    int* ends;   // End index per dimension
    int num_dims;
} ShrinkParams;

/**
 * erfc(a) = 1 - erf(a)
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* uop_erfc(Tensor* a);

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

/* Epsilon for the fused normalization ops (UOP_LAYERNORM / UOP_LAYERNORM_BWD and
 * UOP_RMSNORM / UOP_RMSNORM_BWD). */
typedef struct {
    float eps;
} LayerNormUOpParams;

/* Params for the fused attention op (UOP_SDPA). Logit scale, plus which optional
 * operands follow {q,k,v} in node->inputs (mask then bias, in that order). */
typedef struct {
    float scale;
    bool has_mask;
    bool has_bias;
} SDPAUOpParams;

/**
 * Fused scaled-dot-product attention over a 4D [B,H,S,D] layout. mask/bias may be
 * NULL; mask follows masked_fill semantics (fill -1e9 where mask != 0), bias is
 * added to the scaled logits. Computes in f32; half is cast at the boundary.
 * @param q (Tensor*)
 * @param k (Tensor*)
 * @param v (Tensor*)
 * @param mask (Tensor*)
 * @param bias (Tensor*)
 * @param scale (float)
 * @return (Tensor*)
 */
Tensor* uop_sdpa(Tensor* q, Tensor* k, Tensor* v, Tensor* mask, Tensor* bias, float scale);

typedef struct {
    int kernel_size; // Size of the sliding window
    int stride;      // Stride of the sliding window (default = 1)
} UnfoldParams;

typedef struct {
    int kernel_size; // window size
    int stride;      // window stride
    int output_len;  // length of the reconstructed (folded) last axis
} FoldParams;

/* Sparse COO @ dense matmul: only the dense output extent [M, K] - the
 * coordinate columns travel as eager input tensors (see UOP_SPMM). */
typedef struct {
    int M; // rows of the sparse operand
    int K; // cols of the sparse operand == rows of the dense operand
} SpMMParams;

typedef struct {
    int dim;      // axis to scatter-add along (indices select positions here)
    int dim_size; // size of the output along `dim`
} ScatterAddParams;

/* Fused 2D im2col: input [N,C,H,W] -> [N*OH*OW, C*kh*kw]. Folds padding in via
 * bounds-checked gather (out-of-range positions contribute 0), so no separate
 * PAD op is needed. Column order is (c, kh_i, kw_i) with kw_i fastest, matching
 * the weight reshape [Cout, C*kh*kw]. */
typedef struct {
    int kh, kw; // kernel height, width
    int sh, sw; // stride height, width
    int ph, pw; // padding height, width
    int dh, dw; // dilation height, width
} Im2colParams;

/* Adjoint of IM2COL (col2im): [N*OH*OW, C*kh*kw] -> [N,C,H,W] by scatter-add of
 * overlapping windows. C/H/W give the reconstructed input dims (N is inferred
 * from the row count / (OH*OW)). */
typedef struct {
    int kh, kw, sh, sw, ph, pw, dh, dw;
    int C, H, W;
} Col2imParams;

/* One fused elementwise kernel: a straight-line sequence of primitive
 * elementwise ops evaluated per output element with register intermediates.
 * Operand refs: >=0 -> external input index (node->inputs[ref]);
 *               <0  -> prior step result (step index = -ref-1);
 *               FUSED_UNUSED_REF -> slot not used by this op. */
#define FUSED_UNUSED_REF (-1000000)
typedef struct {
    int num_steps;
    UOpType* op;  // op[s]
    int* a;       // first operand ref per step
    int* b;       // second operand ref (binary), or unused
    int* c;       // third operand ref (WHERE=cond,then,else -> a,b,c), or unused
    float* konst; // constant per step (FILL); ignored otherwise
    /* Movement fusion (CML_ST_FUSE): when external input k is a single movement
     * op (permute/reshape/expand/shrink/flip) over a contiguous base, inputs[k]
     * is replaced by that base and in_index[k] holds the per-output-element base
     * offset so the kernel reads the movement input without materializing it.
     * in_index is NULL (or in_index[k] NULL) for a normal contiguous input. */
    int num_in;
    int64_t** in_index;
} FusedElementwiseParams;

/* Matmul epilogue fusion: a FusedElementwiseParams stored on a UOP_MATMUL node's
 * `params` describes a bias-add + activation chain folded onto the gemm output
 * (applied in-place to the M*N result, so it costs no extra buffer/pass). In the
 * chain's operand refs, MATMUL_ACC_REF means "the gemm result at this output
 * element"; external refs (>=0) index the matmul node's appended epilogue inputs
 * (node->inputs[2 + ref], e.g. the bias vector broadcast over rows). Every matmul
 * backend (BLAS, interpreter, JIT gemm) applies it, so attaching it is safe. */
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
 * index_add (adjoint of gather): out[index[i], ..] += src[i, ..] along `dim`;
 * out has `src` shape with axis `dim` resized to `dim_size`.
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param dim (int)
 * @param dim_size (int)
 * @return (Tensor*)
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

#endif // CML_CORE_UOPS_H
