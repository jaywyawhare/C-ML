#ifndef CML_TENSOR_H
#define CML_TENSOR_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include "backend/device.h"

#define CML_MAX_NDIM 16

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DTYPE_FLOAT32,
    DTYPE_FLOAT64,
    DTYPE_INT32,
    DTYPE_INT64,
    DTYPE_BOOL,
    DTYPE_FLOAT16,
    DTYPE_BFLOAT16,
    DTYPE_INT8,
    DTYPE_UINT8,
    DTYPE_INT16,
    DTYPE_UINT16,
    DTYPE_UINT32,
    DTYPE_UINT64,
    DTYPE_FLOAT8_E4M3,
    DTYPE_FLOAT8_E5M2,
    DTYPE_FLOAT8_E4M3_FNUZ,
    DTYPE_FLOAT8_E5M2_FNUZ,
    DTYPE_COMPLEX64,
    DTYPE_COMPLEX128,
} DType;

struct IRNode;
struct CMLGraph;
typedef struct CMLGraph* CMLGraph_t;

typedef enum {
    CML_QUANT_NONE = 0,
    CML_QUANT_GGUF_Q8_0,
    CML_QUANT_GGUF_Q4_0,
    CML_QUANT_AFFINE_INT8,
    CML_QUANT_AFFINE_INT4,
    CML_QUANT_NF4,
    CML_QUANT_GGUF_Q4_K,
} CMLQuantType;

typedef struct CMLTensorStorage {
    void* data;
    size_t nbytes;
    int refs;
    bool from_buffer_cache;
    bool device_data;
    DeviceType device;
    bool escaped;
    struct Tensor* snapshots;
    int num_snapshots;
} CMLTensorStorage;

typedef struct Tensor {
    int* shape;
    int ndim;
    size_t numel;
    DType dtype;
    DeviceType device;

    struct IRNode* ir_node;
    CMLGraph_t ir_context;

    bool is_executed;
    void* data;
    bool owns_data;
    bool from_buffer_cache;
    bool device_data;

    bool requires_grad;
    bool retains_grad;
    bool grad_nonleaf;
    struct Tensor* grad;

    int ref_count;
    int external_refs;
    struct Tensor* base;
    CMLTensorStorage* storage;

    size_t* strides;
    size_t storage_offset;
    bool is_contiguous;
    void* buffer_handle;

    void* user_data;

    CMLQuantType quant_type;
    void* quant_data;
    size_t quant_data_bytes;
    float quant_scale;
    int32_t quant_zero_point;
    int32_t quant_block_size;
    uint64_t uid;
    bool grad_released;
    bool graph_internal;
    bool shared_scalar;
    int lent_refs;
    struct Tensor** plan_slot;
    bool write_tracked;
    struct Tensor* snapshot_next;
    struct Tensor** snapshot_link;
} Tensor;

size_t cml_dtype_size(DType dtype);
/**
 * Allocate a zeroed Tensor struct stamped with its creation-order uid.
 * @return (Tensor*)
 */
Tensor* tensor_struct_new(void);

/**
 * Stable first-use sequence id of a tensor, assigned on first call.
 * @param t (Tensor*)
 * @return (uint64_t)
 */
uint64_t cml_tensor_uid(Tensor* t);
/**
 * Human-readable dtype name (e.g. "float32"); "unknown" if unrecognized.
 * @param dtype (DType)
 * @return (const char*)
 */
const char* cml_dtype_to_string(DType dtype);
DType cml_promote_dtype(DType dtype1, DType dtype2);

/**
 * Element count of a shape, with overflow checks.
 * @param shape (const int*)
 * @param ndim (int)
 * @param out (size_t*) - receives the count; untouched on failure
 * @return (bool) - false if a dim is negative or the product overflows
 */
bool tensor_numel_checked(const int* shape, int ndim, size_t* out);

/**
 * Element count of a shape; 0 when the shape is invalid or its product overflows.
 * @param shape (int*)
 * @param ndim (int)
 * @return (size_t)
 */
size_t tensor_numel(int* shape, int ndim);

/**
 * Elements per repeat when a shape broadcasts over the trailing dims of an output shape.
 * @param in_shape (const int*) - may have leading 1s
 * @param in_ndim (int)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @return (size_t) - 0 when it does not broadcast that way
 */
size_t tensor_trailing_bcast_numel(const int* in_shape, int in_ndim, const int* out_shape,
                                   int out_ndim);

/**
 * numel * cml_dtype_size(dtype), checked against SIZE_MAX overflow.
 * @param numel (size_t)
 * @param dtype (DType)
 * @param out (size_t*)
 * @return (bool)
 */
bool tensor_nbytes_checked(size_t numel, DType dtype, size_t* out);

/**
 * Convert n elements between dtypes; return 0, or -1 for unsupported dtypes (f16/bf16/fp8).
 * @param src (const void*)
 * @param from (DType)
 * @param dst (void*)
 * @param to (DType)
 * @param n (size_t)
 * @return (int)
 */
int cml_cast_buffer(const void* src, DType from, void* dst, DType to, size_t n);

/**
 * Returns allocated strides array (caller must free)
 * @param shape (int*)
 * @param ndim (int)
 * @return (size_t*)
 */
size_t* compute_contiguous_strides(int* shape, int ndim);

bool tensor_check_is_contiguous(int* shape, size_t* strides, int ndim);
size_t tensor_compute_storage_size(int* shape, size_t* strides, int ndim);

typedef struct TensorConfig {
    DType dtype;
    DeviceType device;
    bool has_dtype;
    bool has_device;
} TensorConfig;

Tensor* tensor_empty(int* shape, int ndim, const TensorConfig* config);

/**
 * Allocate a contiguous eager tensor with uninitialized data and no IR graph.
 * @param dtype (DType)
 * @param device (DeviceType)
 * @param ndim (int)
 * @param shape (const int*)
 * @param requires_grad (bool)
 * @return (Tensor*)
 */
Tensor* tensor_create(DType dtype, DeviceType device, int ndim, const int* shape,
                      bool requires_grad);

Tensor* tensor_zeros(int* shape, int ndim, const TensorConfig* config);
Tensor* tensor_ones(int* shape, int ndim, const TensorConfig* config);
Tensor* tensor_full(int* shape, int ndim, const TensorConfig* config, float value);
Tensor* tensor_from_data(const void* data, const int* shape, int ndim, const TensorConfig* config);

#include "tensor/tensor_views.h"

void tensor_free(Tensor* t);

int tensor_lend_results(int count);

/**
 * Record an external owner's hold on t so graph teardown detaches it instead of freeing it.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_pin(Tensor* t);
void tensor_release(Tensor* t);

/**
 * Shared one-element constant for a scalar operand, owned by the current graph and never written.
 * @param value (double)
 * @param dtype (DType) - DTYPE_FLOAT32 or DTYPE_FLOAT64
 * @return (Tensor*) - borrowed until the next call; NULL if dtype cannot hold the value
 */
Tensor* tensor_scalar(double value, DType dtype);

/**
 * tensor_scalar for an integer value and an integer or bool dtype.
 * @param value (int64_t)
 * @param dtype (DType)
 * @return (Tensor*) - borrowed until the next call; NULL if dtype cannot hold the value
 */
Tensor* tensor_scalar_int(int64_t value, DType dtype);

/**
 * Copy t's borrowed or strided data into a private contiguous buffer it owns; 0 on success.
 * @param t (Tensor*)
 * @return (int)
 */
int tensor_make_owned_contiguous(Tensor* t);

/**
 * Detach t from the IR graph, copying borrowed plan data into owned storage, without freeing it.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_detach_keep(Tensor* t);

/**
 * Link view to the storage block behind src so the block outlives the base tensor.
 * @param view (Tensor*)
 * @param src (Tensor*)
 * @return (void)
 */
void tensor_storage_share(Tensor* view, Tensor* src);
void tensor_storage_release(Tensor* t);

/**
 * Promise that t's buffer is only written through the library, so slices of it may read in place.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_track_writes(Tensor* t);

/**
 * Make out read src's elements from `first` on in place until either tensor is written.
 * @param out (Tensor*) - loses any data it holds
 * @param src (Tensor*)
 * @param first (size_t)
 * @return (bool) - false when out needs a copy
 */
bool tensor_snapshot(Tensor* out, Tensor* src, size_t first);

/**
 * Run pending graph ops that still read t or an alias of t, so a write cannot change their inputs.
 * @param t (Tensor*)
 * @return (int) - 0, or -1 when execution fails
 */
int tensor_flush_pending_readers(Tensor* t);

/**
 * Run pending readers of t, then give t's snapshots their own copies ahead of a write to t.
 * @param t (Tensor*)
 * @return (int) - 0, or -1 on failure
 */
int tensor_before_write(Tensor* t);

/**
 * Release a tensor's shared storage once its data lives elsewhere; no-op while it is a view.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_storage_drop_if_detached(Tensor* t);
/**
 * Release t's data through the allocator that produced it and clear t->data.
 * @param t (Tensor*)
 * @return (void)
 */
void tensor_release_data(Tensor* t);
Tensor* tensor_clone(Tensor* t);
Tensor* tensor_dense(Tensor* t);
/**
 * Storage offset, in elements, of a flat element index, following strides for views.
 * @param t (const Tensor*)
 * @param idx (size_t)
 * @return (size_t)
 */
size_t tensor_flat_offset(const Tensor* t, size_t idx);

float tensor_get_float(Tensor* t, size_t idx);
void tensor_print(Tensor* t);
void tensor_set_float(Tensor* t, size_t idx, float value);
int tensor_fill_range(Tensor* t, size_t first, size_t count, float value);
int tensor_copy_range(Tensor* t, size_t first, Tensor* src);
void* tensor_data_ptr(Tensor* t);
size_t tensor_compute_offset(Tensor* t, int* indices);
int tensor_ensure_executed(Tensor* t);
CMLGraph_t tensor_get_ir_context(Tensor* t);
bool tensor_is_scalar(Tensor* t);
bool tensor_same_shape(const Tensor* a, const Tensor* b);
bool tensor_is_contiguous(Tensor* t);
int* tensor_shape_copy(int* shape, int ndim);

Tensor* tensor_from_flat(const float* data, int rows, int cols);

#define TENSOR2D(rows, cols, ...) tensor_from_array_2d((float[]){__VA_ARGS__}, rows, cols)

Tensor* tensor_from_array_2d(const float* data, int rows, int cols);
Tensor* tensor_zeros_2d(int rows, int cols);
Tensor* tensor_ones_2d(int rows, int cols);
Tensor* tensor_empty_2d(int rows, int cols);
int* tensor_shape(int ndim, ...);
int tensor_to_device(Tensor* tensor, DeviceType device);
Tensor* tensor_from_ir_node(struct IRNode* node, CMLGraph_t ir_context);

Tensor* tensor_arange(float start, float end, float step, const TensorConfig* config);
Tensor* tensor_linspace(float start, float end, int steps, const TensorConfig* config);
Tensor* tensor_eye(int n, const TensorConfig* config);
Tensor* tensor_rand(int* shape, int ndim, const TensorConfig* config);
Tensor* tensor_randn(int* shape, int ndim, const TensorConfig* config);
Tensor* tensor_randint(int low, int high, int* shape, int ndim, const TensorConfig* config);
void tensor_manual_seed(uint64_t seed);
Tensor* tensor_zeros_like(Tensor* a);
Tensor* tensor_ones_like(Tensor* a);
Tensor* tensor_rand_like(Tensor* a);
Tensor* tensor_randn_like(Tensor* a);
Tensor* tensor_full_like(Tensor* a, float value);

/**
 * dim=-1 to squeeze all
 * @param a (Tensor*)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* tensor_squeeze(Tensor* a, int dim);
Tensor* tensor_unsqueeze(Tensor* a, int dim);
Tensor* tensor_flip(Tensor* a, int dim);
Tensor* tensor_repeat(Tensor* a, int* repeats, int num_repeats);
Tensor** tensor_split(Tensor* a, int num_splits, int dim, int* out_count);
Tensor** tensor_chunk(Tensor* a, int chunks, int dim, int* out_count);

Tensor* tensor_kaiming_uniform(int* shape, int ndim, int fan_in, const TensorConfig* config);
Tensor* tensor_kaiming_normal(int* shape, int ndim, int fan_in, const TensorConfig* config);
Tensor* tensor_glorot_uniform(int* shape, int ndim, int fan_in, int fan_out,
                              const TensorConfig* config);
Tensor* tensor_xavier_normal(int* shape, int ndim, int fan_in, int fan_out,
                             const TensorConfig* config);

Tensor* tensor_cast(Tensor* a, DType dtype);
Tensor* tensor_contiguous(Tensor* a);

/**
 * Caller retains ownership of data
 * @param data (void*)
 * @param shape (int*)
 * @param ndim (int)
 * @param config (const TensorConfig*)
 * @return (Tensor*)
 */
Tensor* tensor_from_blob(void* data, int* shape, int ndim, const TensorConfig* config);

Tensor* tensor_randperm(int n, const TensorConfig* config);
Tensor* tensor_half(Tensor* a);
Tensor* tensor_float(Tensor* a);
Tensor* tensor_double(Tensor* a);
Tensor* tensor_int(Tensor* a);
Tensor* tensor_long(Tensor* a);
Tensor* tensor_short(Tensor* a);
Tensor* tensor_bool(Tensor* a);
Tensor* tensor_bfloat16(Tensor* a);
Tensor* tensor_fp8e4m3fnuz(Tensor* a);
Tensor* tensor_fp8e5m2fnuz(Tensor* a);

typedef enum {
    INTERP_NEAREST,
    INTERP_BILINEAR,
} InterpMode;

Tensor* tensor_dot(Tensor* a, Tensor* b);

typedef enum {
    SCATTER_REDUCE_SUM,
    SCATTER_REDUCE_PROD,
    SCATTER_REDUCE_MEAN,
    SCATTER_REDUCE_AMAX,
    SCATTER_REDUCE_AMIN,
} ScatterReduceMode;

/**
 * self[index[i]] = reduce(self[index[i]], src[i])
 * @param self (Tensor*)
 * @param dim (int)
 * @param index (Tensor*)
 * @param src (Tensor*)
 * @param mode (ScatterReduceMode)
 * @return (Tensor*)
 */
Tensor* tensor_scatter_reduce(Tensor* self, int dim, Tensor* index, Tensor* src,
                              ScatterReduceMode mode);

/**
 * Reinterpret bits, no conversion
 * @param a (Tensor*)
 * @param target_dtype (DType)
 * @return (Tensor*)
 */
Tensor* tensor_bitcast(Tensor* a, DType target_dtype);

typedef struct {
    Tensor* Q;
    Tensor* R;
} QRResult;

/**
 * Householder reflections, reduced form: Q=[m,k], R=[k,n], k=min(m,n)
 * @param a (Tensor*)
 * @return (QRResult)
 */
QRResult tensor_qr(Tensor* a);

typedef struct {
    Tensor* U;
    Tensor* S;
    Tensor* Vt;
} SVDResult;

/**
 * One-sided Jacobi, reduced form, k=min(m,n)
 * @param a (Tensor*)
 * @return (SVDResult)
 */
SVDResult tensor_svd(Tensor* a);

/**
 * Lower-triangular Cholesky factor L (L L^T = A) of a symmetric positive-definite matrix.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cholesky(Tensor* a);

/**
 * Solve A x = b for a square A and vector/matrix b via LU with partial pivoting.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_solve(Tensor* a, Tensor* b);

/**
 * Inverse of a square matrix (solves A X = I).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_inverse(Tensor* a);

/**
 * Determinant of a square matrix via LU with partial pivoting.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_det(Tensor* a);

/**
 * Least-squares solution of an overdetermined A x = b (A is [m,n], m>=n).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_lstsq(Tensor* a, Tensor* b);

typedef struct {
    Tensor* values;
    Tensor* vectors;
} EigResult;

/**
 * Frobenius norm of a tensor.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_matrix_norm(Tensor* a);

/**
 * Numerical matrix rank from the SVD (tol<0 selects the default tolerance).
 * @param a (Tensor*)
 * @param tol (float)
 * @return (int)
 */
int tensor_matrix_rank(Tensor* a, float tol);

/**
 * Moore-Penrose pseudo-inverse via the SVD.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_pinv(Tensor* a);

/**
 * Symmetric eigendecomposition (cyclic Jacobi), eigenvalues ascending.
 * @param a (Tensor*)
 * @return (EigResult)
 */
EigResult tensor_eigh(Tensor* a);

/**
 * Sum of the main-diagonal entries of a 2D matrix (0 if not 2D).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_trace(Tensor* a);

/**
 * Kronecker product of two 2D matrices: [ma,na] x [mb,nb] -> [ma*mb, na*nb].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_kron(Tensor* a, Tensor* b);

/**
 * Cross product of two length-3 vectors, returned as a length-3 vector.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cross(Tensor* a, Tensor* b);

typedef struct {
    float sign;
    float logabsdet;
} SlogdetResult;

/**
 * Sign and log-absolute determinant of a square matrix via LU (stable where det overflows).
 * @param a (Tensor*)
 * @return (SlogdetResult)
 */
SlogdetResult tensor_slogdet(Tensor* a);

/**
 * Median of all elements (linear interpolation for an even count); 0 if empty.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_median(Tensor* a);

/**
 * q-quantile (q in [0,1], linear interpolation, NumPy convention) over all elements.
 * @param a (Tensor*)
 * @param q (float)
 * @return (float)
 */
float tensor_quantile(Tensor* a, float q);

/**
 * p-th percentile (p in [0,100]) over all elements.
 * @param a (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_percentile(Tensor* a, float p);

/**
 * Covariance matrix [v,v] of a 2D [v,obs] (rowvar true) or [obs,v] input; normalized by obs-1.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_cov(Tensor* a, bool rowvar);

/**
 * Pearson correlation matrix [v,v], the covariance normalized to unit diagonal.
 * @param a (Tensor*)
 * @param rowvar (bool)
 * @return (Tensor*)
 */
Tensor* tensor_corrcoef(Tensor* a, bool rowvar);

/**
 * n-th discrete difference of a 1-D tensor (out[i]=a[i+1]-a[i], applied n times).
 * @param a (Tensor*)
 * @param n (int)
 * @return (Tensor*)
 */
Tensor* tensor_diff(Tensor* a, int n);

/**
 * Outer product of two 1-D vectors: [len(a), len(b)] with out[i,j]=a[i]*b[j].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_outer(Tensor* a, Tensor* b);

/**
 * Tile a 1-D tensor `reps` times end to end, returning [len(a)*reps].
 * @param a (Tensor*)
 * @param reps (int)
 * @return (Tensor*)
 */
Tensor* tensor_tile(Tensor* a, int reps);

/**
 * Sorted unique values of all elements, returned as a 1-D tensor.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_unique(Tensor* a);

/**
 * Trapezoidal integral of a 1-D tensor with uniform spacing `dx`.
 * @param y (Tensor*)
 * @param dx (float)
 * @return (float)
 */
float tensor_trapz(Tensor* y, float dx);

/**
 * Vandermonde matrix [len(x), N] of a 1-D x; column j is x^(N-1-j), or x^j when increasing.
 * @param x (Tensor*)
 * @param N (int)
 * @param increasing (bool)
 * @return (Tensor*)
 */
Tensor* tensor_vander(Tensor* x, int N, bool increasing);

/**
 * Least-squares polynomial fit of degree `deg`; coefficients [deg+1], highest power first.
 * @param x (Tensor*)
 * @param y (Tensor*)
 * @param deg (int)
 * @return (Tensor*)
 */
Tensor* tensor_polyfit(Tensor* x, Tensor* y, int deg);

/**
 * Evaluate a polynomial (coefficients highest power first) at each element of x (Horner).
 * @param coeffs (Tensor*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_polyval(Tensor* coeffs, Tensor* x);

/**
 * Fisher-Pearson sample skewness m3 / m2^1.5 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_skewness(Tensor* a);

/**
 * Excess kurtosis m4 / m2^2 - 3 over all elements (biased, SciPy default).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_kurtosis(Tensor* a);

/**
 * Element-wise z-score (x-mean)/std over all elements (population std, ddof=0).
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_zscore(Tensor* a);

/**
 * Mean of all elements ignoring NaN (0 if all NaN).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nanmean(Tensor* a);

/**
 * Sum of all elements ignoring NaN.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_nansum(Tensor* a);

/**
 * Per-column standardization (x-mean)/std of a 2D [samples,features] matrix (population std).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_standard_scale(Tensor* x);

/**
 * Per-column min-max scaling to [0,1] of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_minmax_scale(Tensor* x);

/**
 * Per-column robust scaling (x-median)/IQR of a 2D [samples,features] matrix.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_robust_scale(Tensor* x);

/**
 * Per-row L2 normalization of a 2D [samples,features] matrix (zero rows stay zero).
 * @param x (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_normalize_l2(Tensor* x);

/**
 * Cosine similarity a.b / (|a||b|) of two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_cosine_similarity(Tensor* a, Tensor* b);

/**
 * Euclidean (L2) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_euclidean_distance(Tensor* a, Tensor* b);

/**
 * Manhattan (L1) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_manhattan_distance(Tensor* a, Tensor* b);

/**
 * Pairwise Euclidean distances [m,n] between rows of [m,d] a and [n,d] b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cdist(Tensor* a, Tensor* b);

typedef struct {
    Tensor* components;
    Tensor* explained_variance_ratio;
    Tensor* transformed;
} PCAResult;

/**
 * Principal component analysis of a 2D [samples,features] matrix via covariance eigendecomposition.
 * @param x (Tensor*)
 * @param n_components (int)
 * @return (PCAResult)
 */
PCAResult tensor_pca(Tensor* x, int n_components);

/**
 * Sorted values common to both 1-D tensors (unique).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_intersect1d(Tensor* a, Tensor* b);

/**
 * Sorted union of the unique values of two 1-D tensors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_union1d(Tensor* a, Tensor* b);

/**
 * Sorted unique values present in a but not in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_setdiff1d(Tensor* a, Tensor* b);

/**
 * Membership mask (1.0/0.0) the shape of a, marking elements that appear in b.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_isin(Tensor* a, Tensor* b);

/**
 * Peak-to-peak range (max - min) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_ptp(Tensor* a);

/**
 * Interquartile range Q3 - Q1 over all elements (linear interpolation).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_iqr(Tensor* a);

/**
 * Most frequent value over all elements (smallest value on ties).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mode(Tensor* a);

/**
 * Shannon entropy of elements treated as a distribution (normalized to sum 1); base<=0 uses e.
 * @param a (Tensor*)
 * @param base (float)
 * @return (float)
 */
float tensor_entropy(Tensor* a, float base);

/**
 * Geometric mean exp(mean(log x)) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_gmean(Tensor* a);

/**
 * Harmonic mean n / sum(1/x) over all elements (requires positive values).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_hmean(Tensor* a);

/**
 * Rolling window sum of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_sum(Tensor* a, int window);

/**
 * Rolling window mean of a 1-D tensor, returning [n-window+1].
 * @param a (Tensor*)
 * @param window (int)
 * @return (Tensor*)
 */
Tensor* tensor_rolling_mean(Tensor* a, int window);

/**
 * Exponentially weighted moving average of a 1-D tensor (y[i]=alpha*x[i]+(1-alpha)*y[i-1]).
 * @param a (Tensor*)
 * @param alpha (float)
 * @return (Tensor*)
 */
Tensor* tensor_ewma(Tensor* a, float alpha);

/**
 * Cumulative maximum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummax(Tensor* a);

/**
 * Cumulative minimum over all elements (flattened), same shape as input.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_cummin(Tensor* a);

/**
 * Integer matrix power a^p of a square matrix (p<0 uses the inverse; p=0 is the identity).
 * @param a (Tensor*)
 * @param p (int)
 * @return (Tensor*)
 */
Tensor* tensor_matrix_power(Tensor* a, int p);

/**
 * 2-norm condition number (ratio of largest to smallest singular value) of a matrix.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_cond(Tensor* a);

/**
 * Solve a triangular system A x = b by substitution (lower true = forward, else back).
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param lower (bool)
 * @return (Tensor*)
 */
Tensor* tensor_solve_triangular(Tensor* a, Tensor* b, bool lower);

/**
 * Matrix exponential of a square matrix via scaling-and-squaring with a Taylor series.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_expm(Tensor* a);

/**
 * Complementary error function erfc applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_erfc(Tensor* a);

/**
 * Natural log of the absolute gamma function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_lgamma(Tensor* a);

/**
 * Digamma (psi) function applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_digamma(Tensor* a);

/**
 * Logit log(p/(1-p)) applied element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_logit(Tensor* a);

/**
 * Toeplitz matrix [len(c), len(r)] with first column c and first row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_toeplitz(Tensor* c, Tensor* r);

/**
 * Circulant matrix [n,n] whose first column is c (column j is c rotated down by j).
 * @param c (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_circulant(Tensor* c);

/**
 * Hankel matrix [len(c), len(r)] with first column c and last row r.
 * @param c (Tensor*)
 * @param r (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_hankel(Tensor* c, Tensor* r);

/**
 * Remove a trend from a 1-D tensor: type 0 subtracts the mean, type 1 subtracts a fitted line.
 * @param y (Tensor*)
 * @param type (int)
 * @return (Tensor*)
 */
Tensor* tensor_detrend(Tensor* y, int type);

/**
 * Median absolute deviation median(|x - median(x)|) over all elements.
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_mad(Tensor* a);

/**
 * Trimmed mean after discarding a `proportion` fraction of elements from each sorted end.
 * @param a (Tensor*)
 * @param proportion (float)
 * @return (float)
 */
float tensor_trim_mean(Tensor* a, float proportion);

/**
 * Standard error of the mean (sample std with ddof=1 divided by sqrt(n)).
 * @param a (Tensor*)
 * @return (float)
 */
float tensor_sem(Tensor* a);

/**
 * Winsorize all elements, clamping the lowest/highest fractions to the kept boundary values.
 * @param a (Tensor*)
 * @param lower (float)
 * @param upper (float)
 * @return (Tensor*)
 */
Tensor* tensor_winsorize(Tensor* a, float lower, float upper);

/**
 * Minkowski distance (sum|a-b|^p)^(1/p) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param p (float)
 * @return (float)
 */
float tensor_minkowski_distance(Tensor* a, Tensor* b, float p);

/**
 * Chebyshev (L-infinity) distance between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_chebyshev_distance(Tensor* a, Tensor* b);

/**
 * Hamming distance (fraction of differing positions) between two equal-length 1-D vectors.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (float)
 */
float tensor_hamming_distance(Tensor* a, Tensor* b);

/**
 * Mahalanobis distance sqrt((a-b)^T VI (a-b)) with inverse covariance VI [d,d].
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @param vi (Tensor*)
 * @return (float)
 */
float tensor_mahalanobis_distance(Tensor* a, Tensor* b, Tensor* vi);

typedef struct {
    Tensor* centroids;
    Tensor* labels;
    float inertia;
} KMeansResult;

/**
 * Lloyd's k-means on a 2D [samples,features] matrix with deterministic first-k initialization.
 * @param x (Tensor*)
 * @param k (int)
 * @param max_iter (int)
 * @return (KMeansResult)
 */
KMeansResult tensor_kmeans(Tensor* x, int k, int max_iter);

/**
 * Mean silhouette score of a clustering: x is [samples,features], labels is [samples].
 * @param x (Tensor*)
 * @param labels (Tensor*)
 * @return (float)
 */
float tensor_silhouette_score(Tensor* x, Tensor* labels);

/**
 * k-nearest-neighbor majority-vote prediction of query rows against labeled training rows.
 * @param x_train (Tensor*)
 * @param y_train (Tensor*)
 * @param x_query (Tensor*)
 * @param k (int)
 * @return (Tensor*)
 */
Tensor* tensor_knn_predict(Tensor* x_train, Tensor* y_train, Tensor* x_query, int k);

/**
 * Replace NaN with 0 and +/-infinity with +/- the largest finite float, element-wise.
 * @param a (Tensor*)
 * @return (Tensor*)
 */
Tensor* tensor_nan_to_num(Tensor* a);

/**
 * Scale a tensor so its global L2 norm does not exceed max_norm (unchanged if already within).
 * @param a (Tensor*)
 * @param max_norm (float)
 * @return (Tensor*)
 */
Tensor* tensor_clip_by_norm(Tensor* a, float max_norm);

Tensor* tensor_from_url(const char* url);

Tensor* tensor_where(Tensor* condition, Tensor* x, Tensor* y);
Tensor* tensor_einsum(const char* equation, Tensor** tensors, int num_tensors);
Tensor* tensor_one_hot(Tensor* indices, int num_classes);
Tensor* tensor_multinomial(Tensor* probs, int num_samples, bool replacement);
Tensor* tensor_roll(Tensor* t, int shift, int axis);
Tensor* tensor_nonzero(Tensor* t);
Tensor* tensor_copysign(Tensor* a, Tensor* b);
Tensor* tensor_logaddexp(Tensor* a, Tensor* b);

int tensor_assign(Tensor* t, Tensor* src);
int tensor_assign_data(Tensor* t, const void* data, size_t nbytes);

uint64_t tensor_hash(Tensor* t);
int tensor_keccak(Tensor* t, uint8_t* out, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif
