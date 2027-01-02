"""CFFI out-of-line API build for the C-ML Python bindings.

Single source of truth for the cdef declarations; compiles the cml._cml_lib
extension against build/lib/libcml.a, building that archive via CMake first
if it is missing.

Usage (from python/):
    python3 cml/build_cffi.py
"""

import os
import subprocess
import sys
from cffi import FFI

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(_PY_ROOT)
_INCLUDE_DIR = os.path.join(_REPO_ROOT, "include")
_BUILD_DIR = os.path.join(_REPO_ROOT, "build")


def _find_static_lib():
    """Return libcml.a, configuring and building it with CMake if absent.

    Returns:
        str: path from CML_STATIC_LIB, else build/lib/libcml.a.
    """
    env = os.environ.get("CML_STATIC_LIB")
    if env:
        return env
    lib = os.path.join(_BUILD_DIR, "lib", "libcml.a")
    if os.path.exists(lib):
        return lib
    print("libcml.a not found; building via CMake ...")
    subprocess.run(
        ["cmake", "-S", _REPO_ROOT, "-B", _BUILD_DIR,
         "-DBUILD_TESTS=OFF", "-DBUILD_EXAMPLES=OFF",
         "-DCMAKE_BUILD_TYPE=Release",
         "-DCML_NATIVE_OPTIMIZATIONS=OFF"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", _BUILD_DIR, "--target", "cml_static",
         "-j", str(os.cpu_count() or 4)],
        check=True,
    )
    if not os.path.exists(lib):
        raise RuntimeError(f"CMake build did not produce {lib}")
    return lib


_STATIC_LIB = _find_static_lib()

def _llvm_config_candidates():
    """Return llvm-config executables to try, CMake's choice first.

    Returns:
        list[str]: the LLVM_CONFIG_EXE cached by the libcml.a build, then the
        same versioned names CMakeLists.txt searches.
    """
    exes = []
    cache = os.path.join(os.path.dirname(os.path.dirname(_STATIC_LIB)), "CMakeCache.txt")
    try:
        with open(cache) as f:
            for line in f:
                if line.startswith("LLVM_CONFIG_EXE:"):
                    exes.append(line.split("=", 1)[1].strip())
                    break
    except OSError:
        pass
    return exes + ["llvm-config"] + [f"llvm-config-{v}" for v in range(22, 15, -1)]

def _llvm_link_flags():
    for exe in _llvm_config_candidates():
        try:
            out = subprocess.check_output(
                [exe, "--link-shared", "--libs", "--ldflags", "--system-libs"], text=True)
            return out.split()
        except Exception:
            continue
    return []

def _can_link(*flags):
    """True if the toolchain can link the given flags (e.g. -lOpenCL). libcml.a
    is built by CMake on this same machine, so optional deps it linked are also
    linkable here; probing keeps the CFFI link in sync with that build."""
    import tempfile
    cc = os.environ.get("CC", "cc")
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "probe.c")
        with open(src, "w") as f:
            f.write("int main(void){return 0;}\n")
        try:
            subprocess.check_call([cc, src, "-o", os.path.join(d, "probe"), *flags],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            return False

_EXTRA_LINK = _llvm_link_flags()
if _can_link("-lOpenCL"):
    _EXTRA_LINK.append("-lOpenCL")
if sys.platform == "win32":
    _EXTRA_LINK += ["-lstdc++", "-lm", "-lpthread"]
else:
    _EXTRA_LINK += ["-lstdc++", "-lm", "-ldl", "-lpthread"]
if sys.platform == "darwin":
    _EXTRA_LINK += ["-framework", "Metal", "-framework", "Foundation",
                    "-framework", "OpenCL"]

def _has_distributed(lib):
    """Whether the archive was built with ENABLE_DISTRIBUTED, read from its CMake cache.

    Args:
        lib (str): path to libcml.a inside a CMake build tree.

    Returns:
        bool: False only when the cache records ENABLE_DISTRIBUTED=OFF.
    """
    cache = os.path.join(os.path.dirname(os.path.dirname(lib)), "CMakeCache.txt")
    if not os.path.exists(cache):
        return True
    with open(cache, encoding="utf-8") as f:
        return "ENABLE_DISTRIBUTED:BOOL=OFF" not in f.read()


_DISTRIBUTED = _has_distributed(_STATIC_LIB)

_DISTRIBUTED_CDEF = """
    typedef enum {
        DIST_BACKEND_NCCL = 0,
        DIST_BACKEND_MPI,
        DIST_BACKEND_GLOO,
        DIST_BACKEND_COUNT
    } DistBackendType;

    typedef enum {
        DIST_REDUCE_SUM = 0,
        DIST_REDUCE_PRODUCT,
        DIST_REDUCE_MAX,
        DIST_REDUCE_MIN,
        DIST_REDUCE_AVG
    } DistReduceOp;

    int cml_dist_init(DistBackendType backend, int world_size, int rank);
    void cml_dist_destroy(void);
    int cml_dist_get_rank(void);
    int cml_dist_get_world_size(void);
    bool cml_dist_is_initialized(void);
    int cml_dist_allreduce(Tensor* tensor, DistReduceOp op);
    int cml_dist_barrier(void);


    // distributed/data_parallel.h - bucketed DDP
    typedef struct {
        size_t bucket_size_bytes;
        bool broadcast_buffers;
        bool find_unused_parameters;
        int gradient_as_bucket_view;
    } DDPConfig;

    typedef struct CMLDataParallel CMLDataParallel;

    DDPConfig cml_ddp_default_config(void);
    CMLDataParallel* cml_ddp_create(Module* module, const DDPConfig* config);
    Tensor* cml_ddp_forward(CMLDataParallel* ddp, Tensor* input);
    Tensor* cml_ddp_shard_input(CMLDataParallel* ddp, Tensor* full_batch);
    int cml_ddp_sync_gradients(CMLDataParallel* ddp);
    void cml_ddp_free(CMLDataParallel* ddp);


    // distributed/pipeline_parallel.h - GPipe / 1F1B pipeline
    typedef struct PipelineStage {
        Module* module;
        int device_id;
        DeviceType device;
        int stage_id;
    } PipelineStage;

    typedef struct {
        int num_micro_batches;
        int num_stages;
        bool interleaved;
    } PipelineConfig;

    typedef struct CMLPipelineParallel CMLPipelineParallel;

    typedef enum { PIPE_UNIT_FORWARD = 0, PIPE_UNIT_BACKWARD = 1 } PipeUnitKind;

    typedef struct {
        int stage;
        int micro_batch;
        PipeUnitKind kind;
    } PipeUnit;

    CMLPipelineParallel* cml_pipeline_create(PipelineStage* stages, int num_stages,
                                             const PipelineConfig* config);
    PipeUnit* cml_pipeline_build_schedule(int num_stages, int num_micro_batches, bool interleaved,
                                          int* out_num_units);
    Tensor* cml_pipeline_forward(CMLPipelineParallel* pipeline, Tensor* input);
    int cml_pipeline_backward(CMLPipelineParallel* pipeline, Tensor* grad_output);
    void cml_pipeline_free(CMLPipelineParallel* pipeline);


"""

ffi = FFI()

ffi.cdef(
    """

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
    } DType;

    typedef enum {
        DEVICE_CPU,
        DEVICE_CUDA,
        DEVICE_METAL,
        DEVICE_ROCM,
        DEVICE_SIM_GPU,
        DEVICE_AUTO,
    } DeviceType;

    typedef enum {
        SCATTER_REDUCE_SUM,
        SCATTER_REDUCE_PROD,
        SCATTER_REDUCE_MEAN,
        SCATTER_REDUCE_AMAX,
        SCATTER_REDUCE_AMIN,
    } ScatterReduceMode;

    typedef enum {
        INTERP_NEAREST,
        INTERP_BILINEAR,
    } InterpMode;

    typedef enum {
        UPSAMPLE_NEAREST,
        UPSAMPLE_BILINEAR,
        UPSAMPLE_BICUBIC,
    } UpsampleMode;

    typedef enum {
        LOG_LEVEL_DEBUG   = 0,
        LOG_LEVEL_INFO    = 1,
        LOG_LEVEL_WARNING = 2,
        LOG_LEVEL_ERROR   = 3,
    } LogLevel;


    struct IRNode;
    struct CMLGraph;
    typedef struct CMLGraph* CMLGraph_t;

    // Tensor struct (full definition - Python accesses fields directly)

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

        bool requires_grad;
        struct Tensor* grad;

        int ref_count;
        struct Tensor* base;

        size_t* strides;
        size_t storage_offset;
        bool is_contiguous;
        void* buffer_handle;

        void* user_data;
        ...;
    } Tensor;

    // TensorConfig struct (full definition - used in creation functions)

    typedef struct TensorConfig {
        DType dtype;
        DeviceType device;
        bool has_dtype;
        bool has_device;
    } TensorConfig;


    typedef struct {
        Tensor* Q;
        Tensor* R;
    } QRResult;

    typedef struct {
        Tensor* U;
        Tensor* S;
        Tensor* Vt;
    } SVDResult;

    typedef struct SparseCOOData {
        Tensor* indices;
        Tensor* values;
        int* dense_shape;
        int dense_ndim;
        int nnz;
    } SparseCOOData;

    typedef struct SparseCSRData {
        Tensor* crow_indices;
        Tensor* col_indices;
        Tensor* values;
        int rows;
        int cols;
        int nnz;
    } SparseCSRData;

    typedef struct SparseCSCData {
        Tensor* ccol_indices;
        Tensor* row_indices;
        Tensor* values;
        int rows;
        int cols;
        int nnz;
    } SparseCSCData;

    // Parameter and Module structs (full definitions for field access)

    typedef struct Parameter {
        Tensor* tensor;
        bool requires_grad;
        char* name;
    } Parameter;

    typedef Tensor* (*ForwardFn)(struct Module* module, Tensor* input);
    typedef void (*FreeFn)(struct Module* module);
    typedef void (*SyncFn)(struct Module* module);

    typedef struct Module {
        char* name;
        ForwardFn forward;
        FreeFn free;
        SyncFn sync;

        Parameter** parameters;
        int num_parameters;
        int parameters_capacity;

        Tensor** buffers;
        char** buffer_names;
        int num_buffers;
        int buffers_capacity;

        struct Module* next;

        bool training;
        void* user_data;

        const char* version;
        const char* description;

        struct Module** children;
        int num_children;
        int children_capacity;
        ...;
    } Module;

    // Opaque struct typedefs (Python only uses pointers to these)

    typedef struct Sequential { ...; } Sequential;
    typedef struct Linear { ...; } Linear;
    typedef struct Conv1d { ...; } Conv1d;
    typedef struct Conv2d { ...; } Conv2d;
    typedef struct Conv3d { ...; } Conv3d;
    typedef struct ConvTranspose1d { ...; } ConvTranspose1d;
    typedef struct ConvTranspose2d { ...; } ConvTranspose2d;
    typedef struct ConvTranspose3d { ...; } ConvTranspose3d;
    typedef struct ReLU { ...; } ReLU;
    typedef struct Sigmoid { ...; } Sigmoid;
    typedef struct Tanh { ...; } Tanh;
    typedef struct LeakyReLU { ...; } LeakyReLU;
    typedef struct Dropout { ...; } Dropout;
    typedef struct BatchNorm1d { ...; } BatchNorm1d;
    typedef struct BatchNorm2d { ...; } BatchNorm2d;
    typedef struct BatchNorm3d { ...; } BatchNorm3d;
    typedef struct LayerNorm { ...; } LayerNorm;
    typedef struct LayerNorm2d { ...; } LayerNorm2d;
    typedef struct InstanceNorm2d { ...; } InstanceNorm2d;
    typedef struct GroupNorm { ...; } GroupNorm;
    typedef struct Embedding { ...; } Embedding;
    typedef struct Flatten { ...; } Flatten;
    typedef struct Identity { ...; } Identity;
    typedef struct PReLU { ...; } PReLU;
    typedef struct ModuleList { ...; } ModuleList;
    typedef struct ModuleDict { ...; } ModuleDict;
    typedef struct MaxPool1d { ...; } MaxPool1d;
    typedef struct MaxPool2d { ...; } MaxPool2d;
    typedef struct MaxPool3d { ...; } MaxPool3d;
    typedef struct AvgPool1d { ...; } AvgPool1d;
    typedef struct AvgPool2d { ...; } AvgPool2d;
    typedef struct AvgPool3d { ...; } AvgPool3d;
    typedef struct AdaptiveAvgPool1d { ...; } AdaptiveAvgPool1d;
    typedef struct AdaptiveAvgPool2d { ...; } AdaptiveAvgPool2d;
    typedef struct AdaptiveMaxPool1d { ...; } AdaptiveMaxPool1d;
    typedef struct AdaptiveMaxPool2d { ...; } AdaptiveMaxPool2d;
    typedef struct RNNCell { ...; } RNNCell;
    typedef struct LSTMCell { ...; } LSTMCell;
    typedef struct GRUCell { ...; } GRUCell;
    typedef struct RNN { ...; } RNN;
    typedef struct LSTM { ...; } LSTM;
    typedef struct GRU { ...; } GRU;
    typedef struct MultiHeadAttention { ...; } MultiHeadAttention;
    typedef struct TransformerEncoderLayer { ...; } TransformerEncoderLayer;
    typedef struct TransformerEncoder { ...; } TransformerEncoder;
    typedef struct TransformerDecoderLayer { ...; } TransformerDecoderLayer;
    typedef struct TransformerDecoder { ...; } TransformerDecoder;
    typedef struct Upsample { ...; } Upsample;
    typedef struct PixelShuffle { ...; } PixelShuffle;
    typedef struct PixelUnshuffle { ...; } PixelUnshuffle;
    typedef struct Optimizer { ...; } Optimizer;
    typedef struct Dataset { ...; } Dataset;

    // Pointer-only opaque types
    typedef struct GGUFContext GGUFContext;
    typedef struct SafeTensorsContext SafeTensorsContext;
    typedef struct GradScaler GradScaler;
    typedef struct LRScheduler LRScheduler;
    typedef struct CleanupContext CleanupContext;

    // Tensor utility functions (from tensor/tensor.h)

    size_t cml_dtype_size(DType dtype);
    size_t tensor_numel(int* shape, int ndim);

    void tensor_free(Tensor* t);
    Tensor* tensor_clone(Tensor* t);
    float tensor_get_float(Tensor* t, size_t idx);
    void tensor_set_float(Tensor* t, size_t idx, float value);
    int tensor_fill_range(Tensor* t, size_t first, size_t count, float value);
    int tensor_copy_range(Tensor* t, size_t first, Tensor* src);
    void* tensor_data_ptr(Tensor* t);
    void threadpool_memcpy(void* dst, const void* src, size_t n);
    int tensor_ensure_executed(Tensor* t);
    bool tensor_is_scalar(Tensor* t);
    bool tensor_is_contiguous(Tensor* t);
    Tensor* tensor_from_data(const void* data, const int* shape, int ndim, const TensorConfig* config);
    void tensor_track_writes(Tensor* t);

    // Lazy view/index ops (from ops/uops.h)

    Tensor* uop_shrink(Tensor* a, int* starts, int* ends, int num_dims);
    Tensor* uop_gather(Tensor* input, Tensor* indices, int dim);
    Tensor* tensor_gather(Tensor* input, Tensor* indices, int dim);

    // Module functions (from nn.h)

    void module_free(Module* module);
    Tensor* module_forward(Module* module, Tensor* input);
    Tensor* module_forward_result(Module* module, Tensor* input);
    void module_set_training(Module* module, bool training);
    void module_sync(Module* module);
    bool module_is_training(Module* module);
    int module_collect_parameters(Module* module, Parameter*** params_out, int* num_params_out,
                                  bool recursive);
    void cml_free(void* ptr);

    // Optimizer functions (from optim.h)

    void optimizer_free(Optimizer* optimizer);

    // Autograd functions (from autograd/autograd.h)

    void autograd_no_grad_enter(void);
    void autograd_no_grad_exit(void);
    bool autograd_is_grad_enabled(void);
    bool tensor_requires_grad(struct Tensor* t);
    void tensor_set_requires_grad(struct Tensor* t, bool requires_grad);

    // Dataset functions (from datasets/datasets.h)

    Dataset* cml_dataset_load(const char* name);
    int dataset_normalize(Dataset* dataset, const char* method);

    // Logging (from core/logging.h)

    void cml_set_log_level(LogLevel level);

    // Error stack (from core/error_stack.h)
    void error_stack_init(void);
    void error_stack_cleanup(void);
    void error_stack_clear(void);
    bool error_stack_has_errors(void);
    const char* error_stack_get_last_message(void);
    int error_stack_get_last_code(void);
    void cml_clear_last_error(void);

    // Config (from core/config.h)

    DeviceType cml_get_default_device(void);
    void cml_set_default_device(DeviceType device);
    void cml_set_default_dtype(DType dtype);
    DType cml_get_default_dtype(void);
    void cml_seed(uint64_t seed);

    // Device detection (from backend/device.h)
    bool device_cuda_available(void);
    bool device_metal_available(void);
    bool device_rocm_available(void);

    // cml.h: Initialization and cleanup

    int cml_init(void);
    int cml_cleanup(void);
    void cml_register_cleanup_context(CleanupContext* ctx);
    void cml_get_version(int* major, int* minor, int* patch, const char** version_string);
    const char* cml_get_build_info(void);
    bool cml_is_initialized(void);
    int cml_get_init_count(void);
    int cml_force_cleanup(void);

    typedef void* (*CMLGlobalErrorHandler)(int error_code, const char* error_msg, void* context);
    void cml_set_error_handler(CMLGlobalErrorHandler handler);
    CMLGlobalErrorHandler cml_get_error_handler(void);

    // cml.h: Tracking

    void cml_summary(Module* module);
    void cml_track_module(Module* module);
    void cml_untrack_module(Module* module);
    void cml_track_optimizer(Optimizer* optimizer);
    void cml_track_dataset(Dataset* dataset);

    // cml.h: Tensor creation - general

    Tensor* cml_empty(int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_zeros(int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_ones(int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_full(int* shape, int ndim, const TensorConfig* config, float value);
    Tensor* cml_tensor(const void* data, const int* shape, int ndim, const TensorConfig* config);

    // cml.h: Tensor creation - 2D convenience

    Tensor* cml_zeros_2d(int rows, int cols);
    Tensor* cml_ones_2d(int rows, int cols);
    Tensor* cml_empty_2d(int rows, int cols);
    Tensor* cml_tensor_2d(const float* data, int rows, int cols);

    // cml.h: Tensor creation - 1D convenience

    Tensor* cml_zeros_1d(int size);
    Tensor* cml_ones_1d(int size);
    Tensor* cml_empty_1d(int size);
    Tensor* cml_tensor_1d(const float* data, int size);

    // cml.h: Element-wise operations

    Tensor* cml_add(Tensor* a, Tensor* b);
    Tensor* cml_sub(Tensor* a, Tensor* b);
    Tensor* cml_mul(Tensor* a, Tensor* b);
    Tensor* cml_div(Tensor* a, Tensor* b);
    Tensor* cml_exp(Tensor* a);
    Tensor* cml_log(Tensor* a);
    Tensor* cml_sqrt(Tensor* a);
    Tensor* cml_sin(Tensor* a);
    Tensor* cml_cos(Tensor* a);
    Tensor* cml_tan(Tensor* a);
    Tensor* cml_pow(Tensor* a, Tensor* b);
    Tensor* cml_sign(Tensor* a);
    Tensor* cml_floor(Tensor* a);
    Tensor* cml_ceil(Tensor* a);
    Tensor* cml_round(Tensor* a);
    Tensor* cml_log2(Tensor* a);
    Tensor* cml_exp2(Tensor* a);
    Tensor* cml_asin(Tensor* a);
    Tensor* cml_acos(Tensor* a);
    Tensor* cml_atan(Tensor* a);
    Tensor* cml_square(Tensor* a);
    Tensor* cml_rsqrt(Tensor* a);
    Tensor* cml_erf(Tensor* a);
    Tensor* cml_clamp(Tensor* a, float min_val, float max_val);

    // cml.h: Activation functions

    Tensor* cml_relu(Tensor* a);
    Tensor* cml_sigmoid(Tensor* a);
    Tensor* cml_tanh(Tensor* a);
    Tensor* cml_softmax(Tensor* a, int dim);
    Tensor* cml_elu(Tensor* x, float alpha);
    Tensor* cml_selu(Tensor* x);
    Tensor* cml_mish(Tensor* x);
    Tensor* cml_silu(Tensor* x);
    Tensor* cml_hardswish(Tensor* x);
    Tensor* cml_leaky_relu(Tensor* x, float negative_slope);

    // cml.h: Reduction operations

    Tensor* cml_sum(Tensor* a, int dim, bool keepdim);
    Tensor* cml_mean(Tensor* a, int dim, bool keepdim);
    Tensor* cml_max(Tensor* a, int dim, bool keepdim);
    Tensor* cml_min(Tensor* a, int dim, bool keepdim);
    Tensor* cml_prod(Tensor* a, int dim, bool keepdim);
    Tensor* cml_argmax(Tensor* a, int dim);
    Tensor* cml_argmin(Tensor* a, int dim);
    Tensor* cml_cumsum(Tensor* a, int dim);
    Tensor* cml_cumprod(Tensor* a, int dim);
    Tensor* cml_logcumsumexp(Tensor* a, int dim);
    Tensor* cml_argsort(Tensor* a, int dim, bool descending);
    Tensor* cml_var(Tensor* a, int dim, bool unbiased, bool keepdim);
    Tensor* cml_std(Tensor* a, int dim, bool unbiased, bool keepdim);

    // cml.h: Linear algebra

    Tensor* cml_matmul(Tensor* a, Tensor* b);
    Tensor* cml_dot(Tensor* a, Tensor* b);
    QRResult cml_qr(Tensor* a);
    SVDResult cml_svd(Tensor* a);

    // cml.h: Shape manipulation

    Tensor* cml_transpose(Tensor* a, int dim1, int dim2);
    Tensor* cml_reshape(Tensor* a, int* new_shape, int new_ndim);
    Tensor* cml_clone(Tensor* a);
    Tensor* cml_detach(Tensor* a);
    Tensor* cml_concat(Tensor** tensors, int num_tensors, int dim);
    Tensor* cml_stack(Tensor** tensors, int num_tensors, int dim);
    Tensor* cml_where(Tensor* condition, Tensor* x, Tensor* y);
    Tensor* cml_einsum(const char* equation, Tensor** tensors, int num_tensors);
    Tensor* cml_roll(Tensor* a, int shift, int axis);
    Tensor* cml_copysign(Tensor* a, Tensor* b);
    Tensor* cml_logaddexp(Tensor* a, Tensor* b);
    Tensor* cml_one_hot(Tensor* indices, int num_classes);
    Tensor* cml_squeeze(Tensor* a, int dim);
    Tensor* cml_unsqueeze(Tensor* a, int dim);
    Tensor* cml_flip(Tensor* a, int dim);
    Tensor* cml_repeat(Tensor* a, int* repeats, int num_repeats);
    Tensor** cml_split(Tensor* a, int num_splits, int dim, int* out_count);
    Tensor** cml_chunk(Tensor* a, int chunks, int dim, int* out_count);
    Tensor* cml_triu(Tensor* a, int diagonal);
    Tensor* cml_tril(Tensor* a, int diagonal);
    Tensor* uop_tile(Tensor* a, int* repeats, int num_dims);
    Tensor* uop_diag(Tensor* a, int offset);
    Tensor* uop_trace(Tensor* a);
    typedef struct { int* new_shape; int new_ndim; } ShapeParams;
    typedef ShapeParams ExpandParams;
    typedef struct { int* perm; int num_dims; } PermuteParams;
    typedef struct { int* dims; int num_dims; bool keepdim; } ReduceParams;
    typedef struct { int* start; int* end; int* step; int num_dims; } SliceParams;
    Tensor* uop_slice(Tensor* a, SliceParams* params);
    Tensor* uop_sum(Tensor* a, ReduceParams* params);
    Tensor* uop_any(Tensor* a, ReduceParams* params);
    Tensor* uop_all(Tensor* a, ReduceParams* params);
    Tensor* uop_logsumexp(Tensor* a, ReduceParams* params);
    Tensor* uop_unflatten(Tensor* a, int dim, int* sizes, int num_sizes);
    Tensor* uop_cmplt(Tensor* a, Tensor* b);
    Tensor* uop_cmpgt(Tensor* a, Tensor* b);
    Tensor* uop_cmple(Tensor* a, Tensor* b);
    Tensor* uop_cmpge(Tensor* a, Tensor* b);
    Tensor* uop_cmpne(Tensor* a, Tensor* b);
    Tensor* cml_fft2(Tensor* x, int inverse);
    Tensor* uop_log10(Tensor* a);
    Tensor* uop_scatter_add(Tensor* index, Tensor* src, int dim, int dim_size);
    Tensor* uop_permute(Tensor* a, PermuteParams* params);
    Tensor* uop_expand(Tensor* a, ExpandParams* params);
    Tensor* cml_pad(Tensor* a, int* pad_widths, int num_dims, float value);
    Tensor* cml_pad_reflect(Tensor* a, int* pad_widths, int num_dims);
    Tensor* cml_pad_replicate(Tensor* a, int* pad_widths, int num_dims);
    Tensor* cml_unfold(Tensor* a, int kernel_size, int stride);
    Tensor* cml_sort(Tensor* a, int dim, bool descending);
    Tensor* cml_topk(Tensor* a, int k, int dim, bool largest, bool sorted);
    Tensor* cml_topk_with_indices(Tensor* a, int k, int dim, bool largest,
                                  Tensor** indices_out);
    Tensor* cml_masked_select(Tensor* a, Tensor* mask);
    Tensor* uop_sinh(Tensor* a);
    Tensor* uop_cosh(Tensor* a);
    Tensor* uop_asinh(Tensor* a);
    Tensor* uop_acosh(Tensor* a);
    Tensor* uop_atanh(Tensor* a);
    Tensor* uop_trunc(Tensor* a);
    Tensor* uop_erfc(Tensor* a);
    Tensor* uop_isnan(Tensor* a);
    Tensor* uop_isinf(Tensor* a);
    Tensor* uop_isfinite(Tensor* a);
    Tensor* uop_logical_not(Tensor* a);
    Tensor* uop_gelu(Tensor* a);
    Tensor* uop_quick_gelu(Tensor* a);
    Tensor* uop_relu6(Tensor* a);
    Tensor* uop_hard_sigmoid(Tensor* a);
    Tensor* uop_hard_tanh(Tensor* a);
    Tensor* uop_softplus(Tensor* a);
    Tensor* uop_softsign(Tensor* a);
    Tensor* uop_logsigmoid(Tensor* a);
    Tensor* uop_celu(Tensor* a, float alpha);
    Tensor* uop_minimum(Tensor* a, Tensor* b);
    Tensor* uop_max(Tensor* a, Tensor* b);
    /* public tensor_* op wrappers (torch parity) */
    Tensor* tensor_lt(Tensor* a, Tensor* b);
    Tensor* tensor_le(Tensor* a, Tensor* b);
    Tensor* tensor_gt(Tensor* a, Tensor* b);
    Tensor* tensor_ge(Tensor* a, Tensor* b);
    Tensor* tensor_eq(Tensor* a, Tensor* b);
    Tensor* tensor_ne(Tensor* a, Tensor* b);
    Tensor* tensor_logical_and(Tensor* a, Tensor* b);
    Tensor* tensor_logical_or(Tensor* a, Tensor* b);
    Tensor* tensor_logical_not(Tensor* a);
    Tensor* tensor_logical_xor(Tensor* a, Tensor* b);
    Tensor* tensor_bitwise_and(Tensor* a, Tensor* b);
    Tensor* tensor_bitwise_or(Tensor* a, Tensor* b);
    Tensor* tensor_bitwise_xor(Tensor* a, Tensor* b);
    Tensor* tensor_bitwise_not(Tensor* a);
    Tensor* tensor_minimum(Tensor* a, Tensor* b);
    Tensor* tensor_maximum(Tensor* a, Tensor* b);
    Tensor* tensor_narrow(Tensor* t, int dim, int start, int length);
    Tensor* tensor_index_select(Tensor* t, int dim, Tensor* index);
    Tensor* tensor_movedim(Tensor* t, int source, int destination);
    Tensor* tensor_swapaxes(Tensor* t, int axis0, int axis1);
    Tensor* uop_masked_fill(Tensor* a, Tensor* mask, float value);
    Tensor* uop_repeat_interleave(Tensor* a, int repeats, int dim);
    Tensor* uop_cummax(Tensor* a, int dim);
    Tensor* uop_cummin(Tensor* a, int dim);
    Tensor* uop_scatter(Tensor* a, int dim, Tensor* index, Tensor* src);
    Tensor* cml_fft(Tensor* x, int inverse);
    Tensor* cml_add_(Tensor* a, Tensor* b);
    Tensor* cml_sub_(Tensor* a, Tensor* b);
    Tensor* cml_mul_(Tensor* a, Tensor* b);
    Tensor* cml_div_(Tensor* a, Tensor* b);
    Tensor** cml_meshgrid(Tensor** tensors, int num_tensors, int* num_outputs);
    Tensor* cml_diagonal(Tensor* a, int offset, int dim1, int dim2);
    Tensor* cml_lerp(Tensor* a, Tensor* b, float weight);
    Tensor* cml_idiv(Tensor* a, Tensor* b);
    Tensor* cml_mod(Tensor* a, Tensor* b);
    Tensor* cml_contiguous(Tensor* a);
    Tensor* cml_scatter_reduce(Tensor* self, int dim, Tensor* index, Tensor* src,
                               ScatterReduceMode mode);
    Tensor* cml_interpolate(Tensor* a, int* output_size, int num_dims, InterpMode mode);

    // cml.h: Random / factory functions

    Tensor* cml_arange(float start, float end, float step, const TensorConfig* config);
    Tensor* cml_linspace(float start, float end, int steps, const TensorConfig* config);
    Tensor* cml_eye(int n, const TensorConfig* config);
    Tensor* cml_rand(int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_randn(int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_randint(int low, int high, int* shape, int ndim, const TensorConfig* config);
    Tensor* cml_randperm(int n, const TensorConfig* config);
    void cml_manual_seed(uint64_t seed);
    Tensor* cml_zeros_like(Tensor* a);
    Tensor* cml_ones_like(Tensor* a);
    Tensor* cml_rand_like(Tensor* a);
    Tensor* cml_randn_like(Tensor* a);
    Tensor* cml_full_like(Tensor* a, float value);
    Tensor* cml_from_blob(void* data, int* shape, int ndim, const TensorConfig* config);

    // cml.h: Type casting

    Tensor* cml_cast(Tensor* a, DType dtype);
    Tensor* cml_bitcast(Tensor* a, DType target_dtype);
    Tensor* cml_half(Tensor* a);
    Tensor* cml_double(Tensor* a);
    Tensor* cml_int_(Tensor* a);
    Tensor* cml_long(Tensor* a);
    Tensor* cml_short(Tensor* a);
    Tensor* cml_bool_(Tensor* a);
    Tensor* cml_bfloat16(Tensor* a);

    // cml.h: Weight initialization

    Tensor* cml_kaiming_uniform(int* shape, int ndim, int fan_in, const TensorConfig* config);
    Tensor* cml_kaiming_normal(int* shape, int ndim, int fan_in, const TensorConfig* config);
    Tensor* cml_glorot_uniform(int* shape, int ndim, int fan_in, int fan_out,
                               const TensorConfig* config);
    Tensor* cml_xavier_normal(int* shape, int ndim, int fan_in, int fan_out,
                              const TensorConfig* config);

    // cml.h: Neural network - Sequential

    Sequential* cml_nn_sequential(void);
    Sequential* cml_nn_sequential_add(Sequential* seq, Module* layer);
    Tensor* cml_nn_sequential_forward(Sequential* seq, Tensor* input);

    // cml.h: Neural network - Module operations

    Tensor* cml_nn_module_forward(Module* module, Tensor* input);
    void cml_nn_module_set_training(Module* module, bool training);
    bool cml_nn_module_is_training(Module* module);
    void cml_nn_module_eval(Module* module);
    void cml_nn_module_train(Module* module);

    // cml.h: Neural network - Layers

    Linear* cml_nn_linear(int in_features, int out_features, DType dtype, DeviceType device,
                          bool bias);
    ReLU* cml_nn_relu(bool inplace);
    Sigmoid* cml_nn_sigmoid(void);
    Tanh* cml_nn_tanh(void);
    LeakyReLU* cml_nn_leaky_relu(float negative_slope, bool inplace);
    Dropout* cml_nn_dropout(float p, bool inplace);

    Conv1d* cml_nn_conv1d(int in_channels, int out_channels, int kernel_size, int stride,
                          int padding, int dilation, bool use_bias, DType dtype, DeviceType device);
    Conv2d* cml_nn_conv2d(int in_channels, int out_channels, int kernel_size, int stride,
                          int padding, int dilation, bool bias, DType dtype, DeviceType device);
    Conv3d* cml_nn_conv3d(int in_channels, int out_channels, int kernel_size, int stride,
                          int padding, int dilation, bool use_bias, DType dtype, DeviceType device);
    ConvTranspose1d* cml_nn_conv_transpose1d(int in_channels, int out_channels, int kernel_size,
                                              int stride, int padding, int output_padding,
                                              bool use_bias, DType dtype, DeviceType device);
    ConvTranspose2d* cml_nn_conv_transpose2d(int in_channels, int out_channels, int kernel_size,
                                              int stride, int padding, int output_padding,
                                              bool use_bias, DType dtype, DeviceType device);
    ConvTranspose3d* cml_nn_conv_transpose3d(int in_channels, int out_channels, int kernel_size,
                                              int stride, int padding, int output_padding,
                                              bool use_bias, DType dtype, DeviceType device);

    BatchNorm1d* cml_nn_batchnorm1d(int num_features, float eps, float momentum, bool affine,
                                     bool track_running_stats, DType dtype, DeviceType device);
    BatchNorm2d* cml_nn_batchnorm2d(int num_features, float eps, float momentum, bool affine,
                                    bool track_running_stats, DType dtype, DeviceType device);
    BatchNorm3d* cml_nn_batchnorm3d(int num_features, float eps, float momentum, bool affine,
                                     bool track_running_stats, DType dtype, DeviceType device);
    LayerNorm* cml_nn_layernorm(int normalized_shape, float eps, bool affine, DType dtype,
                                DeviceType device);
    LayerNorm2d* cml_nn_layernorm2d(int num_channels, float eps, bool affine, DType dtype,
                                     DeviceType device);
    InstanceNorm2d* cml_nn_instancenorm2d(int num_features, float eps, bool affine, DType dtype,
                                           DeviceType device);
    GroupNorm* cml_nn_groupnorm(int num_groups, int num_channels, float eps, bool affine,
                                DType dtype, DeviceType device);

    Embedding* cml_nn_embedding(int num_embeddings, int embedding_dim, int padding_idx,
                                DType dtype, DeviceType device);
    Flatten* cml_nn_flatten(int start_dim, int end_dim);
    Identity* cml_nn_identity(void);
    PReLU* cml_nn_prelu(int num_parameters, float init, DType dtype, DeviceType device);
    ModuleList* cml_nn_module_list(void);
    ModuleDict* cml_nn_module_dict(void);

    // cml.h: Neural network - Pooling layers

    MaxPool1d* cml_nn_maxpool1d(int kernel_size, int stride, int padding, int dilation,
                                bool ceil_mode);
    MaxPool2d* cml_nn_maxpool2d(int kernel_size, int stride, int padding, int dilation,
                                bool ceil_mode);
    MaxPool3d* cml_nn_maxpool3d(int kernel_size, int stride, int padding, int dilation,
                                bool ceil_mode);
    AvgPool1d* cml_nn_avgpool1d(int kernel_size, int stride, int padding, bool ceil_mode,
                                bool count_include_pad);
    AvgPool2d* cml_nn_avgpool2d(int kernel_size, int stride, int padding, bool ceil_mode,
                                bool count_include_pad);
    AvgPool3d* cml_nn_avgpool3d(int kernel_size, int stride, int padding, bool ceil_mode,
                                bool count_include_pad);
    AdaptiveAvgPool1d* cml_nn_adaptive_avgpool1d(int output_size);
    AdaptiveAvgPool2d* cml_nn_adaptive_avgpool2d(int output_h, int output_w);
    AdaptiveMaxPool1d* cml_nn_adaptive_maxpool1d(int output_size);
    AdaptiveMaxPool2d* cml_nn_adaptive_maxpool2d(int output_h, int output_w);

    // cml.h: Neural network - RNN layers

    RNNCell* cml_nn_rnn_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                             DeviceType device);
    LSTMCell* cml_nn_lstm_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                               DeviceType device);
    GRUCell* cml_nn_gru_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                             DeviceType device);
    RNN* cml_nn_rnn(int input_size, int hidden_size, int num_layers, bool bidirectional,
                    bool batch_first, float dropout, bool use_bias, DType dtype, DeviceType device);
    LSTM* cml_nn_lstm(int input_size, int hidden_size, int num_layers, bool bidirectional,
                      bool batch_first, float dropout, bool use_bias, DType dtype,
                      DeviceType device);
    GRU* cml_nn_gru(int input_size, int hidden_size, int num_layers, bool bidirectional,
                    bool batch_first, float dropout, bool use_bias, DType dtype, DeviceType device);

    // cml.h: Neural network - Transformer layers

    MultiHeadAttention* cml_nn_multihead_attention(int embed_dim, int num_heads, float dropout,
                                                   DType dtype, DeviceType device);
    TransformerEncoderLayer* cml_nn_transformer_encoder_layer(int d_model, int nhead,
                                                              int dim_feedforward, float dropout,
                                                              DType dtype, DeviceType device);
    TransformerEncoder* cml_nn_transformer_encoder(int d_model, int nhead, int dim_feedforward,
                                                    float dropout, int num_layers,
                                                    DType dtype, DeviceType device);
    TransformerDecoderLayer* cml_nn_transformer_decoder_layer(int d_model, int nhead,
                                                               int dim_feedforward, float dropout,
                                                               DType dtype, DeviceType device);
    TransformerDecoder* cml_nn_transformer_decoder(int d_model, int nhead, int dim_feedforward,
                                                    float dropout, int num_layers,
                                                    DType dtype, DeviceType device);

    // cml.h: Neural network - Upsampling / pixel shuffle

    Upsample* cml_nn_upsample(float scale_factor, const int* output_size, int num_output_dims,
                               UpsampleMode mode, bool align_corners);
    PixelShuffle* cml_nn_pixel_shuffle(int upscale_factor);
    PixelUnshuffle* cml_nn_pixel_unshuffle(int downscale_factor);

    Tensor* cml_f_interpolate(Tensor* input, int* output_size, int num_dims,
                               UpsampleMode mode, bool align_corners);
    Tensor* cml_f_pixel_shuffle(Tensor* input, int upscale_factor);
    Tensor* cml_f_pixel_unshuffle(Tensor* input, int downscale_factor);

    // cml.h: Optimizers

    Optimizer* cml_optim_adam(Parameter** parameters, int num_parameters, float lr,
                             float weight_decay, float beta1, float beta2, float eps);
    Optimizer* cml_optim_sgd(Parameter** parameters, int num_parameters, float lr, float momentum,
                             float weight_decay);
    Optimizer* cml_optim_rmsprop(Parameter** parameters, int num_parameters, float lr,
                                 float weight_decay, float alpha, float eps);
    Optimizer* cml_optim_adagrad(Parameter** parameters, int num_parameters, float lr,
                                 float weight_decay, float eps);
    Optimizer* cml_optim_adamw(Parameter** parameters, int num_parameters, float lr,
                               float weight_decay, float beta1, float beta2, float epsilon);
    Optimizer* cml_optim_nadam(Parameter** parameters, int num_parameters, float lr,
                               float weight_decay, float beta1, float beta2, float epsilon);
    Optimizer* cml_optim_adamax(Parameter** parameters, int num_parameters, float lr,
                                float weight_decay, float beta1, float beta2, float epsilon);
    Optimizer* cml_optim_adadelta(Parameter** parameters, int num_parameters, float rho,
                                   float weight_decay, float epsilon);
    Optimizer* cml_optim_lamb(Parameter** parameters, int num_parameters, float lr,
                              float weight_decay, float beta1, float beta2, float epsilon);
    Optimizer* cml_optim_lars(Parameter** parameters, int num_parameters, float lr, float momentum,
                              float weight_decay, float trust_coefficient);
    Optimizer* cml_optim_muon(Parameter** parameters, int num_parameters, float lr, float momentum,
                              float weight_decay, bool nesterov);
    Optimizer* cml_optim_adam_for_model(Module* model, float lr, float weight_decay, float beta1,
                                        float beta2, float eps);
    Optimizer* cml_optim_sgd_for_model(Module* model, float lr, float momentum, float weight_decay);
    void cml_optim_zero_grad(Optimizer* optimizer);
    void cml_optim_step(Optimizer* optimizer);

    // cml.h: Learning rate schedulers

    LRScheduler* cml_lr_scheduler_step(Optimizer* opt, int step_size, float gamma);
    LRScheduler* cml_lr_scheduler_reduce_on_plateau(Optimizer* opt, float factor, int patience,
                                                     float min_lr);
    LRScheduler* cml_lr_scheduler_exponential(Optimizer* opt, float gamma);
    LRScheduler* cml_lr_scheduler_cosine(Optimizer* opt, int T_max, float eta_min);
    LRScheduler* cml_lr_scheduler_one_cycle(Optimizer* opt, float max_lr, int total_steps,
                                             float pct_start, float div_factor,
                                             float final_div_factor);
    LRScheduler* cml_lr_scheduler_multi_step(Optimizer* opt, int* milestones, int num_milestones,
                                              float gamma);
    LRScheduler* cml_lr_scheduler_polynomial(Optimizer* opt, int total_iters, float power,
                                              float min_lr);
    LRScheduler* cml_lr_scheduler_warmup(LRScheduler* inner, int warmup_steps,
                                          float warmup_start_factor);
    float cml_lr_scheduler_update(LRScheduler* scheduler, float metric);
    float cml_lr_scheduler_get_lr(LRScheduler* scheduler);
    void cml_lr_scheduler_free(LRScheduler* scheduler);

    // cml.h: Loss functions

    Tensor* cml_nn_mse_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_mae_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_bce_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_cross_entropy_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_huber_loss(Tensor* input, Tensor* target, float delta);
    Tensor* cml_nn_kl_div_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_sparse_cross_entropy_loss(Tensor* input, Tensor* target);
    Tensor* cml_nn_triplet_margin_loss(Tensor* anchor, Tensor* positive, Tensor* negative,
                                       float margin);
    Tensor* cml_nn_cosine_embedding_loss(Tensor* x1, Tensor* x2, Tensor* target, float margin);
    Tensor* cml_nn_nll_loss(Tensor* log_probs, Tensor* targets);

    // cml.h: Autograd (cml_ wrappers)

    void cml_backward(Tensor* tensor, Tensor* gradient, bool retain_graph, bool create_graph);
    void cml_zero_grad(Tensor* tensor);
    void cml_no_grad(void);
    void cml_enable_grad(void);
    bool cml_is_grad_enabled(void);
    bool cml_requires_grad(Tensor* t);
    void cml_set_requires_grad(Tensor* t, bool requires_grad);
    bool cml_is_leaf(Tensor* t);

    // autograd/custom_function.h: custom differentiable ops (torch.autograd.Function)

    typedef struct CMLAutogradContext CMLAutogradContext;
    typedef Tensor* (*CMLCustomForward)(CMLAutogradContext* ctx, Tensor** inputs, int n_inputs,
                                        void* user_data);
    typedef void (*CMLCustomBackward)(CMLAutogradContext* ctx, Tensor* grad_output,
                                      Tensor** grad_inputs, int n_inputs, void* user_data);
    Tensor* cml_autograd_function_apply(CMLCustomForward fwd, CMLCustomBackward bwd,
                                        Tensor** inputs, int n_inputs, void* user_data);
    void cml_autograd_ctx_save(CMLAutogradContext* ctx, Tensor** tensors, int n);
    Tensor** cml_autograd_ctx_saved(CMLAutogradContext* ctx, int* out_n);
    void cml_autograd_ctx_set_data(CMLAutogradContext* ctx, void* p);
    void* cml_autograd_ctx_get_data(CMLAutogradContext* ctx);
    void cml_autograd_custom_reset(void);

    // cml.h: IR context management

    void cml_reset_ir_context(void);

    // ONNX export (core/onnx.h)
    int cml_onnx_export_graph(CMLGraph_t ir,
                              Tensor** graph_inputs, int num_inputs,
                              Tensor** graph_outputs, int num_outputs,
                              const char* filepath);
    void cml_reset_ir_graph_only(void);
    void cml_autograd_step_end(Tensor* keep);
    void cml_autograd_reset_after_step(void);
    void cml_optim_realize_params(Optimizer* opt);
    int tensor_realize(Tensor* t);
    int tensor_lend_results(int count);
    void tensor_pin(Tensor* t);
    void tensor_release(Tensor* t);
    Tensor* tensor_scalar(double value, DType dtype);
    Tensor* tensor_scalar_int(int64_t value, DType dtype);
    Tensor* uop_abs(Tensor* a);
    Tensor* cml_arith(int op, Tensor* a, Tensor* b);
    Tensor* cml_arith_float(int op, Tensor* a, double value, bool reflected);
    Tensor* cml_arith_int(int op, Tensor* a, int64_t value, bool reflected);

    // tensor/complex.h: complex64/complex128 dtypes
    Tensor* tensor_complex(Tensor* real, Tensor* imag);
    Tensor* tensor_real(Tensor* t);
    Tensor* tensor_imag(Tensor* t);
    Tensor* tensor_conj(Tensor* t);
    Tensor* tensor_angle(Tensor* t);
    Tensor* tensor_abs(Tensor* t);
    Tensor* view_as_complex(Tensor* t);
    Tensor* view_as_real(Tensor* t);
    Tensor* cml_complex_add(Tensor* a, Tensor* b);
    Tensor* cml_complex_sub(Tensor* a, Tensor* b);
    Tensor* cml_complex_mul(Tensor* a, Tensor* b);
    Tensor* cml_complex_div(Tensor* a, Tensor* b);
    Tensor* cml_complex_exp(Tensor* a);
    Tensor* cml_complex_matmul(Tensor* a, Tensor* b);
    Tensor* cml_complex_sum(Tensor* a);
    Tensor* cml_complex_mean(Tensor* a);
    Tensor* cml_fft_complex(Tensor* x, int inverse);
    Tensor* cml_ifft_complex(Tensor* x);

    // cml.h: Kernel cache

    void cml_kernel_cache_clear(void);
    void cml_kernel_cache_stats(size_t* hits, size_t* misses, size_t* count, size_t* memory);
    double cml_kernel_cache_hit_rate(void);
    void cml_kernel_cache_print_stats(void);

    // cml.h: Automatic mixed precision (AMP)

    DType cml_autocast_default_dtype(void);
    void cml_autocast_set_dtype(DType dtype);
    DType cml_autocast_get_dtype(void);
    GradScaler* cml_grad_scaler_create(float init_scale, float growth_factor,
                                         float backoff_factor, int growth_interval);
    void cml_grad_scaler_free(GradScaler* scaler);
    Tensor* cml_grad_scaler_scale(GradScaler* scaler, Tensor* loss);
    void cml_grad_scaler_unscale(GradScaler* scaler, Parameter** params, int num_params);
    void cml_grad_scaler_step(GradScaler* scaler, void (*step_fn)(void*), void* optimizer);
    void cml_grad_scaler_update(GradScaler* scaler);

    // cml.h: Sparse tensor operations

    SparseCOOData* cml_sparse_coo_tensor(Tensor* indices, Tensor* values,
                                          const int* dense_shape, int dense_ndim);
    SparseCOOData* cml_sparse_from_dense(Tensor* dense);
    Tensor* cml_sparse_to_dense(SparseCOOData* sparse, const TensorConfig* config);
    Tensor* cml_sparse_matmul(SparseCOOData* sparse, Tensor* dense);
    SparseCOOData* cml_sparse_coalesce(SparseCOOData* sparse);
    void cml_sparse_free(SparseCOOData* sparse);

    // tensor/sparse_tensor.h: CSR / CSC formats (linked from the static archive)
    SparseCSRData* sparse_csr_create(Tensor* crow_indices, Tensor* col_indices,
                                     Tensor* values, int rows, int cols);
    SparseCSCData* sparse_csc_create(Tensor* ccol_indices, Tensor* row_indices,
                                     Tensor* values, int rows, int cols);
    SparseCSRData* sparse_coo_to_csr(SparseCOOData* coo);
    SparseCOOData* sparse_csr_to_coo(SparseCSRData* csr);
    SparseCSCData* sparse_csr_to_csc(SparseCSRData* csr);
    Tensor* sparse_csr_to_dense(SparseCSRData* csr, const TensorConfig* config);
    SparseCSRData* dense_to_sparse_csr(Tensor* dense);
    Tensor* sparse_csr_matmul(SparseCSRData* csr, Tensor* dense);
    Tensor* sparse_mv(SparseCSRData* csr, Tensor* vec);
    SparseCSRData* sparse_add(SparseCSRData* a, SparseCSRData* b);
    SparseCSRData* sparse_mul_scalar(SparseCSRData* csr, float scalar);
    SparseCSCData* sparse_transpose(SparseCSRData* csr);
    Tensor* sparse_sum(SparseCSRData* csr, int dim, const TensorConfig* config);
    int sparse_csr_nnz(const SparseCSRData* csr);
    bool sparse_csr_is_sparse(const SparseCSRData* csr);
    double sparse_csr_density(const SparseCSRData* csr);
    void sparse_csr_free(SparseCSRData* csr);
    void sparse_csc_free(SparseCSCData* csc);

    // cml.h: Serialization (GGUF)

    Tensor* cml_from_url(const char* url);
    GGUFContext* cml_gguf_open_read(const char* path);
    GGUFContext* cml_gguf_open_write(const char* path);
    void cml_gguf_close(GGUFContext* ctx);
    int cml_gguf_write_tensor(GGUFContext* ctx, const char* name, Tensor* tensor);
    Tensor* cml_gguf_read_tensor(GGUFContext* ctx, const char* name);
    int cml_module_save_gguf(Module* module, const char* path);
    int cml_module_load_gguf(Module* module, const char* path);

    // cml.h: Serialization (SafeTensors)

    SafeTensorsContext* cml_safetensors_open_read(const char* path);
    SafeTensorsContext* cml_safetensors_open_write(const char* path);
    void cml_safetensors_close(SafeTensorsContext* ctx);
    int cml_safetensors_write_tensor(SafeTensorsContext* ctx, const char* name, Tensor* tensor);
    Tensor* cml_safetensors_read_tensor(SafeTensorsContext* ctx, const char* name);
    int cml_module_save_safetensors(Module* module, const char* path);
    int cml_module_load_safetensors(Module* module, const char* path);

    void optimizer_set_lr(Optimizer* optimizer, float lr);
    void optimizer_set_group_lr(Optimizer* optimizer, int group_index, float lr);
    float optimizer_get_group_lr(Optimizer* optimizer, int group_index);
    void optimizer_set_grad_clip_norm(Optimizer* optimizer, float norm);
    void optimizer_set_amsgrad(Optimizer* optimizer, bool amsgrad);
    const char* optimizer_get_name(Optimizer* optimizer);

    int module_list_append(ModuleList* list, Module* module);
    int module_list_insert(ModuleList* list, int index, Module* module);
    int module_list_length(ModuleList* list);
    int module_dict_add(ModuleDict* dict, const char* key, Module* module);
    int module_dict_size(ModuleDict* dict);

    int model_load(Module* model, const char* filepath);

    // torch/torch_c.h - PyTorch-like C API
    typedef struct TorchTensorOptions {
        DType dtype;
        DeviceType device;
        bool requires_grad;
        bool has_dtype;
        bool has_device;
        TensorConfig config;
    } TorchTensorOptions;

    typedef enum {
        TORCH_RUNTIME_EAGER = 0,
        TORCH_RUNTIME_AOT   = 1,
        TORCH_RUNTIME_PTE   = 2,
    } TorchRuntimeKind;

    typedef struct TorchRuntimeModule TorchRuntimeModule;
    typedef struct TorchMemoryManager TorchMemoryManager;

    typedef struct TorchPTEExportOptions {
        const char* method_name;
        int backend;
        bool include_weights;
        bool compute_memory_plan;
        const char* aot_output_path;
    } TorchPTEExportOptions;

    typedef struct StateDict StateDict;

    int torch_init(void);
    int torch_cleanup(void);
    void torch_get_version(int* major, int* minor, int* patch, const char** version_string);
    void torch_manual_seed(uint64_t seed);
    void torch_set_default_device(DeviceType device);
    void torch_set_default_dtype(DType dtype);
    DeviceType torch_get_default_device(void);
    DType torch_get_default_dtype(void);
    int torch_cuda_device_count(void);
    TensorConfig torch_options_to_config(const TorchTensorOptions* opts);

    TorchTensorOptions torch_options(void);
    TorchTensorOptions torch_options_dtype(TorchTensorOptions opts, DType dtype);
    TorchTensorOptions torch_options_device(TorchTensorOptions opts, DeviceType device);
    TorchTensorOptions torch_options_requires_grad(TorchTensorOptions opts, bool requires_grad);

    Tensor* torch_empty(int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_zeros(int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_ones(int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_full(int* shape, int ndim, const TorchTensorOptions* opts, float value);
    Tensor* torch_rand(int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_randn(int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_eye(int n, const TorchTensorOptions* opts);
    Tensor* torch_arange(float start, float end, float step, const TorchTensorOptions* opts);
    Tensor* torch_linspace(float start, float end, int steps, const TorchTensorOptions* opts);
    Tensor* torch_from_blob(void* data, int* shape, int ndim, const TorchTensorOptions* opts);
    Tensor* torch_zeros_like(Tensor* t);
    Tensor* torch_ones_like(Tensor* t);
    Tensor* torch_randn_like(Tensor* t);
    void torch_tensor_retain(Tensor* t);
    void torch_tensor_free(Tensor* t);
    int torch_tensor_ref_count(const Tensor* t);
    void* torch_tensor_data_ptr(Tensor* t);
    float* torch_tensor_data_ptr_f32(Tensor* t);
    int torch_tensor_ndim(const Tensor* t);
    size_t torch_tensor_numel(const Tensor* t);
    DType torch_tensor_dtype(const Tensor* t);
    DeviceType torch_tensor_device(const Tensor* t);
    bool torch_tensor_is_contiguous(const Tensor* t);
    bool torch_tensor_requires_grad(const Tensor* t);
    void torch_tensor_set_requires_grad(Tensor* t, bool requires_grad);
    const int* torch_tensor_sizes(const Tensor* t);
    bool torch_tensor_is_materialized(const Tensor* t);
    bool torch_tensor_has_lazy_ir(const Tensor* t);
    float torch_tensor_item_float(Tensor* t);
    void torch_tensor_set_item_float(Tensor* t, float value);

    Tensor* torch_add(Tensor* a, Tensor* b);
    Tensor* torch_sub(Tensor* a, Tensor* b);
    Tensor* torch_mul(Tensor* a, Tensor* b);
    Tensor* torch_div(Tensor* a, Tensor* b);
    Tensor* torch_matmul(Tensor* a, Tensor* b);
    Tensor* torch_pow(Tensor* a, Tensor* b);
    Tensor* torch_sum(Tensor* a, int dim, bool keepdim);
    Tensor* torch_mean(Tensor* a, int dim, bool keepdim);
    Tensor* torch_max(Tensor* a, int dim, bool keepdim);
    Tensor* torch_min(Tensor* a, int dim, bool keepdim);
    Tensor* torch_relu(Tensor* a);
    Tensor* torch_sigmoid(Tensor* a);
    Tensor* torch_tanh(Tensor* a);
    Tensor* torch_softmax(Tensor* a, int dim);
    Tensor* torch_gelu(Tensor* a);
    Tensor* torch_reshape(Tensor* a, int* new_shape, int new_ndim);
    Tensor* torch_transpose(Tensor* a, int dim0, int dim1);
    Tensor* torch_squeeze(Tensor* a, int dim);
    Tensor* torch_unsqueeze(Tensor* a, int dim);
    Tensor* torch_cat(Tensor** tensors, int num_tensors, int dim);
    Tensor* torch_stack(Tensor** tensors, int num_tensors, int dim);
    Tensor* torch_clone(Tensor* a);
    Tensor* torch_detach(Tensor* a);
    Tensor* torch_contiguous(Tensor* a);
    void torch_backward(Tensor* tensor, Tensor* gradient, bool retain_graph, bool create_graph);
    void torch_zero_grad(Tensor* tensor);
    void torch_no_grad(void);
    void torch_enable_grad(void);
    bool torch_is_grad_enabled(void);
    Tensor* torch_get_grad(Tensor* t);

    Tensor* torch_module_forward(Module* module, Tensor* input);
    void torch_module_train(Module* module);
    void torch_module_eval(Module* module);
    bool torch_module_is_training(Module* module);
    void torch_module_zero_grad(Module* module);
    StateDict* torch_module_state_dict(Module* module, const char* prefix);
    int torch_module_load_state_dict(Module* module, const StateDict* sd, bool strict);
    Tensor* torch_state_dict_get(const StateDict* sd, const char* key);
    void torch_state_dict_free(StateDict* sd);
    Linear* torch_nn_linear(int in_features, int out_features, bool bias);
    ReLU* torch_nn_relu(void);
    Sequential* torch_nn_sequential(void);
    void torch_nn_sequential_add(Sequential* seq, Module* layer);
    Tensor* torch_nn_sequential_forward(Sequential* seq, Tensor* input);
    Tensor* torch_nn_mse_loss(Tensor* input, Tensor* target);

    Optimizer* torch_optim_adam(Module* model, float lr, float weight_decay,
                                float beta1, float beta2, float eps);
    Optimizer* torch_optim_sgd(Module* model, float lr, float momentum, float weight_decay);
    void torch_optim_zero_grad(Optimizer* optimizer);
    void torch_optim_step(Optimizer* optimizer);
    void torch_optim_free(Optimizer* optimizer);
    void torch_reset_ir(void);
    void torch_reset_ir_soft(void);
    const char* torch_get_last_error(void);
    int torch_get_last_error_code(void);
    bool torch_has_error(void);
    void torch_clear_error(void);

    TorchRuntimeModule* torch_runtime_from_module(Module* module);
    TorchRuntimeModule* torch_runtime_load_aot(const char* path);
    TorchRuntimeModule* torch_runtime_load_pte(const char* path);
    int torch_runtime_export_pte(Module* module, Tensor* sample_input, const char* path,
                                 const TorchPTEExportOptions* opts);
    Tensor* torch_runtime_forward(TorchRuntimeModule* runtime, Tensor* input);
    void torch_runtime_free(TorchRuntimeModule* runtime);

    TorchMemoryManager* torch_memory_create(size_t size);
    TorchMemoryManager* torch_memory_from_buffer(void* buffer, size_t size);
    void torch_memory_free(TorchMemoryManager* mgr);
    size_t torch_memory_used(const TorchMemoryManager* mgr);
    size_t torch_memory_peak(const TorchMemoryManager* mgr);
    void torch_runtime_set_memory(TorchRuntimeModule* runtime, TorchMemoryManager* memory);

    bool torch_cuda_is_available(void);

    // torch/torch_eager.h - zero-IR eager mode + fused linear + thread tuning
    void torch_set_eager_mode(bool enabled);
    bool torch_is_eager_mode(void);
    void torch_inference_mode(bool enabled);
    void torch_set_num_threads(int n);
    int  torch_get_num_threads(void);
    int  torch_realize(Tensor* t);
    Tensor* torch_linear(Tensor* input, Tensor* weight, Tensor* bias);
    Tensor* torch_linear_relu(Tensor* input, Tensor* weight, Tensor* bias);

    // nn/distributions.h - core distributions
    Tensor* cml_normal_rsample(Tensor* loc, Tensor* scale);
    Tensor* cml_normal_log_prob(Tensor* loc, Tensor* scale, Tensor* value);
    Tensor* cml_normal_entropy(Tensor* scale);
    Tensor* cml_bernoulli_sample(Tensor* probs);
    Tensor* cml_bernoulli_log_prob(Tensor* probs, Tensor* value);
    Tensor* cml_bernoulli_entropy(Tensor* probs);
    Tensor* cml_categorical_sample(Tensor* logits, int num_samples);
    Tensor* cml_categorical_log_prob(Tensor* logits, Tensor* indices);
    Tensor* cml_categorical_entropy(Tensor* logits);
    Tensor* cml_gumbel_softmax(Tensor* logits, float tau, bool hard);

    // nn/distributions.h - extended distributions
    Tensor* cml_uniform_rsample(Tensor* low, Tensor* high);
    Tensor* cml_uniform_log_prob(Tensor* low, Tensor* high, Tensor* value);
    Tensor* cml_uniform_mean(Tensor* low, Tensor* high);
    Tensor* cml_uniform_variance(Tensor* low, Tensor* high);
    Tensor* cml_uniform_entropy(Tensor* low, Tensor* high);
    Tensor* cml_exponential_rsample(Tensor* rate);
    Tensor* cml_exponential_log_prob(Tensor* rate, Tensor* value);
    Tensor* cml_exponential_mean(Tensor* rate);
    Tensor* cml_exponential_variance(Tensor* rate);
    Tensor* cml_exponential_entropy(Tensor* rate);
    Tensor* cml_laplace_rsample(Tensor* loc, Tensor* scale);
    Tensor* cml_laplace_log_prob(Tensor* loc, Tensor* scale, Tensor* value);
    Tensor* cml_laplace_mean(Tensor* loc);
    Tensor* cml_laplace_variance(Tensor* scale);
    Tensor* cml_laplace_entropy(Tensor* scale);
    Tensor* cml_cauchy_rsample(Tensor* loc, Tensor* scale);
    Tensor* cml_cauchy_log_prob(Tensor* loc, Tensor* scale, Tensor* value);
    Tensor* cml_cauchy_entropy(Tensor* scale);
    Tensor* cml_gamma_sample(Tensor* concentration, Tensor* rate);
    Tensor* cml_gamma_log_prob(Tensor* concentration, Tensor* rate, Tensor* value);
    Tensor* cml_gamma_mean(Tensor* concentration, Tensor* rate);
    Tensor* cml_gamma_variance(Tensor* concentration, Tensor* rate);
    Tensor* cml_gamma_entropy(Tensor* concentration, Tensor* rate);
    Tensor* cml_beta_sample(Tensor* c1, Tensor* c0);
    Tensor* cml_beta_log_prob(Tensor* c1, Tensor* c0, Tensor* value);
    Tensor* cml_beta_mean(Tensor* c1, Tensor* c0);
    Tensor* cml_beta_variance(Tensor* c1, Tensor* c0);
    Tensor* cml_beta_entropy(Tensor* c1, Tensor* c0);
    Tensor* cml_chi2_sample(Tensor* df);
    Tensor* cml_chi2_log_prob(Tensor* df, Tensor* value);
    Tensor* cml_chi2_mean(Tensor* df);
    Tensor* cml_chi2_variance(Tensor* df);
    Tensor* cml_chi2_entropy(Tensor* df);
    Tensor* cml_studentt_sample(Tensor* df, Tensor* loc, Tensor* scale);
    Tensor* cml_studentt_log_prob(Tensor* df, Tensor* loc, Tensor* scale, Tensor* value);
    Tensor* cml_studentt_mean(Tensor* df, Tensor* loc);
    Tensor* cml_studentt_variance(Tensor* df, Tensor* scale);
    Tensor* cml_studentt_entropy(Tensor* df, Tensor* scale);
    Tensor* cml_poisson_sample(Tensor* rate);
    Tensor* cml_poisson_log_prob(Tensor* rate, Tensor* value);
    Tensor* cml_poisson_mean(Tensor* rate);
    Tensor* cml_poisson_variance(Tensor* rate);
    Tensor* cml_geometric_sample(Tensor* probs);
    Tensor* cml_geometric_log_prob(Tensor* probs, Tensor* value);
    Tensor* cml_geometric_mean(Tensor* probs);
    Tensor* cml_geometric_variance(Tensor* probs);
    Tensor* cml_geometric_entropy(Tensor* probs);
    Tensor* cml_binomial_sample(int total_count, Tensor* probs);
    Tensor* cml_binomial_log_prob(int total_count, Tensor* probs, Tensor* value);
    Tensor* cml_binomial_mean(int total_count, Tensor* probs);
    Tensor* cml_binomial_variance(int total_count, Tensor* probs);
    Tensor* cml_dirichlet_sample(Tensor* concentration);
    Tensor* cml_dirichlet_log_prob(Tensor* concentration, Tensor* value);
    Tensor* cml_dirichlet_mean(Tensor* concentration);
    Tensor* cml_dirichlet_variance(Tensor* concentration);
    Tensor* cml_dirichlet_entropy(Tensor* concentration);
    Tensor* cml_mvn_rsample(Tensor* loc, Tensor* covariance);
    Tensor* cml_mvn_log_prob(Tensor* loc, Tensor* covariance, Tensor* value);
    Tensor* cml_mvn_entropy(Tensor* covariance);

    typedef enum {
        CML_DIST_NORMAL,
        CML_DIST_BERNOULLI,
        CML_DIST_CATEGORICAL,
        CML_DIST_GAMMA,
        CML_DIST_BETA,
        CML_DIST_EXPONENTIAL,
        CML_DIST_UNIFORM,
        CML_DIST_DIRICHLET
    } CMLDistType;
    typedef struct {
        CMLDistType type;
        Tensor* p1;
        Tensor* p2;
    } CMLDistribution;
    CMLDistribution cml_dist_normal(Tensor* loc, Tensor* scale);
    CMLDistribution cml_dist_bernoulli(Tensor* probs);
    CMLDistribution cml_dist_categorical(Tensor* logits);
    CMLDistribution cml_dist_gamma(Tensor* concentration, Tensor* rate);
    CMLDistribution cml_dist_beta(Tensor* c1, Tensor* c0);
    CMLDistribution cml_dist_exponential(Tensor* rate);
    CMLDistribution cml_dist_uniform(Tensor* low, Tensor* high);
    CMLDistribution cml_dist_dirichlet(Tensor* concentration);
    Tensor* cml_kl_divergence(CMLDistribution p, CMLDistribution q);

    // autograd/functional_transforms.h + forward_mode.h (torch.func parity)
    typedef Tensor* (*CMLTransformFn)(Tensor** inputs, int n, void* ud);
    typedef Tensor* (*CMLForwardFn)(Tensor* x, void* ctx);
    typedef struct CMLVjp CMLVjp;

    Tensor* cml_grad(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum);
    int cml_grad_multi(CMLTransformFn f, void* ud, Tensor** inputs, int n,
                       const int* argnums, int num_argnums, Tensor** grads_out);
    CMLVjp* cml_vjp(CMLTransformFn f, void* ud, Tensor** inputs, int n, Tensor** output);
    int cml_vjp_fn(CMLVjp* vjp, Tensor* cotangent, Tensor** grads_out);
    void cml_vjp_free(CMLVjp* vjp);
    Tensor* cml_jacrev(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum);
    Tensor* cml_hessian(CMLTransformFn f, void* ud, Tensor** inputs, int n, int argnum);
    Tensor* cml_vmap(CMLTransformFn f, void* ud, Tensor** inputs, int n,
                     const int* in_axes, int out_axis);
    Tensor* cml_functional_call(Module* module, const StateDict* params, Tensor* input);
    Tensor* cml_jvp(CMLForwardFn f, void* ctx, Tensor* x, Tensor* v);
    Tensor* cml_jacfwd(CMLForwardFn f, void* ctx, Tensor* x);

    StateDict* nn_state_dict_create(void);
    int nn_state_dict_set(StateDict* sd, const char* key, Tensor* value);
    void nn_state_dict_free(StateDict* sd);
"""
)
if _DISTRIBUTED:
    ffi.cdef(_DISTRIBUTED_CDEF)

_SHORT_CALLS = (
    "tensor_pin", "tensor_release", "tensor_lend_results", "tensor_scalar", "tensor_scalar_int",
    "cml_arith", "cml_arith_float", "cml_arith_int",
    "cml_add", "cml_sub", "cml_mul", "cml_div", "cml_cast",
    "cml_relu", "cml_sigmoid", "cml_tanh", "cml_exp", "cml_log", "cml_sqrt", "cml_sin", "cml_cos",
    "uop_cmplt", "uop_cmpgt", "uop_cmple", "uop_cmpge", "uop_cmpne",
)
_KEEP_GIL = """
#ifndef PYPY_VERSION
#undef Py_BEGIN_ALLOW_THREADS
#undef Py_END_ALLOW_THREADS
#define Py_BEGIN_ALLOW_THREADS { \\
    PyThreadState* _save = (%s) ? NULL : PyEval_SaveThread();
#define Py_END_ALLOW_THREADS if (_save) PyEval_RestoreThread(_save); }
#endif
""" % " || ".join(f'!strcmp(__func__, "_cffi_f_{name}")' for name in _SHORT_CALLS)

ffi.set_source(
    "cml._cml_lib",
    """
    #include "cml.h"
    #include "nn/distributions.h"
    #include "tensor/tensor_manipulation.h"
    #include "tensor/tensor.h"
    #include "backend/threadpool.h"
    #include "tensor/tensor_compare.h"
    #include "tensor/complex.h"
    #include "ops/ir/autodiff.h"
    #include "tensor/realize.h"
    #include "autograd/custom_function.h"
    #include "autograd/functional_transforms.h"
    #include "autograd/forward_mode.h"
    #include "torch/torch_c.h"
    #include "core/onnx.h"
    """
    + _KEEP_GIL
    + (
        """
    #include "distributed/distributed.h"
    #include "distributed/data_parallel.h"
    #include "distributed/pipeline_parallel.h"
    """
        if _DISTRIBUTED
        else ""
    ),
    include_dirs=[_INCLUDE_DIR],
    extra_compile_args=["-std=c11", "-O2", "-DCML_STATIC_DEFINE"],
    extra_objects=[_STATIC_LIB],
    extra_link_args=_EXTRA_LINK,
)

if __name__ == "__main__":
    ffi.compile(tmpdir=_PY_ROOT, verbose=True)
