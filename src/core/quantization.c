#include "core/quantization.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include "alloc/cml_allocator.h"
#include "ops/uops.h"
#include "autograd/autograd.h"

/**
 * round(v / scale) + zero_point clamped to [lo, hi] without an out-of-range float-to-int cast.
 * @param v (float)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param lo (int32_t)
 * @param hi (int32_t)
 * @return (int32_t)
 */
static int32_t quantize_clamped(float v, float scale, int32_t zero_point, int32_t lo, int32_t hi) {
    float q = roundf(v / scale) + (float)zero_point;
    if (!(q >= (float)lo))
        return lo;
    if (q > (float)hi)
        return hi;
    return (int32_t)q;
}

/**
 * Derive int8 scale and zero-point from a tensor's value range: symmetric maps
 * absmax to +/-127 (zero-point 0), affine maps [min,max] across the full grid.
 * @param tensor (Tensor*)
 * @param symmetric (bool)
 * @return (QuantParams)
 */
QuantParams cml_quantize_compute_params(Tensor* tensor, bool symmetric) {
    QuantParams params = {.scale = 1.0f, .zero_point = 0};

    if (!tensor)
        return params;

    tensor_ensure_executed(tensor);
    if (!tensor->data)
        return params;

    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;

    for (size_t i = 0; i < tensor->numel; i++) {
        float v = tensor_get_float(tensor, i);
        if (v < min_val)
            min_val = v;
        if (v > max_val)
            max_val = v;
    }

    if (tensor->numel == 0)
        return params;
    min_val = fminf(min_val, 0.0f);
    max_val = fmaxf(max_val, 0.0f);

    if (symmetric) {
        float abs_max     = fmaxf(fabsf(min_val), fabsf(max_val));
        params.scale      = abs_max / 127.0f;
        params.zero_point = 0;
    } else {
        params.scale = (max_val - min_val) / 255.0f;
        if (params.scale < 1e-10f)
            params.scale = 1e-10f;
        params.zero_point = (int32_t)roundf(-min_val / params.scale) - 128;
    }

    if (params.scale < 1e-10f)
        params.scale = 1e-10f;

    return params;
}

/**
 * Quantize a float tensor to int8 with the given or computed symmetric params; NULL on failure.
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @param out_params (QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_int8(Tensor* tensor, const QuantParams* params, QuantParams* out_params) {
    if (!tensor) {
        LOG_ERROR("cml_quantize_int8: NULL tensor");
        return NULL;
    }

    tensor_ensure_executed(tensor);
    if (!tensor->data) {
        LOG_ERROR("cml_quantize_int8: tensor has no data");
        return NULL;
    }

    QuantParams qp;
    if (params) {
        qp = *params;
    } else {
        qp = cml_quantize_compute_params(tensor, true);
    }

    if (out_params)
        *out_params = qp;

    int* shape = tensor_shape_copy(tensor->shape, tensor->ndim);
    if (!shape)
        return NULL;

    TensorConfig config = {
        .dtype = DTYPE_INT8, .device = tensor->device, .has_dtype = true, .has_device = true};
    Tensor* quantized = tensor_empty(shape, tensor->ndim, &config);
    cml_free(shape);
    if (!quantized)
        return NULL;

    int8_t* qdata = (int8_t*)quantized->data;
    for (size_t i = 0; i < tensor->numel; i++)
        qdata[i] = (int8_t)quantize_clamped(tensor_get_float(tensor, i), qp.scale, qp.zero_point,
                                            -128, 127);

    return quantized;
}

/**
 * Reconstruct a float tensor from int8 data: (q - zero_point) * scale.
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_dequantize_int8(Tensor* tensor, const QuantParams* params) {
    if (!tensor || !params) {
        LOG_ERROR("cml_dequantize_int8: NULL tensor or params");
        return NULL;
    }

    tensor_ensure_executed(tensor);
    if (!tensor->data || tensor->dtype != DTYPE_INT8) {
        LOG_ERROR("cml_dequantize_int8: tensor has no int8 data");
        return NULL;
    }

    int* shape = tensor_shape_copy(tensor->shape, tensor->ndim);
    if (!shape)
        return NULL;

    TensorConfig config = {
        .dtype = DTYPE_FLOAT32, .device = tensor->device, .has_dtype = true, .has_device = true};
    Tensor* dequantized = tensor_empty(shape, tensor->ndim, &config);
    cml_free(shape);
    if (!dequantized)
        return NULL;

    int8_t* qdata = (int8_t*)tensor->data;
    float* fdata  = (float*)dequantized->data;
    for (size_t i = 0; i < tensor->numel; i++) {
        fdata[i] = ((float)qdata[i] - (float)params->zero_point) * params->scale;
    }

    return dequantized;
}

/**
 * Quantize a weight tensor to int8, stamping scale/zero-point/quant-type onto
 * the result so the matmul executor can dispatch on it.
 * @param weight (Tensor*)
 * @param symmetric (bool)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_int8(Tensor* weight, bool symmetric) {
    if (!weight) {
        LOG_ERROR("cml_quantize_weight_int8: NULL weight");
        return NULL;
    }
    tensor_ensure_executed(weight);
    if (!weight->data) {
        LOG_ERROR("cml_quantize_weight_int8: weight has no data");
        return NULL;
    }

    QuantParams qp = cml_quantize_compute_params(weight, symmetric);

    int* shape = tensor_shape_copy(weight->shape, weight->ndim);
    if (!shape)
        return NULL;

    TensorConfig config = {
        .dtype = DTYPE_INT8, .device = weight->device, .has_dtype = true, .has_device = true};
    Tensor* q = tensor_empty(shape, weight->ndim, &config);
    cml_free(shape);
    if (!q)
        return NULL;
    tensor_ensure_executed(q);
    if (!q->data) {
        tensor_free(q);
        return NULL;
    }

    int8_t* qdata = (int8_t*)q->data;
    for (size_t i = 0; i < weight->numel; i++)
        qdata[i] = (int8_t)quantize_clamped(tensor_get_float(weight, i), qp.scale, qp.zero_point,
                                            -128, 127);

    q->quant_type       = CML_QUANT_AFFINE_INT8;
    q->quant_scale      = qp.scale;
    q->quant_zero_point = qp.zero_point;
    return q;
}

/**
 * Compute y = x @ dequant(w) for an int8 affine weight (M x K times K x N),
 * folding the zero-point correction via the per-row input sum.
 * @param x (const float*)
 * @param w (const int8_t*)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_affine_int8(const float* x, const int8_t* w, float scale, int32_t zero_point,
                            float* y, int M, int K, int N) {
    if (!x || !w || !y || M <= 0 || K <= 0 || N <= 0)
        return -1;

    for (int m = 0; m < M; m++) {
        float* yr       = y + (size_t)m * N;
        const float* xr = x + (size_t)m * K;
        memset(yr, 0, (size_t)N * sizeof(float));

        float xsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float xmk = xr[k];
            xsum += xmk;
            const int8_t* wr = w + (size_t)k * N;
            for (int n = 0; n < N; n++)
                yr[n] += xmk * (float)wr[n];
        }

        if (zero_point != 0) {
            float zc = (float)zero_point * xsum;
            for (int n = 0; n < N; n++)
                yr[n] = scale * (yr[n] - zc);
        } else {
            for (int n = 0; n < N; n++)
                yr[n] *= scale;
        }
    }
    return 0;
}

static int nf4_find_nearest(float normalized);

/**
 * Nibble order: high nibble = even flat index, low nibble = odd flat index.
 * @param p (const uint8_t*)
 * @param idx (size_t)
 * @return (int)
 */
static inline int int4_unpack_signed(const uint8_t* p, size_t idx) {
    uint8_t b   = p[idx >> 1];
    uint8_t nib = (idx & 1) ? (uint8_t)(b & 0x0F) : (uint8_t)(b >> 4);
    return (nib & 0x08) ? (int)nib - 16 : (int)nib;
}

/**
 * Extract the raw 4-bit NF4 table index at flat position `idx`.
 * @param p (const uint8_t*)
 * @param idx (size_t)
 * @return (int)
 */
static inline int nf4_unpack_index(const uint8_t* p, size_t idx) {
    uint8_t b = p[idx >> 1];
    return (idx & 1) ? (int)(b & 0x0F) : (int)(b >> 4);
}

/**
 * Symmetric 4-bit weight quantization: a single absmax/8 scale, two signed
 * nibbles packed per byte, carried in quant_data on an f32-shaped tensor.
 * @param weight (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_int4(Tensor* weight) {
    if (!weight) {
        LOG_ERROR("cml_quantize_weight_int4: NULL weight");
        return NULL;
    }
    tensor_ensure_executed(weight);
    if (!weight->data || weight->numel == 0) {
        LOG_ERROR("cml_quantize_weight_int4: weight has no data");
        return NULL;
    }

    float absmax = 0.0f;
    for (size_t i = 0; i < weight->numel; i++) {
        float av = fabsf(tensor_get_float(weight, i));
        if (av > absmax)
            absmax = av;
    }
    float scale = absmax / 8.0f;
    if (scale < 1e-10f)
        scale = 1e-10f;

    size_t packed_size = (weight->numel + 1) / 2;
    uint8_t* packed    = (uint8_t*)cml_calloc(packed_size, 1);
    if (!packed) {
        LOG_ERROR("cml_quantize_weight_int4: failed to allocate payload");
        return NULL;
    }
    for (size_t i = 0; i < weight->numel; i++) {
        float qf    = tensor_get_float(weight, i) / scale;
        int32_t q   = !(qf >= -8.0f) ? -8 : (qf > 7.0f ? 7 : (int32_t)lrintf(qf));
        uint8_t nib = (uint8_t)(q & 0x0F);
        if ((i & 1) == 0)
            packed[i >> 1] |= (uint8_t)(nib << 4);
        else
            packed[i >> 1] |= nib;
    }

    int* shape = tensor_shape_copy(weight->shape, weight->ndim);
    if (!shape) {
        cml_free(packed);
        return NULL;
    }
    Tensor* q = tensor_empty(shape, weight->ndim,
                             &(TensorConfig){.dtype      = DTYPE_FLOAT32,
                                             .device     = weight->device,
                                             .has_dtype  = true,
                                             .has_device = true});
    cml_free(shape);
    if (!q) {
        cml_free(packed);
        LOG_ERROR("cml_quantize_weight_int4: failed to allocate tensor");
        return NULL;
    }
    q->quant_type       = CML_QUANT_AFFINE_INT4;
    q->quant_data       = packed;
    q->quant_data_bytes = packed_size;
    q->quant_scale      = scale;
    q->quant_zero_point = 0;
    return q;
}

/**
 * Block-wise NF4 weight quantization: per-block absmax scales followed by
 * packed 4-bit code indices, all stored in the tensor's quant_data payload.
 * @param weight (Tensor*)
 * @param block_size (int)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_nf4(Tensor* weight, int block_size) {
    if (!weight) {
        LOG_ERROR("cml_quantize_weight_nf4: NULL weight");
        return NULL;
    }
    if (block_size <= 0) {
        LOG_ERROR("cml_quantize_weight_nf4: block_size must be positive, got %d", block_size);
        return NULL;
    }
    tensor_ensure_executed(weight);
    if (!weight->data || weight->numel == 0) {
        LOG_ERROR("cml_quantize_weight_nf4: weight has no data");
        return NULL;
    }

    size_t numel       = weight->numel;
    int num_blocks     = (int)((numel + (size_t)block_size - 1) / (size_t)block_size);
    size_t packed_size = (numel + 1) / 2;

    size_t blob_size = (size_t)num_blocks * sizeof(float) + packed_size;
    uint8_t* blob    = (uint8_t*)cml_calloc(blob_size, 1);
    if (!blob) {
        LOG_ERROR("cml_quantize_weight_nf4: failed to allocate payload");
        return NULL;
    }
    float* scales   = (float*)blob;
    uint8_t* packed = blob + (size_t)num_blocks * sizeof(float);

    for (int b = 0; b < num_blocks; b++) {
        size_t start = (size_t)b * (size_t)block_size;
        size_t end   = start + (size_t)block_size;
        if (end > numel)
            end = numel;

        float absmax = 0.0f;
        for (size_t i = start; i < end; i++) {
            float av = fabsf(tensor_get_float(weight, i));
            if (av > absmax)
                absmax = av;
        }
        scales[b] = (absmax < 1e-10f) ? 1e-10f : absmax;
    }

    for (size_t i = 0; i < numel; i++) {
        float normalized = tensor_get_float(weight, i) / scales[i / (size_t)block_size];
        if (normalized > 1.0f)
            normalized = 1.0f;
        if (normalized < -1.0f)
            normalized = -1.0f;
        uint8_t nib = (uint8_t)nf4_find_nearest(normalized);
        if ((i & 1) == 0)
            packed[i >> 1] |= (uint8_t)(nib << 4);
        else
            packed[i >> 1] |= nib;
    }

    int* shape = tensor_shape_copy(weight->shape, weight->ndim);
    if (!shape) {
        cml_free(blob);
        return NULL;
    }
    Tensor* q = tensor_empty(shape, weight->ndim,
                             &(TensorConfig){.dtype      = DTYPE_FLOAT32,
                                             .device     = weight->device,
                                             .has_dtype  = true,
                                             .has_device = true});
    cml_free(shape);
    if (!q) {
        cml_free(blob);
        LOG_ERROR("cml_quantize_weight_nf4: failed to allocate tensor");
        return NULL;
    }
    q->quant_type       = CML_QUANT_NF4;
    q->quant_data       = blob;
    q->quant_data_bytes = blob_size;
    q->quant_block_size = block_size;
    return q;
}

/**
 * Compute y = x @ dequant(w) for packed int4 affine weights, unpacking each
 * signed nibble on the fly and applying the zero-point correction per row.
 * @param x (const float*)
 * @param w_packed (const uint8_t*)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_affine_int4(const float* x, const uint8_t* w_packed, float scale,
                            int32_t zero_point, float* y, int M, int K, int N) {
    if (!x || !w_packed || !y || M <= 0 || K <= 0 || N <= 0)
        return -1;

    for (int m = 0; m < M; m++) {
        float* yr       = y + (size_t)m * N;
        const float* xr = x + (size_t)m * K;
        memset(yr, 0, (size_t)N * sizeof(float));

        float xsum = 0.0f;
        for (int k = 0; k < K; k++) {
            float xmk = xr[k];
            xsum += xmk;
            size_t base = (size_t)k * (size_t)N;
            for (int n = 0; n < N; n++)
                yr[n] += xmk * (float)int4_unpack_signed(w_packed, base + (size_t)n);
        }

        if (zero_point != 0) {
            float zc = (float)zero_point * xsum;
            for (int n = 0; n < N; n++)
                yr[n] = scale * (yr[n] - zc);
        } else {
            for (int n = 0; n < N; n++)
                yr[n] *= scale;
        }
    }
    return 0;
}

/**
 * Compute y = x @ dequant(w) for NF4 weights, looking each nibble up in the NF4
 * table and scaling by its block's absmax.
 * @param x (const float*)
 * @param w_packed (const uint8_t*)
 * @param scales (const float*)
 * @param num_scales (int)
 * @param block_size (int)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_nf4(const float* x, const uint8_t* w_packed, const float* scales, int num_scales,
                    int block_size, float* y, int M, int K, int N) {
    if (!x || !w_packed || !scales || !y || M <= 0 || K <= 0 || N <= 0 || num_scales <= 0 ||
        block_size <= 0)
        return -1;

    for (int m = 0; m < M; m++) {
        float* yr       = y + (size_t)m * N;
        const float* xr = x + (size_t)m * K;
        memset(yr, 0, (size_t)N * sizeof(float));

        for (int k = 0; k < K; k++) {
            float xmk   = xr[k];
            size_t base = (size_t)k * (size_t)N;
            for (int n = 0; n < N; n++) {
                size_t idx = base + (size_t)n;
                int blk    = (int)(idx / (size_t)block_size);
                if (blk >= num_scales)
                    blk = num_scales - 1;
                yr[n] += xmk * CML_NF4_TABLE[nf4_unpack_index(w_packed, idx)] * scales[blk];
            }
        }
    }
    return 0;
}

/**
 * Derive uint8 affine scale and (non-negative) zero-point from a tensor's
 * [min,max] range over the [0,255] grid.
 * @param tensor (Tensor*)
 * @return (QuantParams)
 */
QuantParams cml_quantize_compute_params_uint8(Tensor* tensor) {
    QuantParams qp = {.scale = 1.0f, .zero_point = 0};
    if (!tensor)
        return qp;
    tensor_ensure_executed(tensor);
    if (!tensor->data)
        return qp;

    float min_val = FLT_MAX, max_val = -FLT_MAX;
    for (size_t i = 0; i < tensor->numel; i++) {
        float v = tensor_get_float(tensor, i);
        if (v < min_val)
            min_val = v;
        if (v > max_val)
            max_val = v;
    }

    if (tensor->numel == 0)
        return qp;
    min_val  = fminf(min_val, 0.0f);
    max_val  = fmaxf(max_val, 0.0f);
    qp.scale = (max_val - min_val) / 255.0f;
    if (qp.scale < 1e-10f)
        qp.scale = 1e-10f;
    qp.zero_point = quantize_clamped(-min_val, qp.scale, 0, 0, 255);
    return qp;
}

/**
 * Quantize a float tensor to uint8, clamping to [0,255]. Rejects params whose
 * zero-point is outside the uint8 grid (likely int8 params).
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @param out_params (QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_uint8(Tensor* tensor, const QuantParams* params, QuantParams* out_params) {
    if (!tensor) {
        LOG_ERROR("cml_quantize_uint8: NULL tensor");
        return NULL;
    }

    tensor_ensure_executed(tensor);
    if (!tensor->data) {
        LOG_ERROR("cml_quantize_uint8: tensor has no data");
        return NULL;
    }

    QuantParams qp;
    if (params) {
        qp = *params;
        if (qp.zero_point < 0 || qp.zero_point > 255) {
            LOG_ERROR("cml_quantize_uint8: zero_point %d is outside the uint8 grid [0,255]; "
                      "these look like int8 params -- use cml_quantize_compute_params_uint8()",
                      qp.zero_point);
            return NULL;
        }
    } else {
        qp = cml_quantize_compute_params_uint8(tensor);
    }

    if (out_params)
        *out_params = qp;

    int* shape = tensor_shape_copy(tensor->shape, tensor->ndim);
    if (!shape)
        return NULL;

    TensorConfig config = {
        .dtype = DTYPE_UINT8, .device = tensor->device, .has_dtype = true, .has_device = true};
    Tensor* quantized = tensor_empty(shape, tensor->ndim, &config);
    cml_free(shape);
    if (!quantized)
        return NULL;

    uint8_t* qdata = (uint8_t*)quantized->data;
    for (size_t i = 0; i < tensor->numel; i++)
        qdata[i] =
            (uint8_t)quantize_clamped(tensor_get_float(tensor, i), qp.scale, qp.zero_point, 0, 255);

    return quantized;
}

/**
 * Reconstruct a float tensor from uint8 data: (q - zero_point) * scale.
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_dequantize_uint8(Tensor* tensor, const QuantParams* params) {
    if (!tensor || !params) {
        LOG_ERROR("cml_dequantize_uint8: NULL tensor or params");
        return NULL;
    }

    tensor_ensure_executed(tensor);
    if (!tensor->data || tensor->dtype != DTYPE_UINT8) {
        LOG_ERROR("cml_dequantize_uint8: tensor has no uint8 data");
        return NULL;
    }

    int* shape = tensor_shape_copy(tensor->shape, tensor->ndim);
    if (!shape)
        return NULL;

    TensorConfig config = {
        .dtype = DTYPE_FLOAT32, .device = tensor->device, .has_dtype = true, .has_device = true};
    Tensor* dequantized = tensor_empty(shape, tensor->ndim, &config);
    cml_free(shape);
    if (!dequantized)
        return NULL;

    uint8_t* qdata = (uint8_t*)tensor->data;
    float* fdata   = (float*)dequantized->data;
    for (size_t i = 0; i < tensor->numel; i++) {
        fdata[i] = ((float)qdata[i] - (float)params->zero_point) * params->scale;
    }

    return dequantized;
}

const float CML_NF4_TABLE[16] = {-1.0f,    -0.6962f, -0.5251f, -0.3949f, -0.2844f, -0.1848f,
                                 -0.0911f, 0.0f,     0.0796f,  0.1609f,  0.2461f,  0.3379f,
                                 0.4407f,  0.5626f,  0.7230f,  1.0f};

/**
 * Index of the NF4 table entry closest to a normalized value in [-1, 1].
 * @param normalized (float)
 * @return (int)
 */
static int nf4_find_nearest(float normalized) {
    int best_idx    = 0;
    float best_dist = fabsf(normalized - CML_NF4_TABLE[0]);
    for (int i = 1; i < 16; i++) {
        float dist = fabsf(normalized - CML_NF4_TABLE[i]);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx  = i;
        }
    }
    return best_idx;
}

/**
 * Quantize a tensor to packed NF4 codes with per-block absmax scales (caller frees scales).
 * @param tensor (Tensor*)
 * @param block_size (int)
 * @param out_scales (float**)
 * @param out_num_scales (int*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_nf4(Tensor* tensor, int block_size, float** out_scales, int* out_num_scales) {
    if (!tensor) {
        LOG_ERROR("cml_quantize_nf4: NULL tensor");
        return NULL;
    }
    if (block_size <= 0) {
        LOG_ERROR("cml_quantize_nf4: block_size must be positive, got %d", block_size);
        return NULL;
    }
    if (!out_scales || !out_num_scales) {
        LOG_ERROR("cml_quantize_nf4: NULL output pointers");
        return NULL;
    }

    tensor_ensure_executed(tensor);
    if (!tensor->data) {
        LOG_ERROR("cml_quantize_nf4: tensor has no data");
        return NULL;
    }

    size_t numel = tensor->numel;
    if (numel == 0) {
        LOG_ERROR("cml_quantize_nf4: tensor has 0 elements");
        return NULL;
    }

    size_t padded_numel = (numel + 1) & ~(size_t)1;
    size_t packed_size  = padded_numel / 2;

    int num_blocks = (int)((numel + (size_t)block_size - 1) / (size_t)block_size);

    float* scales = (float*)cml_calloc((size_t)num_blocks, sizeof(float));
    if (!scales) {
        LOG_ERROR("cml_quantize_nf4: failed to allocate scales");
        return NULL;
    }

    for (int b = 0; b < num_blocks; b++) {
        size_t start = (size_t)b * (size_t)block_size;
        size_t end   = start + (size_t)block_size;
        if (end > numel)
            end = numel;

        float absmax = 0.0f;
        for (size_t i = start; i < end; i++) {
            float av = fabsf(tensor_get_float(tensor, i));
            if (av > absmax)
                absmax = av;
        }
        scales[b] = (absmax < 1e-10f) ? 1e-10f : absmax;
    }

    int packed_shape[1] = {(int)packed_size};
    TensorConfig config = {
        .dtype = DTYPE_UINT8, .device = tensor->device, .has_dtype = true, .has_device = true};
    Tensor* packed = tensor_empty(packed_shape, 1, &config);
    if (!packed) {
        cml_free(scales);
        LOG_ERROR("cml_quantize_nf4: failed to allocate packed tensor");
        return NULL;
    }
    tensor_ensure_executed(packed);
    uint8_t* pdata = (uint8_t*)packed->data;
    memset(pdata, 0, packed_size);

    uint8_t* indices = (uint8_t*)cml_calloc(padded_numel, sizeof(uint8_t));
    if (!indices) {
        cml_free(scales);
        tensor_free(packed);
        LOG_ERROR("cml_quantize_nf4: failed to allocate index buffer");
        return NULL;
    }

    for (size_t i = 0; i < numel; i++) {
        int block_idx    = (int)(i / (size_t)block_size);
        float normalized = tensor_get_float(tensor, i) / scales[block_idx];
        if (normalized > 1.0f)
            normalized = 1.0f;
        if (normalized < -1.0f)
            normalized = -1.0f;
        indices[i] = (uint8_t)nf4_find_nearest(normalized);
    }

    for (size_t i = 0; i < packed_size; i++) {
        pdata[i] = (uint8_t)((indices[2 * i] << 4) | (indices[2 * i + 1] & 0x0F));
    }

    cml_free(indices);

    *out_scales     = scales;
    *out_num_scales = num_blocks;
    return packed;
}

/**
 * Reconstruct a flat float tensor of `original_numel` elements from packed NF4
 * codes and per-block scales.
 * @param nf4_tensor (Tensor*)
 * @param scales (const float*)
 * @param num_scales (int)
 * @param block_size (int)
 * @param original_numel (size_t)
 * @return (Tensor*)
 */
Tensor* cml_dequantize_nf4(Tensor* nf4_tensor, const float* scales, int num_scales, int block_size,
                           size_t original_numel) {
    if (!nf4_tensor || !scales) {
        LOG_ERROR("cml_dequantize_nf4: NULL argument");
        return NULL;
    }
    if (num_scales <= 0 || block_size <= 0 || original_numel == 0) {
        LOG_ERROR("cml_dequantize_nf4: invalid parameters");
        return NULL;
    }

    tensor_ensure_executed(nf4_tensor);
    if (!nf4_tensor->data) {
        LOG_ERROR("cml_dequantize_nf4: tensor has no data");
        return NULL;
    }

    uint8_t* pdata = (uint8_t*)nf4_tensor->data;
    if (original_numel > INT_MAX || nf4_tensor->numel * cml_dtype_size(nf4_tensor->dtype) <
                                        ((original_numel + 1) & ~(size_t)1) / 2) {
        LOG_ERROR("cml_dequantize_nf4: packed tensor too small for %zu elements", original_numel);
        return NULL;
    }

    int out_shape[1]    = {(int)original_numel};
    TensorConfig config = {.dtype      = DTYPE_FLOAT32,
                           .device     = nf4_tensor->device,
                           .has_dtype  = true,
                           .has_device = true};
    Tensor* output      = tensor_empty(out_shape, 1, &config);
    if (!output) {
        LOG_ERROR("cml_dequantize_nf4: failed to allocate output tensor");
        return NULL;
    }
    tensor_ensure_executed(output);
    float* fdata = (float*)output->data;

    size_t padded_numel = (original_numel + 1) & ~(size_t)1;
    size_t packed_size  = padded_numel / 2;

    for (size_t i = 0; i < packed_size; i++) {
        uint8_t byte = pdata[i];
        int idx_hi   = (byte >> 4) & 0x0F;
        int idx_lo   = byte & 0x0F;

        size_t elem0 = 2 * i;
        size_t elem1 = 2 * i + 1;

        if (elem0 < original_numel) {
            int block_idx = (int)(elem0 / (size_t)block_size);
            if (block_idx >= num_scales)
                block_idx = num_scales - 1;
            fdata[elem0] = CML_NF4_TABLE[idx_hi] * scales[block_idx];
        }
        if (elem1 < original_numel) {
            int block_idx = (int)(elem1 / (size_t)block_size);
            if (block_idx >= num_scales)
                block_idx = num_scales - 1;
            fdata[elem1] = CML_NF4_TABLE[idx_lo] * scales[block_idx];
        }
    }

    return output;
}

/**
 * Allocate a QAT activation-range observer in the given mode; `momentum` is
 * only used (and must lie in (0,1]) for the moving-average mode.
 * @param mode (CmlQatObserverMode)
 * @param momentum (float)
 * @return (QatObserver*)
 */
QatObserver* cml_qat_observer_create(CmlQatObserverMode mode, float momentum) {
    if (mode != CML_QAT_OBS_MINMAX && mode != CML_QAT_OBS_MOVING_AVG_MINMAX) {
        LOG_ERROR("cml_qat_observer_create: unknown mode %d", (int)mode);
        return NULL;
    }
    if (mode == CML_QAT_OBS_MOVING_AVG_MINMAX && !(momentum > 0.0f && momentum <= 1.0f)) {
        LOG_ERROR("cml_qat_observer_create: momentum must be in (0, 1], got %f", (double)momentum);
        return NULL;
    }

    QatObserver* obs = (QatObserver*)cml_calloc(1, sizeof(QatObserver));
    if (!obs) {
        LOG_ERROR("cml_qat_observer_create: failed to allocate observer");
        return NULL;
    }
    obs->mode        = mode;
    obs->momentum    = (mode == CML_QAT_OBS_MOVING_AVG_MINMAX) ? momentum : 1.0f;
    obs->running_min = FLT_MAX;
    obs->running_max = -FLT_MAX;
    return obs;
}

/**
 * Free a QAT observer.
 * @param obs (QatObserver*)
 * @return (void)
 */
void cml_qat_observer_free(QatObserver* obs) {
    if (!obs)
        return;
    cml_free(obs);
}

/**
 * Clear an observer's accumulated range so calibration can start over.
 * @param obs (QatObserver*)
 * @return (void)
 */
void cml_qat_observer_reset(QatObserver* obs) {
    if (!obs)
        return;
    obs->running_min = FLT_MAX;
    obs->running_max = -FLT_MAX;
    obs->initialized = false;
    obs->num_updates = 0;
}

/**
 * Fold a tensor's min/max into the observer's running range, either hard
 * min/max or an exponential moving average per its mode. Returns 0 on success.
 * @param obs (QatObserver*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_qat_observer_update(QatObserver* obs, Tensor* tensor) {
    if (!obs || !tensor) {
        LOG_ERROR("cml_qat_observer_update: NULL observer or tensor");
        return -1;
    }
    tensor_ensure_executed(tensor);
    if (!tensor->data || tensor->numel == 0) {
        LOG_ERROR("cml_qat_observer_update: tensor has no data");
        return -1;
    }

    float batch_min = FLT_MAX;
    float batch_max = -FLT_MAX;
    for (size_t i = 0; i < tensor->numel; i++) {
        float v = tensor_get_float(tensor, i);
        if (v < batch_min)
            batch_min = v;
        if (v > batch_max)
            batch_max = v;
    }

    if (!obs->initialized) {
        obs->running_min = batch_min;
        obs->running_max = batch_max;
        obs->initialized = true;
    } else if (obs->mode == CML_QAT_OBS_MINMAX) {
        if (batch_min < obs->running_min)
            obs->running_min = batch_min;
        if (batch_max > obs->running_max)
            obs->running_max = batch_max;
    } else {
        float m          = obs->momentum;
        obs->running_min = (1.0f - m) * obs->running_min + m * batch_min;
        obs->running_max = (1.0f - m) * obs->running_max + m * batch_max;
    }

    obs->num_updates++;
    return 0;
}

/**
 * Symmetric int8 params from an observer's calibrated range; logs and returns a
 * degenerate scale if no update has been seen.
 * @param obs (const QatObserver*)
 * @return (QuantParams)
 */
QuantParams cml_qat_observer_params(const QatObserver* obs) {
    QuantParams params = {.scale = 1e-10f, .zero_point = 0};
    if (!obs || !obs->initialized) {
        LOG_ERROR("cml_qat_observer_params: no calibrated range "
                  "(missing update()?)");
        return params;
    }

    float abs_max     = fmaxf(fabsf(obs->running_min), fabsf(obs->running_max));
    params.scale      = abs_max / 127.0f;
    params.zero_point = 0;
    if (params.scale < 1e-10f)
        params.scale = 1e-10f;
    return params;
}

/**
 * dequant(quant(t)) as a lazy uop composite; intermediates stay owned by the
 * IR context until teardown (same lifetime convention as the VJP builders).
 * @param t (Tensor*)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @return (Tensor*)
 */
static Tensor* qat_fake_quant_composite(Tensor* t, float scale, int32_t zero_point) {
    Tensor* s        = uop_fill(t->shape, t->ndim, scale);
    Tensor* z        = uop_fill(t->shape, t->ndim, (float)zero_point);
    Tensor* scaled   = s ? uop_div(t, s) : NULL;
    Tensor* shifted  = scaled ? uop_add(scaled, z) : NULL;
    Tensor* rounded  = shifted ? uop_round(shifted) : NULL;
    Tensor* clamped  = rounded ? uop_clamp(rounded, -128.0f, 127.0f) : NULL;
    Tensor* centered = clamped ? uop_sub(clamped, z) : NULL;
    Tensor* fq       = centered ? uop_mul(centered, s) : NULL;
    return fq;
}

/**
 * Fake-quantize through the int8 grid with a straight-through gradient; NULL on failure.
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_qat_fake_quant(Tensor* tensor, const QuantParams* params) {
    if (!tensor || !params) {
        LOG_ERROR("cml_qat_fake_quant: NULL tensor or params");
        return NULL;
    }
    if (!(params->scale > 0.0f)) {
        LOG_ERROR("cml_qat_fake_quant: scale must be positive, got %f", (double)params->scale);
        return NULL;
    }
    tensor_ensure_executed(tensor);
    if (!tensor->data) {
        LOG_ERROR("cml_qat_fake_quant: tensor has no data");
        return NULL;
    }

    Tensor* fq = qat_fake_quant_composite(tensor, params->scale, params->zero_point);
    if (!fq)
        return NULL;

    Tensor* corr = uop_sub(fq, tensor);
    if (!corr)
        return NULL;
    Tensor* corr_leaf = tensor_detach(corr);
    if (!corr_leaf) {
        LOG_ERROR("cml_qat_fake_quant: failed to detach correction term");
        return NULL;
    }
    Tensor* out = uop_add(tensor, corr_leaf);
    tensor_free(corr_leaf);
    return out;
}

/**
 * Update `obs` with `tensor`, then fake-quantize using the observed params.
 * @param tensor (Tensor*)
 * @param obs (QatObserver*)
 * @return (Tensor*)
 */
Tensor* cml_qat_fake_quant_observed(Tensor* tensor, QatObserver* obs) {
    if (!tensor || !obs) {
        LOG_ERROR("cml_qat_fake_quant_observed: NULL tensor or observer");
        return NULL;
    }
    if (cml_qat_observer_update(obs, tensor) != 0)
        return NULL;
    QuantParams qp = cml_qat_observer_params(obs);
    return cml_qat_fake_quant(tensor, &qp);
}
