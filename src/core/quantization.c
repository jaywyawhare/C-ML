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
#include "backend/threadpool.h"

/**
 * Quantize n floats to round(x / scale) + zero_point clamped to the 256 integers from lo.
 * @param x (const float*)
 * @param n (size_t)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param lo (int32_t)
 * @param out (uint8_t*)
 * @return (void)
 */
static void quantize_span(const float* x, size_t n, float scale, int32_t zero_point, int32_t lo,
                          uint8_t* restrict out) {
    const float zero = (float)zero_point, low = (float)lo, high = (float)(lo + 255);
    for (size_t i = 0; i < n; i++) {
        float v = x[i] / scale, even = rintf(v), step = copysignf(1.0f, v);
        float q = even + (v - even == 0.5f * step ? step : 0.0f) + zero;
        q       = q >= low ? q : low;
        q       = q > high ? high : q;
        out[i]  = (uint8_t)(int32_t)q;
    }
}

/**
 * Elements of an executed tensor as contiguous floats, borrowed when it already stores them so.
 * @param t (Tensor*)
 * @param owned (float**) receives the buffer to cml_free, or NULL
 * @return (const float*)
 */
static const float* float_view(Tensor* t, float** owned) {
    *owned = NULL;
    if (t->dtype == DTYPE_FLOAT32 && t->is_contiguous)
        return (const float*)t->data + t->storage_offset;
    *owned = cml_malloc((t->numel + 1) * sizeof(float));
    for (size_t i = 0; *owned && i < t->numel; i++)
        (*owned)[i] = tensor_get_float(t, i);
    return *owned;
}

/**
 * Smallest and largest value; FLT_MAX and -FLT_MAX when there is none.
 * @param x (const float*)
 * @param n (size_t)
 * @param min_val (float*)
 * @param max_val (float*)
 * @return (void)
 */
static void value_range(const float* x, size_t n, float* min_val, float* max_val) {
    enum { LANES = 16 };
    float lo[LANES], hi[LANES];
    for (int l = 0; l < LANES; l++) {
        lo[l] = FLT_MAX;
        hi[l] = -FLT_MAX;
    }
    for (size_t i = 0; i < n; i += LANES) {
        int len = n - i < LANES ? (int)(n - i) : LANES;
        for (int l = 0; l < len; l++) {
            lo[l] = x[i + l] < lo[l] ? x[i + l] : lo[l];
            hi[l] = x[i + l] > hi[l] ? x[i + l] : hi[l];
        }
    }
    *min_val = lo[0];
    *max_val = hi[0];
    for (int l = 1; l < LANES; l++) {
        *min_val = lo[l] < *min_val ? lo[l] : *min_val;
        *max_val = hi[l] > *max_val ? hi[l] : *max_val;
    }
}

/**
 * Value range of an executed tensor; false when it cannot be read.
 * @param t (Tensor*)
 * @param min_val (float*)
 * @param max_val (float*)
 * @return (bool)
 */
static bool tensor_range(Tensor* t, float* min_val, float* max_val) {
    float* owned;
    const float* x = float_view(t, &owned);
    if (x)
        value_range(x, t->numel, min_val, max_val);
    cml_free(owned);
    return x != NULL;
}

/**
 * Largest magnitude, 0 when there is none.
 * @param x (const float*)
 * @param n (size_t)
 * @return (float)
 */
static float range_absmax(const float* x, size_t n) {
    float lo, hi;
    value_range(x, n, &lo, &hi);
    float absmax = fmaxf(fabsf(lo), fabsf(hi));
    return lo > hi ? 0.0f : absmax;
}

/**
 * Uninitialized tensor with the shape and device of like but its own dtype.
 * @param like (Tensor*)
 * @param dtype (DType)
 * @return (Tensor*)
 */
static Tensor* empty_like(Tensor* like, DType dtype) {
    TensorConfig config = {
        .dtype = dtype, .device = like->device, .has_dtype = true, .has_device = true};
    return tensor_empty(like->shape, like->ndim, &config);
}

/**
 * Write every element quantized to 8 bits into a fresh buffer; false when the tensor is unreadable.
 * @param t (Tensor*)
 * @param qp (QuantParams)
 * @param lo (int32_t) -128 for int8, 0 for uint8
 * @param out (uint8_t*)
 * @return (bool)
 */
static bool quantize_bytes(Tensor* t, QuantParams qp, int32_t lo, uint8_t* out) {
    float* owned;
    const float* x = float_view(t, &owned);
    if (x)
        quantize_span(x, t->numel, qp.scale, qp.zero_point, lo, out);
    cml_free(owned);
    return x != NULL;
}

/**
 * Compute int8 scale and zero point from a tensor's range; symmetric gives zero point 0.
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

    float min_val, max_val;
    if (tensor->numel == 0 || !tensor_range(tensor, &min_val, &max_val))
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

    Tensor* quantized = empty_like(tensor, DTYPE_INT8);
    if (!quantized)
        return NULL;

    if (!quantize_bytes(tensor, qp, -128, quantized->data)) {
        tensor_free(quantized);
        return NULL;
    }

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

    Tensor* dequantized = empty_like(tensor, DTYPE_FLOAT32);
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
 * Quantize a weight to an int8 tensor that carries its scale and zero point; NULL on error.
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

    Tensor* q = empty_like(weight, DTYPE_INT8);
    if (!q)
        return NULL;
    tensor_ensure_executed(q);
    if (!q->data || !quantize_bytes(weight, qp, -128, q->data)) {
        tensor_free(q);
        return NULL;
    }

    q->quant_type       = CML_QUANT_AFFINE_INT8;
    q->quant_scale      = qp.scale;
    q->quant_zero_point = qp.zero_point;
    return q;
}

const float CML_NF4_TABLE[16] = {-1.0f,    -0.6962f, -0.5251f, -0.3949f, -0.2844f, -0.1848f,
                                 -0.0911f, 0.0f,     0.0796f,  0.1609f,  0.2461f,  0.3379f,
                                 0.4407f,  0.5626f,  0.7230f,  1.0f};

/**
 * Finish a quantized matmul row: y = scale * (y - zero_point * xsum).
 * @param y (float*)
 * @param n (int)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param xsum (float)
 * @return (void)
 */
static inline void rescale_row(float* y, int n, float scale, int32_t zero_point, float xsum) {
    if (zero_point != 0) {
        float zc = (float)zero_point * xsum;
        for (int i = 0; i < n; i++)
            y[i] = scale * (y[i] - zc);
    } else {
        for (int i = 0; i < n; i++)
            y[i] *= scale;
    }
}

typedef struct {
    const float* x;
    const void* w;
    float* y;
    int M, K, N, bits;
    float scale;
    int32_t zero_point;
    const float* scales;
    int num_scales, block_size;
} QuantMatmul;

/**
 * Unpack n 4-bit codes from flat position start; the high nibble holds the even position.
 * @param w (const void*)
 * @param start (size_t)
 * @param n (int)
 * @param out (uint8_t*)
 * @return (void)
 */
static void unpack_nibbles(const void* w, size_t start, int n, uint8_t* restrict out) {
    const uint8_t* p = (const uint8_t*)w + (start >> 1);
    if ((start & 1) && n > 0) {
        *out++ = *p++ & 0x0F;
        n--;
    }
    for (int i = 0; i < n / 2; i++) {
        out[2 * i]     = p[i] >> 4;
        out[2 * i + 1] = p[i] & 0x0F;
    }
    if (n & 1)
        out[n - 1] = p[n / 2] >> 4;
}

/**
 * Pack codes, starting at an even flat position, two to a byte.
 * @param codes (const uint8_t*)
 * @param n (size_t)
 * @param packed (uint8_t*)
 * @return (void)
 */
static void pack_nibbles(const uint8_t* restrict codes, size_t n, uint8_t* restrict packed) {
    for (size_t i = 0; i < n / 2; i++)
        packed[i] = (uint8_t)(codes[2 * i] << 4 | codes[2 * i + 1]);
    if (n & 1)
        packed[n / 2] = (uint8_t)(codes[n - 1] << 4);
}

/**
 * Add x times a row of int8 weights to y.
 * @param y (float*)
 * @param w (const int8_t*)
 * @param x (float)
 * @param n (int)
 * @return (void)
 */
static void add_int8_row(float* restrict y, const int8_t* restrict w, float x, int n) {
    for (int i = 0; i < n; i++)
        y[i] += x * (float)w[i];
}

/**
 * Compute output columns [start, end) of a QuantMatmul, expanding one tile of a weight row at once.
 * @param data (void*) QuantMatmul
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void qmatmul_cols(void* data, size_t start, size_t end) {
    const QuantMatmul* job = data;
    enum { TILE = 1024 };
    uint8_t codes[TILE];
    float w[TILE], block[TILE];
    for (size_t lo = start; lo < end; lo += TILE) {
        int len = end - lo < TILE ? (int)(end - lo) : TILE;
        for (int m = 0; m < job->M; m++)
            memset(job->y + (size_t)m * job->N + lo, 0, (size_t)len * sizeof(float));
        for (int k = 0; k < job->K; k++) {
            size_t at = (size_t)k * job->N + lo;
            if (job->bits == 8) {
                const int8_t* row = (const int8_t*)job->w + at;
                for (int m = 0; m < job->M; m++)
                    add_int8_row(job->y + (size_t)m * job->N + lo, row,
                                 job->x[(size_t)m * job->K + k], len);
                continue;
            }
            unpack_nibbles(job->w, at, len, codes);
            for (int n = 0; n < len; n++)
                w[n] = job->scales ? CML_NF4_TABLE[codes[n]] : (float)((codes[n] ^ 8) - 8);
            for (int n = 0; job->scales && n < len;) {
                size_t blk  = (at + n) / (size_t)job->block_size;
                size_t stop = (blk + 1) * (size_t)job->block_size - at;
                float scale =
                    job->scales[blk < (size_t)job->num_scales ? blk : (size_t)job->num_scales - 1];
                for (; n < len && (size_t)n < stop; n++)
                    block[n] = scale;
            }
            for (int m = 0; m < job->M; m++) {
                float* restrict y = job->y + (size_t)m * job->N + lo;
                float x           = job->x[(size_t)m * job->K + k];
                for (int n = 0; !job->scales && n < len; n++)
                    y[n] += x * w[n];
                for (int n = 0; job->scales && n < len; n++)
                    y[n] += x * w[n] * block[n];
            }
        }
        for (int m = 0; !job->scales && m < job->M; m++) {
            float xsum = 0.0f;
            for (int k = 0; k < job->K; k++)
                xsum += job->x[(size_t)m * job->K + k];
            rescale_row(job->y + (size_t)m * job->N + lo, len, job->scale, job->zero_point, xsum);
        }
    }
}

/**
 * Check a quantized product and run it, on the thread pool when it is large.
 * @param job (QuantMatmul) scales is NULL for affine weights
 * @return (int) 0, or -1 on bad arguments
 */
static int qmatmul_run(QuantMatmul job) {
    if (!job.x || !job.w || !job.y || job.M <= 0 || job.K <= 0 || job.N <= 0)
        return -1;
    size_t work = (size_t)job.M * job.K * job.N;
    cpu_parallel(qmatmul_cols, &job, (size_t)job.N, job.bits == 8 ? work / 64 : work);
    return 0;
}

/**
 * Compute y[M,N] = x[M,K] * w[K,N] for int8 affine weights; 0 on success, -1 on bad args.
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
    return qmatmul_run((QuantMatmul){.x          = x,
                                     .w          = w,
                                     .y          = y,
                                     .M          = M,
                                     .K          = K,
                                     .N          = N,
                                     .bits       = 8,
                                     .scale      = scale,
                                     .zero_point = zero_point});
}

/**
 * NF4 scale of each block, its largest magnitude or 1e-10, and the nearest table code per element.
 * @param t (Tensor*)
 * @param block_size (int)
 * @param scales (float*) one per block
 * @param packed (uint8_t*) two codes to a byte
 * @return (bool) false when the tensor is unreadable
 */
static bool nf4_encode(Tensor* t, int block_size, float* scales, uint8_t* packed) {
    enum { TILE = 256 };
    float* owned;
    const float* x = float_view(t, &owned);
    uint8_t* codes = cml_malloc(t->numel + 1);
    for (size_t at = 0, b = 0; x && codes && at < t->numel; at += (size_t)block_size, b++) {
        size_t end   = t->numel - at < (size_t)block_size ? t->numel : at + (size_t)block_size;
        float absmax = range_absmax(x + at, end - at);
        scales[b]    = (absmax < 1e-10f) ? 1e-10f : absmax;
        for (size_t lo = at; lo < end; lo += TILE) {
            int len = end - lo < TILE ? (int)(end - lo) : TILE;
            float v[TILE], best[TILE];
            int code[TILE] = {0};
            for (int i = 0; i < len; i++) {
                v[i]    = x[lo + i] / scales[b];
                v[i]    = v[i] > 1.0f ? 1.0f : v[i];
                v[i]    = v[i] < -1.0f ? -1.0f : v[i];
                best[i] = fabsf(v[i] - CML_NF4_TABLE[0]);
            }
            for (int c = 1; c < 16; c++)
                for (int i = 0; i < len; i++) {
                    float dist = fabsf(v[i] - CML_NF4_TABLE[c]);
                    code[i]    = dist < best[i] ? c : code[i];
                    best[i]    = dist < best[i] ? dist : best[i];
                }
            for (int i = 0; i < len; i++)
                codes[lo + i] = (uint8_t)code[i];
        }
    }
    bool ok = x && codes;
    if (ok)
        pack_nibbles(codes, t->numel, packed);
    cml_free(codes);
    cml_free(owned);
    return ok;
}

/**
 * Quantize a weight to packed symmetric int4, kept in quant_data of a tensor of the same shape.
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

    size_t numel = weight->numel, packed_size = (numel + 1) / 2;
    float* owned;
    const float* x  = float_view(weight, &owned);
    uint8_t* codes  = (uint8_t*)cml_malloc(numel);
    uint8_t* packed = (uint8_t*)cml_malloc(packed_size);
    float scale     = x ? range_absmax(x, numel) / 8.0f : 0.0f;
    if (scale < 1e-10f)
        scale = 1e-10f;
    for (size_t i = 0; x && codes && i < numel; i++) {
        float qf = x[i] / scale;
        qf       = qf >= -8.0f ? qf : -8.0f;
        qf       = qf > 7.0f ? 7.0f : qf;
        codes[i] = (uint8_t)((int32_t)rintf(qf) & 0x0F);
    }
    bool ok = x && codes && packed;
    if (ok)
        pack_nibbles(codes, numel, packed);
    cml_free(codes);
    cml_free(owned);
    if (!ok) {
        cml_free(packed);
        LOG_ERROR("cml_quantize_weight_int4: failed to encode weight");
        return NULL;
    }

    Tensor* q = empty_like(weight, DTYPE_FLOAT32);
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
 * Quantize a weight to NF4 with one scale per block, stored as scales then codes in quant_data.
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

    Tensor* q =
        nf4_encode(weight, block_size, scales, packed) ? empty_like(weight, DTYPE_FLOAT32) : NULL;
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
 * Compute y[M,N] = x[M,K] * w[K,N] for packed int4 weights; 0 on success, -1 on bad args.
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
    return qmatmul_run((QuantMatmul){.x          = x,
                                     .w          = w_packed,
                                     .y          = y,
                                     .M          = M,
                                     .K          = K,
                                     .N          = N,
                                     .bits       = 4,
                                     .scale      = scale,
                                     .zero_point = zero_point});
}

/**
 * Compute y[M,N] = x[M,K] * w[K,N] for NF4 weights; 0 on success, -1 on bad args.
 * @param x (const float*)
 * @param w_packed (const uint8_t*)
 * @param scales (const float*) - one per block of block_size weights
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
    if (!scales || num_scales <= 0 || block_size <= 0)
        return -1;
    return qmatmul_run((QuantMatmul){.x          = x,
                                     .w          = w_packed,
                                     .y          = y,
                                     .M          = M,
                                     .K          = K,
                                     .N          = N,
                                     .bits       = 4,
                                     .scales     = scales,
                                     .num_scales = num_scales,
                                     .block_size = block_size});
}

/**
 * Compute uint8 scale and zero point (0 to 255) from a tensor's value range.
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

    float min_val, max_val;
    if (tensor->numel == 0 || !tensor_range(tensor, &min_val, &max_val))
        return qp;
    min_val  = fminf(min_val, 0.0f);
    max_val  = fmaxf(max_val, 0.0f);
    qp.scale = (max_val - min_val) / 255.0f;
    if (qp.scale < 1e-10f)
        qp.scale = 1e-10f;
    min_val = -min_val;
    uint8_t zero_point;
    quantize_span(&min_val, 1, qp.scale, 0, 0, &zero_point);
    qp.zero_point = zero_point;
    return qp;
}

/**
 * Quantize a tensor to uint8; NULL on error or if the zero point is outside [0, 255].
 * @param tensor (Tensor*)
 * @param params (const QuantParams*) - NULL computes them from the tensor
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

    Tensor* quantized = empty_like(tensor, DTYPE_UINT8);
    if (!quantized)
        return NULL;

    if (!quantize_bytes(tensor, qp, 0, quantized->data)) {
        tensor_free(quantized);
        return NULL;
    }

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

    Tensor* dequantized = empty_like(tensor, DTYPE_FLOAT32);
    if (!dequantized)
        return NULL;

    uint8_t* qdata = (uint8_t*)tensor->data;
    float* fdata   = (float*)dequantized->data;
    for (size_t i = 0; i < tensor->numel; i++) {
        fdata[i] = ((float)qdata[i] - (float)params->zero_point) * params->scale;
    }

    return dequantized;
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
    if (!pdata || !nf4_encode(tensor, block_size, scales, pdata)) {
        cml_free(scales);
        tensor_free(packed);
        LOG_ERROR("cml_quantize_nf4: failed to encode tensor");
        return NULL;
    }

    *out_scales     = scales;
    *out_num_scales = num_blocks;
    return packed;
}

/**
 * Expand packed NF4 codes and block scales to a flat float tensor of original_numel elements.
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
 * Create a quantization range observer; NULL on bad arguments or OOM.
 * @param mode (CmlQatObserverMode)
 * @param momentum (float) - in (0, 1], used only by the moving-average mode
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
 * Update the observer's running min and max from a tensor; 0 on success, -1 on error.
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

    float batch_min, batch_max;
    if (!tensor_range(tensor, &batch_min, &batch_max))
        return -1;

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
 * Return symmetric int8 params for the observed range; scale is 1e-10 if nothing was observed.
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
 * Quantize to int8 and back as a lazy graph; the IR context owns the intermediates.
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
