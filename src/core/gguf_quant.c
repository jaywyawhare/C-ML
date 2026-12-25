#include "core/gguf_quant.h"
#include "backend/blas.h"
#include "backend/threadpool.h"
#include "nn/llm_ops.h"
#include "ops/simd_utils.h"
#include "tensor/dtype_convert.h"
#include <string.h>
#include <stdlib.h>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
#include <immintrin.h>
#define DOT_TARGET __attribute__((target("avx2,fma")))
#endif

/**
 * Dequantize Q4_0 blocks: 32 nibbles per block, value = (q - 8) * d.
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q4_0(const void* src, float* dst, size_t num_blocks) {
    const BlockQ4_0* blocks = (const BlockQ4_0*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const float d     = fp16_to_float(blocks[b].d);
        const uint8_t* qs = blocks[b].qs;

        for (int j = 0; j < QK4_0 / 2; j++) {
            const uint8_t byte = qs[j];
            const int lo       = (int)(byte & 0x0Fu);
            const int hi       = (int)(byte >> 4);

            dst[b * QK4_0 + j]             = (float)(lo - 8) * d;
            dst[b * QK4_0 + j + QK4_0 / 2] = (float)(hi - 8) * d;
        }
    }
}

/**
 * Dequantize Q4_1 blocks: 32 nibbles per block, value = q * d + m.
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q4_1(const void* src, float* dst, size_t num_blocks) {
    const BlockQ4_1* blocks = (const BlockQ4_1*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const float d     = fp16_to_float(blocks[b].d);
        const float m     = fp16_to_float(blocks[b].m);
        const uint8_t* qs = blocks[b].qs;

        for (int j = 0; j < QK4_1 / 2; j++) {
            const uint8_t byte = qs[j];
            const int lo       = (int)(byte & 0x0Fu);
            const int hi       = (int)(byte >> 4);

            dst[b * QK4_1 + j]             = (float)lo * d + m;
            dst[b * QK4_1 + j + QK4_1 / 2] = (float)hi * d + m;
        }
    }
}

/**
 * Dequantize Q8_0 blocks: 32 int8 quants per block, value = q * d.
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q8_0(const void* src, float* dst, size_t num_blocks) {
    const BlockQ8_0* blocks = (const BlockQ8_0*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const float d    = fp16_to_float(blocks[b].d);
        const int8_t* qs = blocks[b].qs;

        for (int j = 0; j < QK8_0; j++) {
            dst[b * QK8_0 + j] = (float)qs[j] * d;
        }
    }
}

/**
 * Scales and mins of a K-quant super-block: packed 6-bit values times the block's d and dmin.
 * @param sc_raw (const uint8_t*) - 12 packed bytes
 * @param d (float)
 * @param dmin (float)
 * @param sc (float*) - receives 8 scales
 * @param mn (float*) - receives 8 mins
 * @return (void)
 */
static void unpack_k_scales(const uint8_t* sc_raw, float d, float dmin, float* sc, float* mn) {
    for (int i = 0; i < 4; i++) {
        sc[i] = d * (float)(sc_raw[i] & 0x3Fu);
        mn[i] = dmin * (float)(sc_raw[i + 4] & 0x3Fu);
    }
    for (int i = 4; i < 8; i++) {
        const int j = i - 4;
        sc[i]       = d * (float)((sc_raw[j + 8] & 0x0Fu) | ((sc_raw[j] >> 6) << 4));
        mn[i]       = dmin * (float)((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4));
    }
}

/**
 * Dequantize Q4_K super-blocks to float32 (see the format note above unpack_k_scales).
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q4_k(const void* src, float* dst, size_t num_blocks) {
    const BlockQ4_K* blocks = (const BlockQ4_K*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const BlockQ4_K* blk = &blocks[b];
        float sc[8], mn[8];
        unpack_k_scales(blk->scales, fp16_to_float(blk->d), fp16_to_float(blk->dmin), sc, mn);

        for (int j = 0; j < 4; j++) {
            const uint8_t* q = blk->qs + j * 32;
            const float d1   = sc[2 * j];
            const float m1   = mn[2 * j];
            const float d2   = sc[2 * j + 1];
            const float m2   = mn[2 * j + 1];
            float* y         = dst + b * QK_K + j * 64;
            for (int l = 0; l < 32; l++) {
                y[l]      = (float)(q[l] & 0x0Fu) * d1 - m1;
                y[l + 32] = (float)(q[l] >> 4) * d2 - m2;
            }
        }
    }
}

/**
 * Dequantize Q5_K super-blocks: Q4_K layout plus a high bit per element in qh.
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q5_k(const void* src, float* dst, size_t num_blocks) {
    const BlockQ5_K* blocks = (const BlockQ5_K*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const BlockQ5_K* blk = &blocks[b];
        float sc[8], mn[8];
        unpack_k_scales(blk->scales, fp16_to_float(blk->d), fp16_to_float(blk->dmin), sc, mn);

        for (int j = 0; j < 4; j++) {
            const uint8_t* q = blk->qs + j * 32;
            const float d1   = sc[2 * j];
            const float m1   = mn[2 * j];
            const float d2   = sc[2 * j + 1];
            const float m2   = mn[2 * j + 1];
            const uint8_t u1 = (uint8_t)(1u << (2 * j));
            const uint8_t u2 = (uint8_t)(2u << (2 * j));
            float* y         = dst + b * QK_K + j * 64;
            for (int l = 0; l < 32; l++) {
                y[l]      = (float)((q[l] & 0x0Fu) + ((blk->qh[l] & u1) ? 16 : 0)) * d1 - m1;
                y[l + 32] = (float)((q[l] >> 4) + ((blk->qh[l] & u2) ? 16 : 0)) * d2 - m2;
            }
        }
    }
}

/**
 * Dequantize Q6_K super-blocks: 6-bit quants from ql/qh with int8 sub-block scales.
 * @param src (const void*)
 * @param dst (float*)
 * @param num_blocks (size_t)
 * @return (void)
 */
static void dequantize_q6_k(const void* src, float* dst, size_t num_blocks) {
    const BlockQ6_K* blocks = (const BlockQ6_K*)src;

    for (size_t b = 0; b < num_blocks; b++) {
        const BlockQ6_K* blk = &blocks[b];
        const float d        = fp16_to_float(blk->d);

        for (int h = 0; h < 2; h++) {
            const uint8_t* ql = blk->ql + h * 64;
            const uint8_t* qh = blk->qh + h * 32;
            const int8_t* sc  = blk->scales + h * 8;
            float* y          = dst + b * QK_K + h * 128;
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l]         = d * (float)sc[is + 0] * (float)q1;
                y[l + 32]    = d * (float)sc[is + 2] * (float)q2;
                y[l + 64]    = d * (float)sc[is + 4] * (float)q3;
                y[l + 96]    = d * (float)sc[is + 6] * (float)q4;
            }
        }
    }
}

/**
 * True if the tensor type is one of the supported quantized block formats.
 * @param type (GGUFTensorType)
 * @return (bool)
 */
bool gguf_type_is_quantized(GGUFTensorType type) {
    switch ((int)type) {
    case GGUF_TENSOR_Q4_0:
    case GGUF_TENSOR_Q4_1:
    case GGUF_TENSOR_Q8_0:
    case GGUF_TENSOR_Q4_K:
    case GGUF_TENSOR_Q5_K:
    case GGUF_TENSOR_Q6_K:
        return true;
    default:
        return false;
    }
}

/**
 * Number of elements per quantization block (32 for Q*_0/1, 256 for K-quants); 0 if unknown.
 * @param type (GGUFTensorType)
 * @return (int)
 */
int gguf_quant_block_size(GGUFTensorType type) {
    switch ((int)type) {
    case GGUF_TENSOR_Q4_0:
        return QK4_0;
    case GGUF_TENSOR_Q4_1:
        return QK4_1;
    case GGUF_TENSOR_Q8_0:
        return QK8_0;
    case GGUF_TENSOR_Q4_K:
        return QK_K;
    case GGUF_TENSOR_Q5_K:
        return QK_K;
    case GGUF_TENSOR_Q6_K:
        return QK_K;
    default:
        return 0;
    }
}

/**
 * On-disk byte size of one quantization block for the given type; 0 if unknown.
 * @param type (GGUFTensorType)
 * @return (size_t)
 */
size_t gguf_quant_type_size(GGUFTensorType type) {
    switch ((int)type) {
    case GGUF_TENSOR_Q4_0:
        return sizeof(BlockQ4_0);
    case GGUF_TENSOR_Q4_1:
        return sizeof(BlockQ4_1);
    case GGUF_TENSOR_Q8_0:
        return sizeof(BlockQ8_0);
    case GGUF_TENSOR_Q4_K:
        return sizeof(BlockQ4_K);
    case GGUF_TENSOR_Q5_K:
        return sizeof(BlockQ5_K);
    case GGUF_TENSOR_Q6_K:
        return sizeof(BlockQ6_K);
    default:
        return 0;
    }
}

typedef void (*DequantFn)(const void* src, float* dst, size_t num_blocks);

typedef struct {
    DequantFn fn;
    const uint8_t* src;
    float* dst;
    size_t type_size;
    int block_size;
} DequantJob;

/**
 * Dequantize blocks [start, end) of a DequantJob.
 * @param data void* - DequantJob
 * @param start size_t - first block
 * @param end size_t - one past the last block
 * @return void
 */
static void dequantize_blocks(void* data, size_t start, size_t end) {
    const DequantJob* job = data;
    job->fn(job->src + start * job->type_size, job->dst + start * (size_t)job->block_size,
            end - start);
}

/**
 * Dequantize GGUF blocks to float32, on several threads for large tensors.
 * @param type GGUFTensorType - block format
 * @param src const void* - raw blocks
 * @param dst float* - numel outputs
 * @param numel size_t - element count
 * @return int - 0 on success, -1 for unsupported types or a mis-sized element count
 */
int gguf_dequantize(GGUFTensorType type, const void* src, float* dst, size_t numel) {
    const int block_size = gguf_quant_block_size(type);
    if (!src || !dst || numel == 0 || block_size == 0 || numel % (size_t)block_size != 0)
        return -1;

    DequantFn fn;
    switch ((int)type) {
    case GGUF_TENSOR_Q4_0:
        fn = dequantize_q4_0;
        break;
    case GGUF_TENSOR_Q4_1:
        fn = dequantize_q4_1;
        break;
    case GGUF_TENSOR_Q8_0:
        fn = dequantize_q8_0;
        break;
    case GGUF_TENSOR_Q4_K:
        fn = dequantize_q4_k;
        break;
    case GGUF_TENSOR_Q5_K:
        fn = dequantize_q5_k;
        break;
    case GGUF_TENSOR_Q6_K:
        fn = dequantize_q6_k;
        break;
    default:
        return -1;
    }

    const size_t num_blocks = numel / (size_t)block_size;
    DequantJob job          = {fn, src, dst, gguf_quant_type_size(type), block_size};
    if (numel < ((size_t)1 << 20))
        dequantize_blocks(&job, 0, num_blocks);
    else
        threadpool_parallel_for(NULL, dequantize_blocks, &job, num_blocks);
    return 0;
}

typedef float (*BlockDotFn)(const uint8_t* w, const float* x, const float* xsum, size_t blocks);

#ifdef DOT_TARGET
/**
 * Products of 16 signed bytes and 16 floats, summed into eight lanes.
 * @param q (__m128i)
 * @param x (const float*)
 * @return (__m256)
 */
DOT_TARGET static inline __m256 dot16_avx2(__m128i q, const float* x) {
    __m256 lo  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
    __m256 hi  = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q, q)));
    __m256 acc = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x), _mm256_setzero_ps());
    return _mm256_fmadd_ps(hi, _mm256_loadu_ps(x + 8), acc);
}

/**
 * Add scale times the products of 32 signed bytes and 32 floats to eight lanes.
 * @param acc (__m256)
 * @param scale (float)
 * @param lo (__m128i) - first 16 bytes
 * @param hi (__m128i) - last 16 bytes
 * @param x (const float*)
 * @return (__m256)
 */
DOT_TARGET static inline __m256 dot32_avx2(__m256 acc, float scale, __m128i lo, __m128i hi,
                                           const float* x) {
    __m256 s = _mm256_add_ps(dot16_avx2(lo, x), dot16_avx2(hi, x + 16));
    return _mm256_fmadd_ps(_mm256_set1_ps(scale), s, acc);
}

/**
 * Sum of eight lanes.
 * @param v (__m256)
 * @return (float)
 */
DOT_TARGET static inline float hsum_avx2(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h        = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
}

/**
 * Dot product of Q8_0 blocks and floats.
 * @param w (const uint8_t*)
 * @param x (const float*)
 * @param xsum (const float*) - unused
 * @param blocks (size_t)
 * @return (float)
 */
DOT_TARGET static float dot_q8_0_avx2(const uint8_t* w, const float* x, const float* xsum,
                                      size_t blocks) {
    (void)xsum;
    const BlockQ8_0* b = (const BlockQ8_0*)w;
    __m256 acc         = _mm256_setzero_ps();
    for (size_t i = 0; i < blocks; i++, x += QK8_0) {
        __m128i lo = _mm_loadu_si128((const __m128i*)b[i].qs);
        __m128i hi = _mm_loadu_si128((const __m128i*)(b[i].qs + 16));
        acc        = dot32_avx2(acc, fp16_to_float(b[i].d), lo, hi, x);
    }
    return hsum_avx2(acc);
}

/**
 * Dot product of Q4_0 blocks and floats.
 * @param w (const uint8_t*)
 * @param x (const float*)
 * @param xsum (const float*) - unused
 * @param blocks (size_t)
 * @return (float)
 */
DOT_TARGET static float dot_q4_0_avx2(const uint8_t* w, const float* x, const float* xsum,
                                      size_t blocks) {
    (void)xsum;
    const BlockQ4_0* b  = (const BlockQ4_0*)w;
    const __m128i low   = _mm_set1_epi8(0x0F);
    const __m128i eight = _mm_set1_epi8(8);
    __m256 acc          = _mm256_setzero_ps();
    for (size_t i = 0; i < blocks; i++, x += QK4_0) {
        __m128i q  = _mm_loadu_si128((const __m128i*)b[i].qs);
        __m128i lo = _mm_sub_epi8(_mm_and_si128(q, low), eight);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), low), eight);
        acc        = dot32_avx2(acc, fp16_to_float(b[i].d), lo, hi, x);
    }
    return hsum_avx2(acc);
}

/**
 * Dot product of Q4_K super-blocks and floats.
 * @param w (const uint8_t*)
 * @param x (const float*)
 * @param xsum (const float*) - sum of every 32 elements of x
 * @param blocks (size_t)
 * @return (float)
 */
DOT_TARGET static float dot_q4_k_avx2(const uint8_t* w, const float* x, const float* xsum,
                                      size_t blocks) {
    const BlockQ4_K* b = (const BlockQ4_K*)w;
    const __m128i low  = _mm_set1_epi8(0x0F);
    __m256 acc         = _mm256_setzero_ps();
    for (size_t i = 0; i < blocks; i++, xsum += 8) {
        float sc[8], mn[8];
        unpack_k_scales(b[i].scales, fp16_to_float(b[i].d), fp16_to_float(b[i].dmin), sc, mn);
        acc = _mm256_fnmadd_ps(_mm256_loadu_ps(mn), _mm256_loadu_ps(xsum), acc);
        for (int j = 0; j < 4; j++, x += 64) {
            __m128i q0 = _mm_loadu_si128((const __m128i*)(b[i].qs + j * 32));
            __m128i q1 = _mm_loadu_si128((const __m128i*)(b[i].qs + j * 32 + 16));
            __m128i h0 = _mm_and_si128(_mm_srli_epi16(q0, 4), low);
            __m128i h1 = _mm_and_si128(_mm_srli_epi16(q1, 4), low);
            acc = dot32_avx2(acc, sc[2 * j], _mm_and_si128(q0, low), _mm_and_si128(q1, low), x);
            acc = dot32_avx2(acc, sc[2 * j + 1], h0, h1, x + 32);
        }
    }
    return hsum_avx2(acc);
}
#endif

#define BLOCK_COLUMNS 16
#define BLOCK_GEMM_ROWS 8

typedef struct {
    DequantFn fn;
    BlockDotFn dot;
    size_t block, type_size;
    const float* x;
    const uint8_t* w;
    float* y;
    int m, k, n;
    const float* xsum;
    CMLBlasContext* blas;
} BlockMatmul;

/**
 * Compute output columns [start, end) of a BlockMatmul block by block.
 * @param job (const BlockMatmul*)
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void block_matmul_dots(const BlockMatmul* job, size_t start, size_t end) {
    enum { TILE = 2 * QK_K };
    size_t row = (size_t)job->k / job->block * job->type_size;
    float w[TILE];
    for (size_t ni = start; ni < end; ni++) {
        for (int mi = 0; mi < job->m; mi++)
            job->y[(size_t)mi * job->n + ni] =
                job->dot ? job->dot(job->w + ni * row, job->x + (size_t)mi * job->k,
                                    job->xsum + (size_t)mi * (job->k / 32), job->k / job->block)
                         : 0.0f;
        for (int at = 0; !job->dot && at < job->k; at += TILE) {
            int len = job->k - at < TILE ? job->k - at : TILE;
            job->fn(job->w + ni * row + at / job->block * job->type_size, w, len / job->block);
            for (int mi = 0; mi < job->m; mi++)
                job->y[(size_t)mi * job->n + ni] +=
                    cml_attn_dot(job->x + (size_t)mi * job->k + at, w, len);
        }
    }
}

/**
 * Compute units [start, end) of BLOCK_COLUMNS output columns, by GEMM on expanded rows or by dots.
 * @param data (void*) BlockMatmul
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void block_matmul_task(void* data, size_t start, size_t end) {
    const BlockMatmul* job = data;
    size_t row             = (size_t)job->k / job->block * job->type_size;
    float* w = job->blas ? malloc((size_t)BLOCK_COLUMNS * job->k * sizeof(float)) : NULL;
    for (size_t u = start; u < end; u++) {
        size_t c0 = u * BLOCK_COLUMNS, c1 = c0 + BLOCK_COLUMNS;
        if (c1 > (size_t)job->n)
            c1 = (size_t)job->n;
        if (!w) {
            block_matmul_dots(job, c0, c1);
            continue;
        }
        job->fn(job->w + c0 * row, w, (c1 - c0) * (size_t)job->k / job->block);
        cml_blas_sgemm_ld(job->blas,
                          &(CMLGemm){job->x, w, job->y + c0, job->m, (int)(c1 - c0), job->k, job->k,
                                     job->k, job->n, 1.0f, 0.0f, false, true});
    }
    free(w);
}

/**
 * Check a BlockMatmul and run it, on the thread pool when it is large; 0, or -1 on failure.
 * @param job (BlockMatmul) - format, operands and sizes; the rest is filled in here
 * @return (int)
 */
static int block_matmul_run(BlockMatmul job) {
    if (!job.x || !job.w || !job.y || job.m <= 0 || job.k <= 0 || job.n <= 0 ||
        job.k % (int)job.block != 0)
        return -1;
    CMLBlasContext* blas = job.m >= BLOCK_GEMM_ROWS ? cml_blas_get_context() : NULL;
    if (blas && blas->initialized && cml_blas_serial_begin(blas))
        job.blas = blas;
    size_t sums = (size_t)job.m * (job.k / 32);
    float* xsum = job.dot && !job.blas ? calloc(sums, sizeof(float)) : NULL;
    if (!xsum)
        job.dot = NULL;
    for (size_t i = 0; xsum && i < sums * 32; i++)
        xsum[i / 32] += job.x[i];
    job.xsum = xsum;
    cpu_parallel(block_matmul_task, &job, ((size_t)job.n + BLOCK_COLUMNS - 1) / BLOCK_COLUMNS,
                 (size_t)job.m * job.k * job.n);
    if (job.blas)
        cml_blas_serial_end(blas);
    free(xsum);
    return 0;
}

#ifdef DOT_TARGET
#define BLOCK_DOT(name) (cpu_has_fma() ? name##_avx2 : NULL)
#else
#define BLOCK_DOT(name) NULL
#endif

/**
 * Compute y[m,n] = x[m,k] * W^T for Q8_0 weights without expanding them; 0, or -1 on bad dims.
 * @param x (const float*)
 * @param w_q8 (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int) - a multiple of 32
 * @param n (int)
 * @return (int)
 */
int gguf_q8_0_matmul(const float* x, const void* w_q8, float* y, int m, int k, int n) {
    return block_matmul_run((BlockMatmul){dequantize_q8_0, BLOCK_DOT(dot_q8_0), QK8_0,
                                          sizeof(BlockQ8_0), x, w_q8, y, m, k, n, NULL, NULL});
}

/**
 * Compute y[m,n] = x[m,k] * W^T for Q4_0 weights without expanding them; 0, or -1 on bad dims.
 * @param x (const float*)
 * @param w_q4 (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int) - a multiple of 32
 * @param n (int)
 * @return (int)
 */
int gguf_q4_0_matmul(const float* x, const void* w_q4, float* y, int m, int k, int n) {
    return block_matmul_run((BlockMatmul){dequantize_q4_0, BLOCK_DOT(dot_q4_0), QK4_0,
                                          sizeof(BlockQ4_0), x, w_q4, y, m, k, n, NULL, NULL});
}

/**
 * Compute y[m,n] = x[m,k] * W^T for Q4_K weights without expanding them; 0, or -1 on bad dims.
 * @param x (const float*)
 * @param w_q4k (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int) - a multiple of 256
 * @param n (int)
 * @return (int)
 */
int gguf_q4_k_matmul(const float* x, const void* w_q4k, float* y, int m, int k, int n) {
    return block_matmul_run((BlockMatmul){dequantize_q4_k, BLOCK_DOT(dot_q4_k), QK_K,
                                          sizeof(BlockQ4_K), x, w_q4k, y, m, k, n, NULL, NULL});
}
