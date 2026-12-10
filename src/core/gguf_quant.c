#include "core/gguf_quant.h"
#include "tensor/dtype_convert.h"
#include <string.h>
#include <stdlib.h>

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
 * Q4_K: 256-element super-blocks of 4-bit quants with packed 6-bit sub-block scales and mins.
 */
/**
 * Unpack the 12-byte packed 6-bit sub-block scales and mins used by K-quants.
 * @param sc_raw (const uint8_t*)
 * @param sc (uint8_t*)
 * @param mn (uint8_t*)
 * @return (void)
 */
static void unpack_k_scales(const uint8_t* sc_raw, uint8_t* sc, uint8_t* mn) {
    for (int i = 0; i < 4; i++) {
        sc[i] = sc_raw[i] & 0x3Fu;
        mn[i] = sc_raw[i + 4] & 0x3Fu;
    }
    for (int i = 4; i < 8; i++) {
        const int j = i - 4;
        sc[i]       = (uint8_t)((sc_raw[j + 8] & 0x0Fu) | ((sc_raw[j] >> 6) << 4));
        mn[i]       = (uint8_t)((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4));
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
        const BlockQ4_K* blk  = &blocks[b];
        const float d         = fp16_to_float(blk->d);
        const float dmin      = fp16_to_float(blk->dmin);
        const uint8_t* sc_raw = blk->scales;

        uint8_t sc[8];
        uint8_t mn[8];
        unpack_k_scales(sc_raw, sc, mn);

        for (int j = 0; j < 4; j++) {
            const uint8_t* q = blk->qs + j * 32;
            const float d1   = d * (float)sc[2 * j];
            const float m1   = dmin * (float)mn[2 * j];
            const float d2   = d * (float)sc[2 * j + 1];
            const float m2   = dmin * (float)mn[2 * j + 1];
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
        const BlockQ5_K* blk  = &blocks[b];
        const float d         = fp16_to_float(blk->d);
        const float dmin      = fp16_to_float(blk->dmin);
        const uint8_t* sc_raw = blk->scales;

        uint8_t sc[8];
        uint8_t mn[8];
        unpack_k_scales(sc_raw, sc, mn);

        for (int j = 0; j < 4; j++) {
            const uint8_t* q = blk->qs + j * 32;
            const float d1   = d * (float)sc[2 * j];
            const float m1   = dmin * (float)mn[2 * j];
            const float d2   = d * (float)sc[2 * j + 1];
            const float m2   = dmin * (float)mn[2 * j + 1];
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

/**
 * Dispatch to the per-type dequantizer; numel must be a multiple of the block size.
 * Returns -1 for unsupported types or a mis-sized element count.
 * @param type (GGUFTensorType)
 * @param src (const void*)
 * @param dst (float*)
 * @param numel (size_t)
 * @return (int)
 */
int gguf_dequantize(GGUFTensorType type, const void* src, float* dst, size_t numel) {
    if (!src || !dst || numel == 0) {
        return -1;
    }

    const int block_size = gguf_quant_block_size(type);
    if (block_size == 0) {
        return -1;
    }

    if (numel % (size_t)block_size != 0) {
        return -1;
    }

    const size_t num_blocks = numel / (size_t)block_size;

    switch ((int)type) {
    case GGUF_TENSOR_Q4_0:
        dequantize_q4_0(src, dst, num_blocks);
        break;
    case GGUF_TENSOR_Q4_1:
        dequantize_q4_1(src, dst, num_blocks);
        break;
    case GGUF_TENSOR_Q8_0:
        dequantize_q8_0(src, dst, num_blocks);
        break;
    case GGUF_TENSOR_Q4_K:
        dequantize_q4_k(src, dst, num_blocks);
        break;
    case GGUF_TENSOR_Q5_K:
        dequantize_q5_k(src, dst, num_blocks);
        break;
    case GGUF_TENSOR_Q6_K:
        dequantize_q6_k(src, dst, num_blocks);
        break;
    default:
        return -1;
    }

    return 0;
}

/**
 * y[m,n] = x[m,k] * W^T where W is Q8_0-quantized (dequantized on the fly per block),
 * avoiding a full dense expansion of the weights; -1 on bad dims.
 * @param x (const float*)
 * @param w_q8 (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @return (int)
 */
int gguf_q8_0_matmul(const float* x, const void* w_q8, float* y, int m, int k, int n) {
    if (!x || !w_q8 || !y || m <= 0 || k <= 0 || n <= 0 || (k % QK8_0) != 0)
        return -1;

    const BlockQ8_0* blocks = (const BlockQ8_0*)w_q8;
    const int kb            = k / QK8_0;

    memset(y, 0, (size_t)m * (size_t)n * sizeof(float));
    for (int mi = 0; mi < m; mi++) {
        for (int ni = 0; ni < n; ni++) {
            float acc = 0.0f;
            for (int b = 0; b < kb; b++) {
                const BlockQ8_0* blk = &blocks[ni * kb + b];
                const float d        = fp16_to_float(blk->d);
                for (int q = 0; q < QK8_0; q++) {
                    const int kk = b * QK8_0 + q;
                    acc += x[mi * k + kk] * d * (float)blk->qs[q];
                }
            }
            y[mi * n + ni] = acc;
        }
    }
    return 0;
}

/**
 * y[m,n] = x[m,k] * W^T where W is Q4_0-quantized (nibbles dequantized on the fly
 * as (q-8)*d); -1 on bad dims.
 * @param x (const float*)
 * @param w_q4 (const void*)
 * @param y (float*)
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @return (int)
 */
int gguf_q4_0_matmul(const float* x, const void* w_q4, float* y, int m, int k, int n) {
    if (!x || !w_q4 || !y || m <= 0 || k <= 0 || n <= 0 || (k % QK4_0) != 0)
        return -1;

    const BlockQ4_0* blocks = (const BlockQ4_0*)w_q4;
    const int kb            = k / QK4_0;

    memset(y, 0, (size_t)m * (size_t)n * sizeof(float));
    for (int mi = 0; mi < m; mi++) {
        for (int ni = 0; ni < n; ni++) {
            float acc = 0.0f;
            for (int b = 0; b < kb; b++) {
                const BlockQ4_0* blk = &blocks[ni * kb + b];
                const float d        = fp16_to_float(blk->d);
                for (int q = 0; q < QK4_0; q++) {
                    const int kk = b * QK4_0 + q;
                    const int q4 =
                        q < QK4_0 / 2 ? (blk->qs[q] & 0x0F) : (blk->qs[q - QK4_0 / 2] >> 4);
                    const float wv = d * ((float)q4 - 8.0f);
                    acc += x[mi * k + kk] * wv;
                }
            }
            y[mi * n + ni] = acc;
        }
    }
    return 0;
}
