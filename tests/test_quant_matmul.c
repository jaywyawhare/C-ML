#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "tensor/tensor.h"
#include "test_harness.h"
#include "ops/uops.h"
#include "core/quantization.h"
#include "core/gguf_quant.h"

static uint32_t s_rng = 0x1234567u;
/**
 * n uniform values in [lo, hi].
 * @param n (size_t)
 * @param lo (float)
 * @param hi (float)
 * @return (float*) malloc'd
 */
static float* random_data(size_t n, float lo, float hi) {
    float* d = malloc(sizeof(float) * n);
    for (size_t i = 0; i < n; i++)
        d[i] = randf(lo, hi);
    return d;
}

/**
 * Exact hand check of the GEMM primitive with a nonzero zero_point.
 * @return (int)
 */
static int test_gemm_primitive(void) {
    int M = 2, K = 3, N = 2;
    float x[]   = {1, 2, 3, 4, 5, 6};
    int8_t w[]  = {1, -2, 3, 4, -5, 6};
    float scale = 0.5f;
    int32_t zp  = 2;
    float y[4];
    if (cml_qmatmul_affine_int8(x, w, scale, zp, y, M, K, N) != 0)
        return 0;

    for (int m = 0; m < M; m++) {
        float xsum = 0;
        for (int k = 0; k < K; k++)
            xsum += x[m * K + k];
        for (int n = 0; n < N; n++) {
            float acc = 0;
            for (int k = 0; k < K; k++)
                acc += x[m * K + k] * (float)w[k * N + n];
            float expect = scale * (acc - (float)zp * xsum);
            if (fabsf(y[m * N + n] - expect) > 1e-5f)
                return 0;
        }
    }
    return 1;
}

/**
 * An affine-quantized matmul stays within 0.75 * scale * sum|x| of the float result.
 * @param int4 (bool) - quantize to int4 instead of int8
 * @param B (int)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
static int test_end_to_end(bool int4, int B, int M, int K, int N) {
    int R     = B * M;
    float* xd = random_data(R * K, -2.0f, 2.0f);
    float* wd = random_data(K * N, -1.0f, 1.0f);

    Tensor* x  = B > 1 ? tensor_from_data(xd, (int[]){B, M, K}, 3, &cpu_f32)
                       : tensor_from_data(xd, (int[]){M, K}, 2, &cpu_f32);
    Tensor* w  = tensor_from_data(wd, (int[]){K, N}, 2, &cpu_f32);
    Tensor* wq = int4 ? cml_quantize_weight_int4(w) : cml_quantize_weight_int8(w, true);
    if (!wq || wq->quant_type != (int4 ? CML_QUANT_AFFINE_INT4 : CML_QUANT_AFFINE_INT8) ||
        (int4 && (!wq->quant_data || wq->quant_data_bytes != (size_t)(K * N + 1) / 2))) {
        free(xd);
        free(wd);
        return 0;
    }
    float scale = wq->quant_scale;

    Tensor* y = uop_matmul(x, wq);
    tensor_ensure_executed(y);
    if (!y || !y->data || y->numel != (size_t)R * N) {
        free(xd);
        free(wd);
        return 0;
    }
    float* yd = (float*)y->data;

    int ok = 1;
    for (int m = 0; m < R && ok; m++) {
        float xabs = 0;
        for (int k = 0; k < K; k++)
            xabs += fabsf(xd[m * K + k]);
        float bound = 0.5f * scale * xabs + 1e-4f;
        for (int n = 0; n < N; n++) {
            float ref = 0;
            for (int k = 0; k < K; k++)
                ref += xd[m * K + k] * wd[k * N + n];
            if (fabsf(yd[m * N + n] - ref) > bound * 1.5f) {
                ok = 0;
                break;
            }
        }
    }

    free(xd);
    free(wd);
    tensor_free(x);
    tensor_free(w);
    tensor_free(wq);
    tensor_free(y);
    return ok;
}

/**
 * Confirm int8 storage is 4x smaller than the f32 weight it replaces.
 * @return (int)
 */
static int test_memory_footprint(void) {
    int K = 64, N = 128;
    float* wd  = random_data(K * N, -1, 1);
    Tensor* w  = tensor_from_data(wd, (int[]){K, N}, 2, &cpu_f32);
    Tensor* wq = cml_quantize_weight_int8(w, true);
    int ok =
        wq && wq->dtype == DTYPE_INT8 && cml_dtype_size(wq->dtype) * wq->numel == (size_t)K * N;
    free(wd);
    tensor_free(w);
    tensor_free(wq);
    return ok;
}

/**
 * Exact hand check of the packed-int4 GEMM primitive.
 * @return (int)
 */
static int test_int4_gemm_primitive(void) {
    int M = 2, K = 3, N = 2;
    float x[] = {1, 2, 3, 4, 5, 6};
    uint8_t packed[3];
    size_t wn   = 6;
    int vals[6] = {1, -2, 3, 4, -5, 6};
    memset(packed, 0, sizeof(packed));
    for (size_t i = 0; i < wn; i++) {
        uint8_t nib = (uint8_t)((int8_t)vals[i] & 0x0F);
        if ((i & 1) == 0)
            packed[i >> 1] |= (uint8_t)(nib << 4);
        else
            packed[i >> 1] |= nib;
    }
    float scale = 0.5f;
    float y[4];
    if (cml_qmatmul_affine_int4(x, packed, scale, 0, y, M, K, N) != 0)
        return 0;

    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float acc = 0;
            for (int k = 0; k < K; k++)
                acc += x[m * K + k] * (float)vals[k * N + n];
            if (fabsf(y[m * N + n] - scale * acc) > 1e-5f)
                return 0;
        }
    return 1;
}

/**
 * An NF4 matmul equals a plain matmul over the dequantized weights and stays near the f32 result.
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @param block_size (int)
 * @return (int)
 */
static int test_nf4_end_to_end(int M, int K, int N, int block_size) {
    float* xd = random_data(M * K, -2.0f, 2.0f);
    float* wd = random_data(K * N, -1.0f, 1.0f);

    Tensor* x  = tensor_from_data(xd, (int[]){M, K}, 2, &cpu_f32);
    Tensor* w  = tensor_from_data(wd, (int[]){K, N}, 2, &cpu_f32);
    Tensor* wq = cml_quantize_weight_nf4(w, block_size);
    if (!wq || wq->quant_type != CML_QUANT_NF4 || !wq->quant_data ||
        wq->quant_block_size != block_size) {
        free(xd);
        free(wd);
        return 0;
    }

    size_t wn             = (size_t)K * N;
    int num_scales        = (int)((wn + (size_t)block_size - 1) / (size_t)block_size);
    const uint8_t* blob   = (const uint8_t*)wq->quant_data;
    const float* scales   = (const float*)blob;
    const uint8_t* packed = blob + (size_t)num_scales * sizeof(float);

    float* wdq = malloc(sizeof(float) * wn);
    for (size_t i = 0; i < wn; i++) {
        uint8_t b = packed[i >> 1];
        int idx   = (i & 1) ? (b & 0x0F) : (b >> 4);
        int blk   = (int)(i / (size_t)block_size);
        if (blk >= num_scales)
            blk = num_scales - 1;
        wdq[i] = CML_NF4_TABLE[idx] * scales[blk];
    }

    Tensor* y = uop_matmul(x, wq);
    tensor_ensure_executed(y);
    if (!y || !y->data || y->numel != (size_t)M * N) {
        free(xd);
        free(wd);
        free(wdq);
        return 0;
    }
    float* yd = (float*)y->data;

    int ok                  = 1;
    float worst_dequant_gap = 0.0f;
    float max_scale         = 0.0f;
    for (int b = 0; b < num_scales; b++)
        if (scales[b] > max_scale)
            max_scale = scales[b];
    for (int m = 0; m < M && ok; m++) {
        float xabs = 0;
        for (int k = 0; k < K; k++)
            xabs += fabsf(xd[m * K + k]);
        float bound = 0.152f * max_scale * xabs + 1e-3f;
        for (int n = 0; n < N; n++) {
            float ref_q = 0, ref_f = 0;
            for (int k = 0; k < K; k++) {
                ref_q += xd[m * K + k] * wdq[k * N + n];
                ref_f += xd[m * K + k] * wd[k * N + n];
            }
            float d1 = fabsf(yd[m * N + n] - ref_q);
            if (d1 > 1e-3f) {
                ok = 0;
                break;
            }
            float d2 = fabsf(yd[m * N + n] - ref_f);
            if (d2 > worst_dequant_gap)
                worst_dequant_gap = d2;
            if (d2 > bound * 1.5f) {
                ok = 0;
                break;
            }
        }
    }

    free(xd);
    free(wd);
    free(wdq);
    tensor_free(x);
    tensor_free(w);
    tensor_free(wq);
    tensor_free(y);
    return ok;
}

/**
 * Footprint: int4 payload is 8x smaller than the f32 weight it replaces.
 * @return (int)
 */
static int test_int4_memory_footprint(void) {
    int K = 64, N = 128;
    float* wd  = random_data(K * N, -1, 1);
    Tensor* w  = tensor_from_data(wd, (int[]){K, N}, 2, &cpu_f32);
    Tensor* wq = cml_quantize_weight_int4(w);
    int ok     = wq && wq->quant_data_bytes == (size_t)K * N / 2;
    free(wd);
    tensor_free(w);
    tensor_free(wq);
    return ok;
}

/**
 * Random Q4_K weight for N output rows of K inputs, with its dequantized [N, K] copy.
 * @param K int - input dim, multiple of 256
 * @param N int - output dim
 * @param wf float** - receives the dequantized weight (malloc)
 * @return BlockQ4_K* - cml_malloc'd blocks
 */
static BlockQ4_K* random_q4_k(int K, int N, float** wf) {
    size_t nb    = (size_t)N * (size_t)(K / QK_K);
    BlockQ4_K* b = cml_malloc(nb * sizeof(BlockQ4_K));
    uint8_t* raw = (uint8_t*)b;
    for (size_t i = 0; i < nb * sizeof(BlockQ4_K); i++)
        raw[i] = (uint8_t)(randf(0.0f, 256.0f));
    for (size_t i = 0; i < nb; i++) {
        b[i].d    = (uint16_t)(0x2000 | ((uint16_t)randf(0.0f, 1023.0f)));
        b[i].dmin = (uint16_t)(0x1C00 | ((uint16_t)randf(0.0f, 1023.0f)));
    }
    *wf = malloc(sizeof(float) * (size_t)N * (size_t)K);
    gguf_dequantize(GGUF_TENSOR_Q4_K, b, *wf, (size_t)N * (size_t)K);
    return b;
}

/**
 * True when y matches x * wf^T, accumulated in double, to a relative 1e-4.
 * @param x const float* - [M, K]
 * @param wf const float* - [N, K]
 * @param y const float* - [M, N]
 * @param M int
 * @param K int
 * @param N int
 * @return int
 */
static int q4_k_matches(const float* x, const float* wf, const float* y, int M, int K, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double ref = 0, mag = 0;
            for (int k = 0; k < K; k++) {
                ref += (double)x[m * K + k] * wf[(size_t)n * K + k];
                mag += fabs((double)x[m * K + k] * wf[(size_t)n * K + k]);
            }
            if (fabs(y[m * N + n] - ref) > 1e-4 * mag + 1e-6)
                return 0;
        }
    return 1;
}

/**
 * gguf_q4_k_matmul against the dequantized reference, serial and threaded.
 * @param M int
 * @param K int
 * @param N int
 * @return int
 */
static int test_q4_k_kernel(int M, int K, int N) {
    float* wf;
    BlockQ4_K* w = random_q4_k(K, N, &wf);
    float* x     = random_data(M * K, -1.0f, 1.0f);
    float* y     = malloc(sizeof(float) * M * N);
    int ok       = gguf_q4_k_matmul(x, w, y, M, K, N) == 0 && q4_k_matches(x, wf, y, M, K, N);
    cml_free(w);
    free(wf);
    free(x);
    free(y);
    return ok;
}

/**
 * uop_matmul on a [K, N] weight held only as blocks; the weight must stay without f32 data.
 * @param type CMLQuantType
 * @param blocks void* - cml_malloc'd, consumed
 * @param nbytes size_t
 * @param wf float* - dequantized weight, consumed
 * @param M int
 * @param K int
 * @param N int
 * @return int
 */
static int quant_only_matches(CMLQuantType type, void* blocks, size_t nbytes, float* wf, int M,
                              int K, int N) {
    float* xd = random_data(M * K, -1.0f, 1.0f);
    Tensor* x = f32_mat(xd, M, K);
    Tensor* w = tensor_empty((int[]){K, N}, 2, &cpu_f32);
    int ok    = x && w && tensor_ensure_executed(w) == 0;
    if (ok) {
        tensor_release_data(w);
        w->quant_type       = type;
        w->quant_data       = blocks;
        w->quant_data_bytes = nbytes;
        blocks              = NULL;
        Tensor* y           = uop_matmul(x, w);
        ok                  = y && tensor_ensure_executed(y) == 0 && y->data &&
             q4_k_matches(xd, wf, (const float*)y->data, M, K, N) && !w->data;
        tensor_free(y);
    }
    cml_free(blocks);
    tensor_free(x);
    tensor_free(w);
    free(xd);
    free(wf);
    return ok;
}

/**
 * uop_matmul on a quant-only Q4_K [K, N] weight.
 * @param M int
 * @param K int
 * @param N int
 * @return int
 */
static int test_q4_k_quant_only(int M, int K, int N) {
    float* wf;
    BlockQ4_K* blocks = random_q4_k(K, N, &wf);
    return quant_only_matches(CML_QUANT_GGUF_Q4_K, blocks,
                              (size_t)N * (K / QK_K) * sizeof(BlockQ4_K), wf, M, K, N);
}

/**
 * uop_matmul on a quant-only Q8_0 or Q4_0 [K, N] weight.
 * @param type CMLQuantType - CML_QUANT_GGUF_Q8_0 or CML_QUANT_GGUF_Q4_0
 * @param M int
 * @param K int - multiple of 32
 * @param N int
 * @return int
 */
static int test_q_0_quant_only(CMLQuantType type, int M, int K, int N) {
    bool q8      = type == CML_QUANT_GGUF_Q8_0;
    size_t cells = (size_t)N * K, block = q8 ? sizeof(BlockQ8_0) : sizeof(BlockQ4_0);
    size_t nbytes = cells / 32 * block;
    uint8_t* raw  = cml_malloc(nbytes);
    float* wf     = malloc(cells * sizeof(float));
    for (size_t i = 0; i < nbytes; i++)
        raw[i] = (uint8_t)randf(0.0f, 256.0f);
    for (size_t at = 0; at < nbytes; at += block) {
        uint16_t d = (uint16_t)(0x2000 | (uint16_t)randf(0.0f, 1023.0f));
        memcpy(raw + at, &d, sizeof d);
    }
    gguf_dequantize(q8 ? GGUF_TENSOR_Q8_0 : GGUF_TENSOR_Q4_0, raw, wf, cells);
    return quant_only_matches(type, raw, nbytes, wf, M, K, N);
}

int main(void) {
    printf("=== AUDIT #19: affine-int8 + packed int4/NF4 matmul ===\n");
    CHECK("gemm_primitive_exact", test_gemm_primitive());
    CHECK("end_to_end_8x16x8", test_end_to_end(false, 1, 8, 16, 8));
    CHECK("end_to_end_1x64x32", test_end_to_end(false, 1, 1, 64, 32));
    CHECK("end_to_end_17x33x9", test_end_to_end(false, 1, 17, 33, 9));
    CHECK("end_to_end_batched_3x4x16x8", test_end_to_end(false, 3, 4, 16, 8));
    CHECK("memory_footprint_4x", test_memory_footprint());
    CHECK("int4_gemm_primitive_exact", test_int4_gemm_primitive());
    CHECK("int4_end_to_end_8x16x8", test_end_to_end(true, 1, 8, 16, 8));
    CHECK("int4_end_to_end_1x65x33", test_end_to_end(true, 1, 1, 65, 33));
    CHECK("int4_memory_footprint_8x", test_int4_memory_footprint());
    CHECK("nf4_end_to_end_8x16x8_b16", test_nf4_end_to_end(8, 16, 8, 16));
    CHECK("nf4_end_to_end_4x32x16_b64", test_nf4_end_to_end(4, 32, 16, 64));
    CHECK("nf4_end_to_end_2x17x9_b8", test_nf4_end_to_end(2, 17, 9, 8));
    CHECK("q4_k_kernel_1x256x40", test_q4_k_kernel(1, 256, 40));
    CHECK("q4_k_kernel_3x512x33_serial", test_q4_k_kernel(3, 512, 33));
    CHECK("q4_k_kernel_2x1024x96_threaded", test_q4_k_kernel(2, 1024, 96));
    CHECK("q4_k_quant_only_decode_2x512x24", test_q4_k_quant_only(2, 512, 24));
    CHECK("q4_k_quant_only_kernel_9x512x24", test_q4_k_quant_only(9, 512, 24));
    CHECK("q4_k_quant_only_dequant_16x512x24", test_q4_k_quant_only(16, 512, 24));
    CHECK("q8_0_quant_only_1x96x33", test_q_0_quant_only(CML_QUANT_GGUF_Q8_0, 1, 96, 33));
    CHECK("q8_0_quant_only_1x1024x200", test_q_0_quant_only(CML_QUANT_GGUF_Q8_0, 1, 1024, 200));
    CHECK("q8_0_quant_only_20x544x40", test_q_0_quant_only(CML_QUANT_GGUF_Q8_0, 20, 544, 40));
    CHECK("q4_0_quant_only_3x96x33", test_q_0_quant_only(CML_QUANT_GGUF_Q4_0, 3, 96, 33));
    CHECK("q4_0_quant_only_20x544x40", test_q_0_quant_only(CML_QUANT_GGUF_Q4_0, 20, 544, 40));
    return TEST_SUMMARY();
}
