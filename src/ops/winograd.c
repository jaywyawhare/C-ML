/* Winograd convolution: F(2x2,3x3) and F(4x4,3x3) variants.
 * F(2x2,3x3): 4x4 tiles -> 2x2 output (~2.25x speedup).
 * F(4x4,3x3): 6x6 tiles -> 4x4 output (~4x speedup).
 * Ref: Lavin & Gray, "Fast Algorithms for Convolutional Neural Networks" */

#include "ops/winograd.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/* Static transform matrices for F(2x2, 3x3)
 * tile_size = 4, output_tile = 2, kernel = 3 */

/* G: weight transform matrix (4x3) */
static const float G_2x2[4][3] = {
    {1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}};

/* B^T: input transform matrix (4x4) */
static const float BT_2x2[4][4] = {{1, 0, -1, 0}, {0, 1, 1, 0}, {0, -1, 1, 0}, {0, 1, 0, -1}};

/* A^T: output transform matrix (2x4) */
static const float AT_2x2[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};

/* Static transform matrices for F(4x4, 3x3)
 * tile_size = 6, output_tile = 4, kernel = 3 */

/* G: weight transform matrix (6x3) */
static const float G_4x4[6][3] = {{1.0f / 4.0f, 0.0f, 0.0f},
                                  {-1.0f / 6.0f, -1.0f / 6.0f, -1.0f / 6.0f},
                                  {-1.0f / 6.0f, 1.0f / 6.0f, -1.0f / 6.0f},
                                  {1.0f / 24.0f, 1.0f / 12.0f, 1.0f / 6.0f},
                                  {1.0f / 24.0f, -1.0f / 12.0f, 1.0f / 6.0f},
                                  {0.0f, 0.0f, 1.0f}};

/* B^T: input transform matrix (6x6) */
static const float BT_4x4[6][6] = {{4, 0, -5, 0, 1, 0},  {0, -4, -4, 1, 1, 0}, {0, 4, -4, -1, 1, 0},
                                   {0, -2, -1, 2, 1, 0}, {0, 2, -1, -2, 1, 0}, {0, 4, 0, -5, 0, 1}};

/* A^T: output transform matrix (4x6) */
static const float AT_4x4[4][6] = {
    {1, 1, 1, 1, 1, 0}, {0, 1, -1, 2, -2, 0}, {0, 1, 1, 4, 4, 0}, {0, 1, -1, 8, -8, 1}};

/**
 * Naive row-major matrix multiply C(m x n) = A(m x k) * B(k x n) for small transforms.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param m (int)
 * @param k (int)
 * @param n (int)
 * @return (void)
 */
static void mat_mul_small(const float* A, const float* B, float* C, int m, int k, int n) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int p = 0; p < k; p++) {
                sum += A[i * k + p] * B[p * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}

/**
 * Chained multiply D = (A * B) * C via a caller-supplied `tmp` scratch buffer.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (const float*)
 * @param D (float*)
 * @param m (int)
 * @param k1 (int)
 * @param k2 (int)
 * @param n (int)
 * @param tmp (float*)
 * @return (void)
 */
static void mat_mul_triple(const float* A, const float* B, const float* C, float* D, int m, int k1,
                           int k2, int n, float* tmp) {
    mat_mul_small(A, B, tmp, m, k1, k2);
    mat_mul_small(tmp, C, D, m, k2, n);
}

/**
 * Transpose A(m x n) into B(n x m), row-major.
 * @param A (const float*)
 * @param B (float*)
 * @param m (int)
 * @param n (int)
 * @return (void)
 */
static void mat_transpose(const float* A, float* B, int m, int n) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            B[j * m + i] = A[i * n + j];
        }
    }
}

/**
 * Copy a `tile_size` x `tile_size` patch out of `src`, zero-padding out-of-bounds positions.
 * @param src (const float*)
 * @param tile (float*)
 * @param tile_row (int)
 * @param tile_col (int)
 * @param src_h (int)
 * @param src_w (int)
 * @param pad_h (int)
 * @param pad_w (int)
 * @param tile_size (int)
 * @return (void)
 */
static void extract_tile(const float* src, float* tile, int tile_row, int tile_col, int src_h,
                         int src_w, int pad_h, int pad_w, int tile_size) {
    for (int i = 0; i < tile_size; i++) {
        int r = tile_row + i - pad_h;
        for (int j = 0; j < tile_size; j++) {
            int c = tile_col + j - pad_w;
            if (r >= 0 && r < src_h && c >= 0 && c < src_w) {
                tile[i * tile_size + j] = src[r * src_w + c];
            } else {
                tile[i * tile_size + j] = 0.0f;
            }
        }
    }
}

/**
 * V = B^T * d * B
 * @param BT_flat (const float*)
 * @param B_flat (const float*)
 * @param tile (const float*)
 * @param V (float*)
 * @param ts (int)
 * @param tmp (float*)
 * @return (void)
 */
static void transform_input_tile(const float* BT_flat, const float* B_flat, const float* tile,
                                 float* V, int ts, float* tmp) {
    mat_mul_triple(BT_flat, tile, B_flat, V, ts, ts, ts, ts, tmp);
}

/**
 * Y = A^T * M * A
 * @param AT_flat (const float*)
 * @param A_flat (const float*)
 * @param M (const float*)
 * @param Y (float*)
 * @param out_tile (int)
 * @param ts (int)
 * @param tmp (float*)
 * @return (void)
 */
static void transform_output_tile(const float* AT_flat, const float* A_flat, const float* M,
                                  float* Y, int out_tile, int ts, float* tmp) {
    mat_mul_triple(AT_flat, M, A_flat, Y, out_tile, ts, ts, out_tile, tmp);
}

/**
 * Accumulate an `out_tile` x `out_tile` result into `dst`, clipping at the output borders.
 * @param dst (float*)
 * @param tile (const float*)
 * @param out_row (int)
 * @param out_col (int)
 * @param dst_h (int)
 * @param dst_w (int)
 * @param out_tile (int)
 * @return (void)
 */
static void write_output_tile(float* dst, const float* tile, int out_row, int out_col, int dst_h,
                              int dst_w, int out_tile) {
    for (int i = 0; i < out_tile; i++) {
        int r = out_row + i;
        if (r >= dst_h)
            break;
        for (int j = 0; j < out_tile; j++) {
            int c = out_col + j;
            if (c >= dst_w)
                break;
            dst[r * dst_w + c] += tile[i * out_tile + j];
        }
    }
}

/**
 * Copy a 2-D static transform matrix into a flat row-major buffer.
 * @param src (const float*)
 * @param dst (float*)
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
static void flatten_G(const float* src, float* dst, int rows, int cols) {
    memcpy(dst, src, (size_t)rows * cols * sizeof(float));
}

/**
 * True only for 3x3, stride-1, dilation-1 convolutions (the shapes Winograd supports here).
 * @param kernel_h (int)
 * @param kernel_w (int)
 * @param stride_h (int)
 * @param stride_w (int)
 * @param dilation_h (int)
 * @param dilation_w (int)
 * @return (bool)
 */
bool winograd_applicable(int kernel_h, int kernel_w, int stride_h, int stride_w, int dilation_h,
                         int dilation_w) {
    return (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 &&
            dilation_w == 1);
}

/**
 * Pick F(2x2,3x3) for small spatial sizes (h<=8 or w<=8), else F(4x4,3x3).
 * @param height (int)
 * @param width (int)
 * @return (WinogradConfig)
 */
/**
 * Cost heuristic for Winograd vs direct conv on a given shape. F(2,3) needs ~16
 * multiplies per 2x2 output tile vs 36 for direct, a 2.25x arithmetic win, but
 * pays input/weight/output transforms whose cost scales with channels. It wins
 * once there is enough work to amortise those transforms: at least a few
 * channels each way, a spatial size that yields several tiles, and total
 * arithmetic past a floor. Tiny or thin convs fall back to direct.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param height (int)
 * @param width (int)
 * @return (bool)
 */
bool winograd_beneficial(int in_channels, int out_channels, int height, int width) {
    if (in_channels < 4 || out_channels < 4)
        return false; /* too few channels to amortise the weight transform */
    if (height < 4 || width < 4)
        return false; /* fewer than a tile's worth of spatial work */
    long work = (long)in_channels * out_channels * height * width;
    return work >= 4096; /* enough total arithmetic to beat the transform cost */
}

WinogradConfig winograd_select_variant(int height, int width) {
    WinogradConfig cfg;
    cfg.kernel_size = 3;

    /* For small spatial dimensions (h <= 8 or w <= 8) use F(2x2,3x3).
     * Otherwise use F(4x4,3x3) which amortises transform overhead
     * across larger output tiles. */
    if (height <= 8 || width <= 8) {
        cfg.variant     = WINOGRAD_F2x2_3x3;
        cfg.tile_size   = 4;
        cfg.output_tile = 2;
    } else {
        cfg.variant     = WINOGRAD_F4x4_3x3;
        cfg.tile_size   = 6;
        cfg.output_tile = 4;
    }
    return cfg;
}

/**
 * U[oc][ic] = G * g * G^T for each filter g[3x3]
 * @param weight (const float*)
 * @param out_channels (int)
 * @param in_channels (int)
 * @param config (const WinogradConfig*)
 * @param transformed (float*)
 * @return (int)
 */
int winograd_transform_weight(const float* weight, int out_channels, int in_channels,
                              const WinogradConfig* config, float* transformed) {
    if (!weight || !config || !transformed)
        return -1;

    int ts = config->tile_size;   /* 4 or 6 */
    int ks = config->kernel_size; /* 3      */

    float G_flat[6 * 3];
    float GT_flat[3 * 6];

    if (config->variant == WINOGRAD_F2x2_3x3) {
        flatten_G(&G_2x2[0][0], G_flat, 4, 3);
        mat_transpose(G_flat, GT_flat, 4, 3); /* GT is 3x4 */
    } else {
        flatten_G(&G_4x4[0][0], G_flat, 6, 3);
        mat_transpose(G_flat, GT_flat, 6, 3); /* GT is 3x6 */
    }

    float tmp[6 * 3];

    for (int oc = 0; oc < out_channels; oc++) {
        for (int ic = 0; ic < in_channels; ic++) {
            const float* g = weight + ((size_t)oc * in_channels + ic) * ks * ks;
            float* U       = transformed + ((size_t)oc * in_channels + ic) * ts * ts;

            /* U = G * g * G^T */
            mat_mul_triple(G_flat, g, GT_flat, U, ts, ks, ks, ts, tmp);
        }
    }

    return 0;
}

/**
 * Full grouped Winograd conv2d: transforms weights and input tiles, does the element-wise
 * product in the transform domain, inverse-transforms, adds bias, and writes `output`.
 * Returns 0 on success or -1 on bad args / allocation failure.
 * @param input (const float*)
 * @param weight (const float*)
 * @param bias (const float*)
 * @param output (float*)
 * @param batch (int)
 * @param in_channels (int)
 * @param out_channels (int)
 * @param height (int)
 * @param width (int)
 * @param padding_h (int)
 * @param padding_w (int)
 * @param groups (int)
 * @param config (const WinogradConfig*)
 * @return (int)
 */
int winograd_conv2d(const float* input, const float* weight, const float* bias, float* output,
                    int batch, int in_channels, int out_channels, int height, int width,
                    int padding_h, int padding_w, int groups, const WinogradConfig* config) {
    if (!input || !weight || !output || !config)
        return -1;
    if (groups < 1)
        return -1;
    if (in_channels % groups != 0 || out_channels % groups != 0)
        return -1;

    int ts       = config->tile_size;   /* 4 or 6 */
    int out_tile = config->output_tile; /* 2 or 4 */
    int ks       = config->kernel_size; /* 3      */

    int out_h = height + 2 * padding_h - ks + 1;
    int out_w = width + 2 * padding_w - ks + 1;

    if (out_h <= 0 || out_w <= 0)
        return -1;

    int tiles_h = (out_h + out_tile - 1) / out_tile;
    int tiles_w = (out_w + out_tile - 1) / out_tile;

    int in_channels_per_group  = in_channels / groups;
    int out_channels_per_group = out_channels / groups;

    size_t U_size = (size_t)out_channels * in_channels_per_group * ts * ts;
    float* U      = (float*)cml_malloc(U_size * sizeof(float));
    if (!U)
        return -1;

    {
        float G_flat[6 * 3];
        float GT_flat[3 * 6];
        float tmp_w[6 * 3];

        if (config->variant == WINOGRAD_F2x2_3x3) {
            flatten_G(&G_2x2[0][0], G_flat, 4, 3);
            mat_transpose(G_flat, GT_flat, 4, 3);
        } else {
            flatten_G(&G_4x4[0][0], G_flat, 6, 3);
            mat_transpose(G_flat, GT_flat, 6, 3);
        }

        for (int g = 0; g < groups; g++) {
            for (int oc_g = 0; oc_g < out_channels_per_group; oc_g++) {
                int oc = g * out_channels_per_group + oc_g;
                for (int ic_g = 0; ic_g < in_channels_per_group; ic_g++) {
                    int ic = g * in_channels_per_group + ic_g;

                    const float* kern = weight + ((size_t)oc * in_channels + ic) * ks * ks;
                    float* u_ptr      = U + ((size_t)oc * in_channels_per_group + ic_g) * ts * ts;

                    mat_mul_triple(G_flat, kern, GT_flat, u_ptr, ts, ks, ks, ts, tmp_w);
                }
            }
        }
    }

    float BT_flat[6 * 6];
    float B_flat[6 * 6];
    float AT_flat[4 * 6];
    float A_flat[6 * 4];

    if (config->variant == WINOGRAD_F2x2_3x3) {
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                BT_flat[i * 4 + j] = BT_2x2[i][j];
        mat_transpose(BT_flat, B_flat, 4, 4);

        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 4; j++)
                AT_flat[i * 4 + j] = AT_2x2[i][j];
        mat_transpose(AT_flat, A_flat, 2, 4);
    } else {
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                BT_flat[i * 6 + j] = BT_4x4[i][j];
        mat_transpose(BT_flat, B_flat, 6, 6);

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 6; j++)
                AT_flat[i * 6 + j] = AT_4x4[i][j];
        mat_transpose(AT_flat, A_flat, 4, 6);
    }

    size_t ts2 = (size_t)ts * ts;
    size_t ot2 = (size_t)out_tile * out_tile;

    float* tile_buf = (float*)cml_malloc(ts2 * sizeof(float));
    float* V_buf    = (float*)cml_malloc(ts2 * sizeof(float));
    float* Y_buf    = (float*)cml_malloc(ot2 * sizeof(float));
    float* tmp1     = (float*)cml_malloc(ts2 * sizeof(float));
    float* acc_buf  = (float*)cml_malloc(ts2 * sizeof(float));

    if (!tile_buf || !V_buf || !Y_buf || !tmp1 || !acc_buf) {
        cml_free(U);
        cml_free(tile_buf);
        cml_free(V_buf);
        cml_free(Y_buf);
        cml_free(tmp1);
        cml_free(acc_buf);
        return -1;
    }

    size_t output_size = (size_t)batch * out_channels * out_h * out_w;
    memset(output, 0, output_size * sizeof(float));

    for (int b = 0; b < batch; b++) {
        for (int g = 0; g < groups; g++) {
            int ic_start = g * in_channels_per_group;
            int oc_start = g * out_channels_per_group;

            for (int oc_g = 0; oc_g < out_channels_per_group; oc_g++) {
                int oc = oc_start + oc_g;

                float* out_plane = output + ((size_t)b * out_channels + oc) * out_h * out_w;

                for (int th = 0; th < tiles_h; th++) {
                    for (int tw = 0; tw < tiles_w; tw++) {
                        int tile_row = th * out_tile;
                        int tile_col = tw * out_tile;

                        memset(acc_buf, 0, ts2 * sizeof(float));

                        for (int ic_g = 0; ic_g < in_channels_per_group; ic_g++) {
                            int ic = ic_start + ic_g;

                            const float* in_plane =
                                input + ((size_t)b * in_channels + ic) * height * width;

                            extract_tile(in_plane, tile_buf, tile_row, tile_col, height, width,
                                         padding_h, padding_w, ts);

                            transform_input_tile(BT_flat, B_flat, tile_buf, V_buf, ts, tmp1);

                            const float* u_ptr =
                                U + ((size_t)oc * in_channels_per_group + ic_g) * ts * ts;

                            for (int idx = 0; idx < (int)ts2; idx++) {
                                acc_buf[idx] += V_buf[idx] * u_ptr[idx];
                            }
                        }

                        transform_output_tile(AT_flat, A_flat, acc_buf, Y_buf, out_tile, ts, tmp1);

                        int out_row = th * out_tile;
                        int out_col = tw * out_tile;
                        write_output_tile(out_plane, Y_buf, out_row, out_col, out_h, out_w,
                                          out_tile);
                    }
                }

                if (bias) {
                    float b_val    = bias[oc];
                    int plane_size = out_h * out_w;
                    for (int idx = 0; idx < plane_size; idx++) {
                        out_plane[idx] += b_val;
                    }
                }
            }
        }
    }

    cml_free(U);
    cml_free(tile_buf);
    cml_free(V_buf);
    cml_free(Y_buf);
    cml_free(tmp1);
    cml_free(acc_buf);

    return 0;
}
