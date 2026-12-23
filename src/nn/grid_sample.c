#include "nn/grid_sample.h"

#include <math.h>
#include <string.h>

#include "alloc/cml_allocator.h"
#include "cml.h"
#include "tensor/numeric_internal.h"

Tensor* cml_affine_grid(Tensor* theta, int N, int H, int W, bool align_corners) {
    if (!theta || theta->ndim != 3 || theta->shape[0] != N || theta->shape[1] != 2 ||
        theta->shape[2] != 3 || H <= 0 || W <= 0)
        return NULL;

    int hw           = H * W;
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = theta->device, .has_dtype = true, .has_device = true};
    int bt_sh[2] = {3, hw};
    Tensor* bt   = cml_zeros(bt_sh, 2, &cfg);
    if (!bt)
        return NULL;
    float* b = (float*)tensor_data_ptr(bt);
    for (int y = 0; y < H; y++) {
        float gy = (H == 1)        ? 0.0f
                   : align_corners ? (2.0f * y / (H - 1) - 1.0f)
                                   : ((2.0f * y + 1.0f) / H - 1.0f);
        for (int x = 0; x < W; x++) {
            float gx      = (W == 1)        ? 0.0f
                            : align_corners ? (2.0f * x / (W - 1) - 1.0f)
                                            : ((2.0f * x + 1.0f) / W - 1.0f);
            int p         = y * W + x;
            b[0 * hw + p] = gx;
            b[1 * hw + p] = gy;
            b[2 * hw + p] = 1.0f;
        }
    }

    int tf_sh[2] = {N * 2, 3};
    Tensor* tf   = cml_reshape(theta, tf_sh, 2);
    Tensor* mm   = cml_matmul(tf, bt);
    int m_sh[3]  = {N, 2, hw};
    Tensor* m3   = cml_reshape(mm, m_sh, 3);
    Tensor* mt   = cml_transpose(m3, 1, 2);
    int g_sh[4]  = {N, H, W, 2};
    return cml_reshape(mt, g_sh, 4);
}

/**
 * Map a normalized coordinate in [-1,1] to a source pixel index.
 * @param c (float)
 * @param size (int)
 * @param align_corners (bool)
 * @return (float)
 */
static float unnormalize(float c, int size, bool align_corners) {
    return align_corners ? (c + 1.0f) * 0.5f * (size - 1) : ((c + 1.0f) * size - 1.0f) * 0.5f;
}

typedef struct {
    CMLGridSampleMode mode;
    CMLGridPadMode padding;
    bool align_corners;
} GridOpts;

typedef struct {
    long at[4];
    float w[4], dx[4], dy[4];
} GridCorners;

/**
 * Source pixels read by one grid location with their weights and the weights' derivatives with
 * respect to the grid's normalized x and y; `at` is -1 for a pixel that reads as zero.
 * @param g (const double*) normalized (x, y)
 * @param H (int)
 * @param W (int)
 * @param o (const GridOpts*)
 * @return (GridCorners)
 */
static GridCorners grid_corners(const double* g, int H, int W, const GridOpts* o) {
    GridCorners c = {0};
    float fx      = unnormalize((float)g[0], W, o->align_corners);
    float fy      = unnormalize((float)g[1], H, o->align_corners);
    float sx      = 0.5f * (float)(o->align_corners ? W - 1 : W);
    float sy      = 0.5f * (float)(o->align_corners ? H - 1 : H);
    fx            = fminf(fmaxf(fx, -2.0f), (float)W + 1.0f);
    fy            = fminf(fmaxf(fy, -2.0f), (float)H + 1.0f);
    bool nearest  = o->mode == CML_GRID_NEAREST;
    int x0        = (int)(nearest ? nearbyintf(fx) : floorf(fx));
    int y0        = (int)(nearest ? nearbyintf(fy) : floorf(fy));
    float ax      = nearest ? 0.0f : fx - (float)x0;
    float ay      = nearest ? 0.0f : fy - (float)y0;
    for (int k = 0; k < 4; k++) {
        int x = x0 + (k & 1), y = y0 + (k >> 1);
        float wx = k & 1 ? ax : 1.0f - ax, wy = k >> 1 ? ay : 1.0f - ay;
        if (o->padding == CML_GRID_PAD_BORDER) {
            x = x < 0 ? 0 : (x > W - 1 ? W - 1 : x);
            y = y < 0 ? 0 : (y > H - 1 ? H - 1 : y);
        }
        c.at[k] = x < 0 || x >= W || y < 0 || y >= H ? -1 : (long)y * W + x;
        c.w[k]  = wx * wy;
        c.dx[k] = nearest ? 0.0f : (k & 1 ? sx : -sx) * wy;
        c.dy[k] = nearest ? 0.0f : (k >> 1 ? sy : -sy) * wx;
    }
    return c;
}

/**
 * Host forward of grid_sample over {input, grid}.
 * @param ctx (CMLAutogradContext*)
 * @param in (Tensor**)
 * @param n (int)
 * @param user (void*) GridOpts
 * @return (Tensor*)
 */
static Tensor* grid_sample_forward(CMLAutogradContext* ctx, Tensor** in, int n, void* user) {
    Tensor *input = in[0], *grid = in[1];
    int C = input->shape[1], H = input->shape[2], W = input->shape[3];
    int shape[4]     = {input->shape[0], C, grid->shape[1], grid->shape[2]};
    size_t per       = (size_t)shape[2] * shape[3];
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = input->device, .has_dtype = true, .has_device = true};
    Tensor* out = tensor_empty(shape, 4, &cfg);
    double *src = num_load(input), *g = num_load(grid);
    float* dst = out ? tensor_data_ptr(out) : NULL;
    if (!src || !g || !dst) {
        cml_free(src);
        cml_free(g);
        tensor_free(out);
        return NULL;
    }
    for (int b = 0; b < shape[0]; b++)
        for (size_t p = 0; p < per; p++) {
            GridCorners k = grid_corners(g + ((size_t)b * per + p) * 2, H, W, user);
            for (int c = 0; c < C; c++) {
                size_t plane = (size_t)b * C + c;
                double v     = 0.0;
                for (int i = 0; i < 4; i++)
                    v += k.at[i] < 0 ? 0.0 : src[plane * H * W + (size_t)k.at[i]] * k.w[i];
                dst[plane * per + p] = (float)v;
            }
        }
    cml_free(src);
    cml_free(g);
    cml_autograd_ctx_save(ctx, in, n);
    return out;
}

/**
 * Host backward of grid_sample.
 * @param ctx (CMLAutogradContext*)
 * @param grad (Tensor*)
 * @param grads (Tensor**)
 * @param n (int)
 * @param user (void*) GridOpts
 * @return (void)
 */
static void grid_sample_backward(CMLAutogradContext* ctx, Tensor* grad, Tensor** grads, int n,
                                 void* user) {
    Tensor** in   = cml_autograd_ctx_saved(ctx, &n);
    Tensor *input = in[0], *grid = in[1];
    int C = input->shape[1], H = input->shape[2], W = input->shape[3];
    size_t per    = (size_t)grid->shape[1] * grid->shape[2];
    double* gin   = cml_calloc(input->numel + 1, sizeof(double));
    double* ggrid = cml_calloc(grid->numel + 1, sizeof(double));
    double *up = num_load(grad), *src = num_load(input), *g = num_load(grid);
    if (gin && ggrid && up && src && g) {
        for (int b = 0; b < input->shape[0]; b++)
            for (size_t p = 0; p < per; p++) {
                size_t at     = ((size_t)b * per + p) * 2;
                GridCorners k = grid_corners(g + at, H, W, user);
                for (int c = 0; c < C; c++) {
                    size_t plane = (size_t)b * C + c;
                    for (int i = 0; i < 4; i++) {
                        if (k.at[i] < 0)
                            continue;
                        size_t px = plane * H * W + (size_t)k.at[i];
                        gin[px] += up[plane * per + p] * k.w[i];
                        ggrid[at] += up[plane * per + p] * src[px] * k.dx[i];
                        ggrid[at + 1] += up[plane * per + p] * src[px] * k.dy[i];
                    }
                }
            }
        grads[0] = num_store(gin, input->shape, 4, input);
        grads[1] = num_store(ggrid, grid->shape, 4, grid);
    }
    cml_free(gin);
    cml_free(ggrid);
    cml_free(up);
    cml_free(src);
    cml_free(g);
}

Tensor* cml_grid_sample(Tensor* input, Tensor* grid, CMLGridSampleMode mode, CMLGridPadMode padding,
                        bool align_corners) {
    if (!input || !grid || input->ndim != 4 || grid->ndim != 4 ||
        grid->shape[0] != input->shape[0] || grid->shape[3] != 2 || input->shape[2] <= 0 ||
        input->shape[3] <= 0 || input->dtype != DTYPE_FLOAT32 || grid->dtype != DTYPE_FLOAT32)
        return NULL;
    static const GridOpts opts[2][2][2] = {{{{CML_GRID_BILINEAR, CML_GRID_PAD_ZEROS, false},
                                             {CML_GRID_BILINEAR, CML_GRID_PAD_ZEROS, true}},
                                            {{CML_GRID_BILINEAR, CML_GRID_PAD_BORDER, false},
                                             {CML_GRID_BILINEAR, CML_GRID_PAD_BORDER, true}}},
                                           {{{CML_GRID_NEAREST, CML_GRID_PAD_ZEROS, false},
                                             {CML_GRID_NEAREST, CML_GRID_PAD_ZEROS, true}},
                                            {{CML_GRID_NEAREST, CML_GRID_PAD_BORDER, false},
                                             {CML_GRID_NEAREST, CML_GRID_PAD_BORDER, true}}}};
    const GridOpts* o =
        &opts[mode == CML_GRID_NEAREST][padding == CML_GRID_PAD_BORDER][align_corners];
    return num_host_op(grid_sample_forward, grid_sample_backward, (Tensor*[]){input, grid}, 2,
                       (void*)o);
}
