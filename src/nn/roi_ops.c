#include "nn/roi_ops.h"
#include "autograd/custom_function.h"
#include "ops/uops.h"
#include "alloc/cml_allocator.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define ROI_MAX_LEVELS 16
#define ROI_META_HEAD 8

typedef struct {
    int N, C, S, out_h, out_w, ratio, aligned, levels;
    int H[ROI_MAX_LEVELS], W[ROI_MAX_LEVELS], off[ROI_MAX_LEVELS];
    float scale[ROI_MAX_LEVELS];
} RoiGeom;

/**
 * Bilinear taps of one H x W plane at (y, x) with torchvision roi_align border rules.
 * @param H (int)
 * @param W (int)
 * @param y (float)
 * @param x (float)
 * @param idx (int*) [4] plane offsets
 * @param w (float*) [4] weights
 * @return (int) 0 when the sample lies outside [-1, H] x [-1, W] and contributes nothing
 */
static int bilinear_taps(int H, int W, float y, float x, int* idx, float* w) {
    if (y < -1.0f || y > (float)H || x < -1.0f || x > (float)W)
        return 0;
    if (y <= 0.0f)
        y = 0.0f;
    if (x <= 0.0f)
        x = 0.0f;
    int y0 = (int)y, x0 = (int)x, y1, x1;
    if (y0 >= H - 1) {
        y1 = y0 = H - 1;
        y       = (float)y0;
    } else {
        y1 = y0 + 1;
    }
    if (x0 >= W - 1) {
        x1 = x0 = W - 1;
        x       = (float)x0;
    } else {
        x1 = x0 + 1;
    }
    float ly = y - (float)y0, lx = x - (float)x0, hy = 1.0f - ly, hx = 1.0f - lx;
    idx[0] = y0 * W + x0;
    idx[1] = y0 * W + x1;
    idx[2] = y1 * W + x0;
    idx[3] = y1 * W + x1;
    w[0]   = hy * hx;
    w[1]   = hy * lx;
    w[2]   = ly * hx;
    w[3]   = ly * lx;
    return 1;
}

/**
 * RoIAlign of one RoI row (batch, x1, y1, x2, y2, level) over flat features [N, C, S]: writes the
 * pooled [C, out_h, out_w] block to @p out, or, with @p grad_out, scatters it into @p grad_in.
 * @param g (const RoiGeom*)
 * @param r (const float*)
 * @param feat (const float*)
 * @param out (float*)
 * @param grad_out (const float*)
 * @param grad_in (float*)
 * @return (void)
 */
static void roi_align_one(const RoiGeom* g, const float* r, const float* feat, float* out,
                          const float* grad_out, float* grad_in) {
    int b = (int)r[0], l = (int)r[5], H = g->H[l], W = g->W[l];
    float scale = g->scale[l], offset = g->aligned ? 0.5f : 0.0f;
    float x1 = r[1] * scale - offset, y1 = r[2] * scale - offset;
    float rw = r[3] * scale - offset - x1, rh = r[4] * scale - offset - y1;
    if (!g->aligned) {
        rw = fmaxf(rw, 1.0f);
        rh = fmaxf(rh, 1.0f);
    }
    float bin_h = rh / (float)g->out_h, bin_w = rw / (float)g->out_w;
    int gh      = g->ratio > 0 ? g->ratio : (int)ceilf(rh / (float)g->out_h);
    int gw      = g->ratio > 0 ? g->ratio : (int)ceilf(rw / (float)g->out_w);
    float count = (float)(gh * gw > 1 ? gh * gw : 1);
    int idx[4];
    float w[4];
    for (int c = 0; c < g->C; c++) {
        size_t plane = ((size_t)b * g->C + c) * g->S + g->off[l];
        size_t bin0  = (size_t)c * g->out_h * g->out_w;
        for (int ph = 0; ph < g->out_h; ph++) {
            for (int pw = 0; pw < g->out_w; pw++) {
                size_t o  = bin0 + (size_t)ph * g->out_w + pw;
                float acc = 0.0f, go = grad_out ? grad_out[o] : 0.0f;
                for (int iy = 0; iy < gh; iy++) {
                    float y = y1 + ph * bin_h + ((float)iy + 0.5f) * bin_h / (float)gh;
                    for (int ix = 0; ix < gw; ix++) {
                        float x = x1 + pw * bin_w + ((float)ix + 0.5f) * bin_w / (float)gw;
                        if (!bilinear_taps(H, W, y, x, idx, w))
                            continue;
                        if (grad_in) {
                            for (int t = 0; t < 4; t++)
                                grad_in[plane + idx[t]] += go * w[t] / count;
                        } else {
                            acc += w[0] * feat[plane + idx[0]] + w[1] * feat[plane + idx[1]] +
                                   w[2] * feat[plane + idx[2]] + w[3] * feat[plane + idx[3]];
                        }
                    }
                }
                if (out)
                    out[o] = acc / count;
            }
        }
    }
}

/**
 * Decode the geometry stored in a RoIAlign meta tensor.
 * @param meta (Tensor*)
 * @param g (RoiGeom*)
 * @return (int)
 */
static int geom_read(Tensor* meta, RoiGeom* g) {
    const float* m = meta ? (const float*)tensor_data_ptr(meta) : NULL;
    if (!m)
        return -1;
    int* head[ROI_META_HEAD] = {&g->N,     &g->C,     &g->S,       &g->out_h,
                                &g->out_w, &g->ratio, &g->aligned, &g->levels};
    for (int i = 0; i < ROI_META_HEAD; i++)
        *head[i] = (int)m[i];
    for (int l = 0; l < g->levels; l++) {
        const float* e = m + ROI_META_HEAD + 4 * l;
        g->H[l]        = (int)e[0];
        g->W[l]        = (int)e[1];
        g->off[l]      = (int)e[2];
        g->scale[l]    = e[3];
    }
    return 0;
}

/**
 * Encode @p g as a float meta tensor (every integer is below 2^24, so exact).
 * @param g (const RoiGeom*)
 * @return (Tensor*)
 */
static Tensor* geom_write(const RoiGeom* g) {
    float m[ROI_META_HEAD + 4 * ROI_MAX_LEVELS];
    const int head[ROI_META_HEAD] = {g->N,     g->C,     g->S,       g->out_h,
                                     g->out_w, g->ratio, g->aligned, g->levels};
    for (int i = 0; i < ROI_META_HEAD; i++)
        m[i] = (float)head[i];
    for (int l = 0; l < g->levels; l++) {
        float* e = m + ROI_META_HEAD + 4 * l;
        e[0]     = (float)g->H[l];
        e[1]     = (float)g->W[l];
        e[2]     = (float)g->off[l];
        e[3]     = g->scale[l];
    }
    int shape[1]    = {ROI_META_HEAD + 4 * g->levels};
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return tensor_from_data(m, shape, 1, &tc);
}

/**
 * Custom-function forward: inputs (features, rois [K, 6], meta) -> pooled [K, C, out_h, out_w].
 * @param ctx (CMLAutogradContext*)
 * @param inputs (Tensor**)
 * @param n_inputs (int)
 * @param user_data (void*)
 * @return (Tensor*)
 */
static Tensor* roi_align_fwd(CMLAutogradContext* ctx, Tensor** inputs, int n_inputs,
                             void* user_data) {
    (void)user_data;
    RoiGeom g;
    if (n_inputs != 3 || geom_read(inputs[2], &g) != 0)
        return NULL;
    const float* feat = (const float*)tensor_data_ptr(inputs[0]);
    const float* rois = (const float*)tensor_data_ptr(inputs[1]);
    int K = inputs[1]->shape[0], shape[4] = {K, g.C, g.out_h, g.out_w};
    Tensor* out = feat && rois ? tensor_create(DTYPE_FLOAT32, DEVICE_CPU, 4, shape, false) : NULL;
    float* od   = out ? (float*)tensor_data_ptr(out) : NULL;
    if (!od) {
        tensor_free(out);
        return NULL;
    }
    size_t per_roi = (size_t)g.C * g.out_h * g.out_w;
    for (int k = 0; k < K; k++)
        roi_align_one(&g, rois + (size_t)k * 6, feat, od + (size_t)k * per_roi, NULL, NULL);
    Tensor* saved[2] = {inputs[1], inputs[2]};
    cml_autograd_ctx_save(ctx, saved, 2);
    return out;
}

/**
 * Custom-function backward: scatter the pooled gradient bilinearly into the feature gradient
 * (torchvision roi_align_backward); the rois and meta inputs get no gradient.
 * @param ctx (CMLAutogradContext*)
 * @param grad_output (Tensor*)
 * @param grad_inputs (Tensor**)
 * @param n_inputs (int)
 * @param user_data (void*)
 * @return (void)
 */
static void roi_align_bwd(CMLAutogradContext* ctx, Tensor* grad_output, Tensor** grad_inputs,
                          int n_inputs, void* user_data) {
    (void)user_data;
    int n_saved    = 0;
    Tensor** saved = cml_autograd_ctx_saved(ctx, &n_saved);
    RoiGeom g;
    if (n_inputs != 3 || n_saved != 2 || geom_read(saved[1], &g) != 0)
        return;
    const float* rois = (const float*)tensor_data_ptr(saved[0]);
    const float* go   = (const float*)tensor_data_ptr(grad_output);
    int shape[4]      = {g.N, g.C, g.S, 1};
    int ndim          = 3;
    if (g.levels == 1) {
        shape[2] = g.H[0];
        shape[3] = g.W[0];
        ndim     = 4;
    }
    Tensor* gi = rois && go ? tensor_create(DTYPE_FLOAT32, DEVICE_CPU, ndim, shape, false) : NULL;
    float* gd  = gi ? (float*)tensor_data_ptr(gi) : NULL;
    if (!gd) {
        tensor_free(gi);
        return;
    }
    memset(gd, 0, (size_t)g.N * g.C * g.S * sizeof(float));
    size_t per_roi = (size_t)g.C * g.out_h * g.out_w;
    for (int k = 0; k < saved[0]->shape[0]; k++)
        roi_align_one(&g, rois + (size_t)k * 6, NULL, NULL, go + (size_t)k * per_roi, gd);
    grad_inputs[0] = gi;
}

/**
 * Validate the rois of @p g and run the differentiable RoIAlign custom op on flat features.
 * @param feats (Tensor*) [N, C, S] (or [N, C, H, W] for one level)
 * @param rois (const float*) [K, 6] (batch, x1, y1, x2, y2, level)
 * @param K (int)
 * @param g (const RoiGeom*)
 * @return (Tensor*)
 */
static Tensor* roi_align_apply(Tensor* feats, const float* rois, int K, const RoiGeom* g) {
    for (int k = 0; k < K; k++)
        if (rois[k * 6] < 0.0f || (int)rois[k * 6] >= g->N)
            return NULL;
    int rshape[2]   = {K, 6};
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* in[3] = {feats, tensor_from_data(rois, rshape, 2, &tc), geom_write(g)};
    Tensor* out   = in[1] && in[2]
                        ? cml_autograd_function_apply(roi_align_fwd, roi_align_bwd, in, 3, NULL)
                        : NULL;
    tensor_free(in[1]);
    tensor_free(in[2]);
    return out;
}

/**
 * RoIAlign (torchvision semantics), differentiable w.r.t. @p input.
 * @return (Tensor*)
 */
Tensor* cml_roi_align(Tensor* input, Tensor* rois, int out_h, int out_w, float spatial_scale,
                      int sampling_ratio, bool aligned) {
    if (!input || !rois || input->ndim != 4 || rois->ndim != 2 || rois->shape[1] != 5 ||
        out_h <= 0 || out_w <= 0 || input->dtype != DTYPE_FLOAT32 || rois->dtype != DTYPE_FLOAT32)
        return NULL;
    if (tensor_ensure_executed(rois) != 0)
        return NULL;
    const float* rb = (const float*)tensor_data_ptr(rois);
    int K           = rois->shape[0];
    float* r6       = rb && K > 0 ? cml_malloc((size_t)K * 6 * sizeof(float)) : NULL;
    if (!r6)
        return NULL;
    for (int k = 0; k < K; k++) {
        memcpy(r6 + (size_t)k * 6, rb + (size_t)k * 5, 5 * sizeof(float));
        r6[k * 6 + 5] = 0.0f;
    }
    RoiGeom g   = {.N       = input->shape[0],
                   .C       = input->shape[1],
                   .S       = input->shape[2] * input->shape[3],
                   .out_h   = out_h,
                   .out_w   = out_w,
                   .ratio   = sampling_ratio,
                   .aligned = aligned,
                   .levels  = 1,
                   .H       = {input->shape[2]},
                   .W       = {input->shape[3]},
                   .off     = {0},
                   .scale   = {spatial_scale}};
    Tensor* out = roi_align_apply(input, r6, K, &g);
    cml_free(r6);
    return out;
}

/**
 * torchvision MultiScaleRoIAlign (LevelMapper level assignment), differentiable w.r.t. @p feats.
 * @return (Tensor*)
 */
Tensor* cml_multiscale_roi_align(Tensor** feats, int num_levels, int img_h, const float* boxes,
                                 const int* batch_index, int n, int out_size, int sampling_ratio,
                                 bool aligned) {
    if (!feats || num_levels <= 0 || num_levels > ROI_MAX_LEVELS || img_h <= 0 || !boxes ||
        n <= 0 || out_size <= 0 || !feats[0] || feats[0]->ndim != 4)
        return NULL;
    RoiGeom g = {.N       = feats[0]->shape[0],
                 .C       = feats[0]->shape[1],
                 .out_h   = out_size,
                 .out_w   = out_size,
                 .ratio   = sampling_ratio,
                 .aligned = aligned,
                 .levels  = num_levels};
    Tensor* flat[ROI_MAX_LEVELS];
    for (int l = 0; l < num_levels; l++) {
        Tensor* f = feats[l];
        if (!f || f->ndim != 4 || f->shape[0] != g.N || f->shape[1] != g.C)
            return NULL;
        g.H[l]   = f->shape[2];
        g.W[l]   = f->shape[3];
        g.off[l] = g.S;
        g.S += g.H[l] * g.W[l];
        g.scale[l] = exp2f(rintf(log2f((float)g.H[l] / (float)img_h)));
        int fs[3]  = {g.N, g.C, g.H[l] * g.W[l]};
        flat[l]    = num_levels > 1 ? uop_reshape_to(f, fs, 3) : f;
        if (!flat[l])
            return NULL;
    }
    Tensor* in  = num_levels > 1 ? uop_cat(flat, num_levels, 2) : feats[0];
    float k_min = -log2f(g.scale[0]), k_max = -log2f(g.scale[num_levels - 1]);
    float* rois = in ? cml_malloc((size_t)n * 6 * sizeof(float)) : NULL;
    if (!rois)
        return NULL;
    for (int i = 0; i < n; i++) {
        const float* bx = boxes + (size_t)i * 4;
        float* r        = rois + (size_t)i * 6;
        float s         = sqrtf((bx[2] - bx[0]) * (bx[3] - bx[1]));
        float k         = floorf(4.0f + log2f(s / 224.0f) + 1e-6f);
        r[0]            = batch_index ? (float)batch_index[i] : 0.0f;
        memcpy(r + 1, bx, 4 * sizeof(float));
        r[5] = fminf(fmaxf(k, k_min), k_max) - k_min;
    }
    Tensor* out = roi_align_apply(in, rois, n, &g);
    cml_free(rois);
    return out;
}

typedef struct {
    float score;
    int index;
} ScoredIndex;

/**
 * qsort order: decreasing score, then increasing index.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int by_score_desc(const void* a, const void* b) {
    const ScoredIndex* x = a;
    const ScoredIndex* y = b;
    if (x->score != y->score)
        return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

/**
 * Intersection over union of two (x1, y1, x2, y2) boxes (torchvision box_iou).
 * @return (float)
 */
float cml_box_iou(const float* a, const float* b) {
    float iw    = fmaxf(0.0f, fminf(a[2], b[2]) - fmaxf(a[0], b[0]));
    float ih    = fmaxf(0.0f, fminf(a[3], b[3]) - fmaxf(a[1], b[1]));
    float inter = iw * ih;
    float area  = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]);
    return inter / (area - inter);
}

/**
 * Greedy per-category NMS; writes kept indices by decreasing score and returns their count.
 * @return (int)
 */
int cml_nms(const float* boxes, const float* scores, const int* categories, int n,
            float iou_threshold, int* keep) {
    if (n < 0 || (n > 0 && (!boxes || !scores || !keep)))
        return -1;
    if (n == 0)
        return 0;
    ScoredIndex* order = cml_malloc((size_t)n * sizeof(ScoredIndex));
    unsigned char* off = cml_calloc((size_t)n, 1);
    if (!order || !off) {
        cml_free(order);
        cml_free(off);
        return -1;
    }
    for (int i = 0; i < n; i++)
        order[i] = (ScoredIndex){scores[i], i};
    qsort(order, (size_t)n, sizeof(ScoredIndex), by_score_desc);

    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (off[i])
            continue;
        int a        = order[i].index;
        keep[kept++] = a;
        for (int j = i + 1; j < n; j++) {
            int b = order[j].index;
            if (!off[j] && (!categories || categories[a] == categories[b]) &&
                cml_box_iou(boxes + (size_t)a * 4, boxes + (size_t)b * 4) > iou_threshold)
                off[j] = 1;
        }
    }
    cml_free(order);
    cml_free(off);
    return kept;
}

/**
 * Decode box deltas against reference boxes (torchvision BoxCoder.decode_single).
 * @return (void)
 */
void cml_box_decode(const float* ref, const float* deltas, int n, const float* weights,
                    float max_log_scale, float* out) {
    for (int i = 0; i < n; i++) {
        const float* r = ref + (size_t)i * 4;
        const float* d = deltas + (size_t)i * 4;
        float w = r[2] - r[0], h = r[3] - r[1];
        float cx = r[0] + 0.5f * w, cy = r[1] + 0.5f * h;
        float dw = fminf(d[2] / weights[2], max_log_scale);
        float dh = fminf(d[3] / weights[3], max_log_scale);
        float px = d[0] / weights[0] * w + cx, py = d[1] / weights[1] * h + cy;
        float hw = 0.5f * (expf(dw) * w), hh = 0.5f * (expf(dh) * h);
        float* o = out + (size_t)i * 4;
        o[0]     = px - hw;
        o[1]     = py - hh;
        o[2]     = px + hw;
        o[3]     = py + hh;
    }
}

/**
 * Encode target boxes against reference boxes (torchvision BoxCoder.encode_single).
 * @return (void)
 */
void cml_box_encode(const float* ref, const float* target, int n, const float* weights,
                    float* out) {
    for (int i = 0; i < n; i++) {
        const float* r = ref + (size_t)i * 4;
        const float* t = target + (size_t)i * 4;
        float ew = r[2] - r[0], eh = r[3] - r[1];
        float ex = r[0] + 0.5f * ew, ey = r[1] + 0.5f * eh;
        float gw = t[2] - t[0], gh = t[3] - t[1];
        float gx = t[0] + 0.5f * gw, gy = t[1] + 0.5f * gh;
        float* o = out + (size_t)i * 4;
        o[0]     = weights[0] * (gx - ex) / ew;
        o[1]     = weights[1] * (gy - ey) / eh;
        o[2]     = weights[2] * logf(gw / ew);
        o[3]     = weights[3] * logf(gh / eh);
    }
}

/**
 * Shifted cell anchors for one feature map (torchvision AnchorGenerator layout).
 * @return (int)
 */
int cml_anchor_grid(const float* sizes, int num_sizes, const float* ratios, int num_ratios,
                    int grid_h, int grid_w, int stride_h, int stride_w, float* out) {
    if (!sizes || !ratios || !out || num_sizes <= 0 || num_ratios <= 0 || grid_h <= 0 ||
        grid_w <= 0)
        return -1;
    int nc = num_sizes * num_ratios;
    float cell[64 * 4];
    if (nc > 64)
        return -1;
    for (int r = 0; r < num_ratios; r++) {
        float hr = sqrtf(ratios[r]), wr = 1.0f / hr;
        for (int s = 0; s < num_sizes; s++) {
            float* c = cell + (r * num_sizes + s) * 4;
            float ws = wr * sizes[s], hs = hr * sizes[s];
            c[0] = rintf(-ws / 2.0f);
            c[1] = rintf(-hs / 2.0f);
            c[2] = rintf(ws / 2.0f);
            c[3] = rintf(hs / 2.0f);
        }
    }
    float* o = out;
    for (int y = 0; y < grid_h; y++) {
        for (int x = 0; x < grid_w; x++) {
            float sx = (float)(x * stride_w), sy = (float)(y * stride_h);
            for (int a = 0; a < nc; a++, o += 4) {
                o[0] = sx + cell[a * 4 + 0];
                o[1] = sy + cell[a * 4 + 1];
                o[2] = sx + cell[a * 4 + 2];
                o[3] = sy + cell[a * 4 + 3];
            }
        }
    }
    return grid_h * grid_w * nc;
}
