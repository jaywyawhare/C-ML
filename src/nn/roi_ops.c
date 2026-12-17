#include "nn/roi_ops.h"
#include "alloc/cml_allocator.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/**
 * Bilinear sample of one H x W plane at (y, x), torchvision roi_align border rules.
 * @param img (const float*)
 * @param H (int)
 * @param W (int)
 * @param y (float)
 * @param x (float)
 * @return (float)
 */
static float bilinear(const float* img, int H, int W, float y, float x) {
    if (y < -1.0f || y > (float)H || x < -1.0f || x > (float)W)
        return 0.0f;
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
    return hy * hx * img[y0 * W + x0] + hy * lx * img[y0 * W + x1] + ly * hx * img[y1 * W + x0] +
           ly * lx * img[y1 * W + x1];
}

/**
 * RoIAlign forward over realized f32 features (torchvision semantics, no autograd).
 * @return (Tensor*)
 */
Tensor* cml_roi_align(Tensor* input, Tensor* rois, int out_h, int out_w, float spatial_scale,
                      int sampling_ratio, bool aligned) {
    if (!input || !rois || input->ndim != 4 || rois->ndim != 2 || rois->shape[1] != 5 ||
        out_h <= 0 || out_w <= 0 || input->dtype != DTYPE_FLOAT32 || rois->dtype != DTYPE_FLOAT32)
        return NULL;
    if (tensor_ensure_executed(input) != 0 || tensor_ensure_executed(rois) != 0)
        return NULL;
    const float* in = (const float*)tensor_data_ptr(input);
    const float* rb = (const float*)tensor_data_ptr(rois);
    int N = input->shape[0], C = input->shape[1], H = input->shape[2], W = input->shape[3];
    int K = rois->shape[0];
    if (!in || !rb || K <= 0)
        return NULL;
    for (int k = 0; k < K; k++)
        if (rb[k * 5] < 0.0f || (int)rb[k * 5] >= N)
            return NULL;

    int shape[4] = {K, C, out_h, out_w};
    Tensor* out  = tensor_create(DTYPE_FLOAT32, DEVICE_CPU, 4, shape, false);
    float* od    = out ? (float*)tensor_data_ptr(out) : NULL;
    if (!od) {
        tensor_free(out);
        return NULL;
    }

    float offset = aligned ? 0.5f : 0.0f;
    for (int k = 0; k < K; k++) {
        const float* r = rb + (size_t)k * 5;
        int b          = (int)r[0];
        float x1 = r[1] * spatial_scale - offset, y1 = r[2] * spatial_scale - offset;
        float rw = r[3] * spatial_scale - offset - x1, rh = r[4] * spatial_scale - offset - y1;
        if (!aligned) {
            rw = fmaxf(rw, 1.0f);
            rh = fmaxf(rh, 1.0f);
        }
        float bin_h = rh / (float)out_h, bin_w = rw / (float)out_w;
        int gh    = sampling_ratio > 0 ? sampling_ratio : (int)ceilf(rh / (float)out_h);
        int gw    = sampling_ratio > 0 ? sampling_ratio : (int)ceilf(rw / (float)out_w);
        int count = gh * gw > 1 ? gh * gw : 1;
        for (int c = 0; c < C; c++) {
            const float* img = in + ((size_t)b * C + c) * H * W;
            float* dst       = od + ((size_t)k * C + c) * out_h * out_w;
            for (int ph = 0; ph < out_h; ph++) {
                for (int pw = 0; pw < out_w; pw++) {
                    float acc = 0.0f;
                    for (int iy = 0; iy < gh; iy++) {
                        float y = y1 + ph * bin_h + ((float)iy + 0.5f) * bin_h / (float)gh;
                        for (int ix = 0; ix < gw; ix++) {
                            float x = x1 + pw * bin_w + ((float)ix + 0.5f) * bin_w / (float)gw;
                            acc += bilinear(img, H, W, y, x);
                        }
                    }
                    dst[ph * out_w + pw] = acc / (float)count;
                }
            }
        }
    }
    return out;
}

/**
 * torchvision MultiScaleRoIAlign over one image's boxes (LevelMapper level assignment).
 * @return (Tensor*)
 */
Tensor* cml_multiscale_roi_align(Tensor** feats, int num_levels, int img_h, const float* boxes,
                                 int n, int batch_index, int out_size, int sampling_ratio,
                                 bool aligned) {
    if (!feats || num_levels <= 0 || num_levels > 16 || img_h <= 0 || !boxes || n <= 0 ||
        out_size <= 0)
        return NULL;
    float scale[16];
    for (int l = 0; l < num_levels; l++) {
        if (!feats[l] || feats[l]->ndim != 4 || feats[l]->shape[1] != feats[0]->shape[1])
            return NULL;
        scale[l] = exp2f(rintf(log2f((float)feats[l]->shape[2] / (float)img_h)));
    }
    float k_min = -log2f(scale[0]), k_max = -log2f(scale[num_levels - 1]);
    int C = feats[0]->shape[1], shape[4] = {n, C, out_size, out_size};
    size_t per_roi = (size_t)C * out_size * out_size;
    Tensor* out    = tensor_create(DTYPE_FLOAT32, DEVICE_CPU, 4, shape, false);
    float* od      = out ? (float*)tensor_data_ptr(out) : NULL;
    float* rois    = cml_malloc((size_t)n * 5 * sizeof(float));
    int* which     = cml_malloc((size_t)n * sizeof(int));
    int* level     = cml_malloc((size_t)n * sizeof(int));
    int ok         = od && rois && which && level;
    for (int i = 0; ok && i < n; i++) {
        const float* bx = boxes + (size_t)i * 4;
        float s         = sqrtf((bx[2] - bx[0]) * (bx[3] - bx[1]));
        float k         = floorf(4.0f + log2f(s / 224.0f) + 1e-6f);
        level[i]        = (int)(fminf(fmaxf(k, k_min), k_max) - k_min);
    }
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    for (int l = 0; ok && l < num_levels; l++) {
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (level[i] != l)
                continue;
            float* r = rois + (size_t)m * 5;
            r[0]     = (float)batch_index;
            memcpy(r + 1, boxes + (size_t)i * 4, 4 * sizeof(float));
            which[m++] = i;
        }
        if (m == 0)
            continue;
        int rshape[2] = {m, 5};
        Tensor* rt    = tensor_from_data(rois, rshape, 2, &tc);
        Tensor* pooled =
            rt ? cml_roi_align(feats[l], rt, out_size, out_size, scale[l], sampling_ratio, aligned)
               : NULL;
        const float* pd = pooled ? (const float*)tensor_data_ptr(pooled) : NULL;
        ok              = pd != NULL;
        for (int j = 0; ok && j < m; j++)
            memcpy(od + (size_t)which[j] * per_roi, pd + (size_t)j * per_roi,
                   per_roi * sizeof(float));
        tensor_free(pooled);
        tensor_free(rt);
    }
    cml_free(rois);
    cml_free(which);
    cml_free(level);
    if (!ok) {
        tensor_free(out);
        return NULL;
    }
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
 * Intersection over union of two (x1, y1, x2, y2) boxes.
 * @param a (const float*)
 * @param b (const float*)
 * @return (float)
 */
static float box_iou(const float* a, const float* b) {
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
                box_iou(boxes + (size_t)a * 4, boxes + (size_t)b * 4) > iou_threshold)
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
