#include "zoo/yolov8.h"
#include "nn/layers.h"
#include "nn/roi_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define YOLO_LAYERS 23
#define YOLO_DETECT 22
#define YOLO_MAX_NMS 30000

typedef enum {
    YOLO_CONV,
    YOLO_BOTTLENECK,
    YOLO_C2F,
    YOLO_SPPF,
    YOLO_BRANCH,
    YOLO_DETECT_HEAD,
    YOLO_MODEL
} YoloKind;

typedef struct {
    Module base;
    YoloKind kind;
    Module** sub;
    int num_sub;
    int hidden;
    bool shortcut;
    int num_classes;
} YoloNode;

/**
 * Free a YOLOv8 node and every submodule it owns.
 * @param module (Module*)
 * @return (void)
 */
static void node_free(Module* module) {
    YoloNode* node = (YoloNode*)module;
    for (int i = 0; i < node->num_sub; i++)
        module_free(node->sub[i]);
    cml_free(node->sub);
    cml_free(node);
}

static Tensor* node_forward(Module* module, Tensor* x);

/**
 * Allocate an empty node of @p kind with room for @p num_sub submodules.
 * @param kind (YoloKind)
 * @param name (const char*)
 * @param num_sub (int)
 * @return (YoloNode*)
 */
static YoloNode* node_new(YoloKind kind, const char* name, int num_sub) {
    YoloNode* node = cml_calloc(1, sizeof(YoloNode));
    if (!node)
        return NULL;
    if (module_init((Module*)node, name, node_forward, node_free) != 0) {
        cml_free(node);
        return NULL;
    }
    node->kind    = kind;
    node->num_sub = num_sub;
    node->sub     = cml_calloc((size_t)num_sub, sizeof(Module*));
    if (!node->sub) {
        module_free((Module*)node);
        return NULL;
    }
    return node;
}

/**
 * Store @p child at slot @p i and re-export its parameters as "<name>.<param>"; frees the node
 * and returns -1 if the child is missing or adoption fails.
 * @param node (YoloNode*)
 * @param i (int)
 * @param child (Module*)
 * @param name (const char*)
 * @return (int)
 */
static int node_set(YoloNode* node, int i, Module* child, const char* name) {
    node->sub[i] = child;
    if (!child || module_adopt((Module*)node, child, name) != 0) {
        module_free((Module*)node);
        return -1;
    }
    return 0;
}

/**
 * Finish a node built by node_set calls: NULL if any slot failed (the node is already freed).
 * @param node (YoloNode*)
 * @param rc (int)
 * @return (Module*)
 */
static Module* node_done(YoloNode* node, int rc) { return rc == 0 ? (Module*)node : NULL; }

/**
 * Ultralytics Conv: Conv2d(k, s, pad k/2, no bias) + BatchNorm2d(eps 1e-3, momentum 0.03) + SiLU.
 * @param c1 (int)
 * @param c2 (int)
 * @param k (int)
 * @param s (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_conv(int c1, int c2, int k, int s, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_CONV, "Conv", 2);
    if (!n)
        return NULL;
    int rc = node_set(n, 0, (Module*)nn_conv2d(c1, c2, k, s, k / 2, 1, false, dt, dev), "conv");
    rc     = rc ? rc
                : node_set(n, 1, (Module*)nn_batchnorm2d(c2, 1e-3f, 0.03f, true, true, dt, dev), "bn");
    return node_done(n, rc);
}

/**
 * Bottleneck(c, c, e=1.0): two 3x3 Convs, residual add when @p shortcut.
 * @param c (int)
 * @param shortcut (bool)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_bottleneck(int c, bool shortcut, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_BOTTLENECK, "Bottleneck", 2);
    if (!n)
        return NULL;
    n->shortcut = shortcut;
    int rc      = node_set(n, 0, yolo_conv(c, c, 3, 1, dt, dev), "cv1");
    rc          = rc ? rc : node_set(n, 1, yolo_conv(c, c, 3, 1, dt, dev), "cv2");
    return node_done(n, rc);
}

/**
 * C2f(c1, c2, n): cv1 1x1 to 2c (c = c2/2), split in halves, n bottlenecks chained on the last
 * half with every output kept, concat (2+n)c channels, cv2 1x1 to c2.
 * @param c1 (int)
 * @param c2 (int)
 * @param nb (int)
 * @param shortcut (bool)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_c2f(int c1, int c2, int nb, bool shortcut, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_C2F, "C2f", 2 + nb);
    if (!n)
        return NULL;
    int c     = c2 / 2;
    n->hidden = c;
    int rc    = node_set(n, 0, yolo_conv(c1, 2 * c, 1, 1, dt, dev), "cv1");
    rc        = rc ? rc : node_set(n, 1, yolo_conv((2 + nb) * c, c2, 1, 1, dt, dev), "cv2");
    for (int i = 0; i < nb && rc == 0; i++) {
        char name[16];
        snprintf(name, sizeof(name), "m.%d", i);
        rc = node_set(n, 2 + i, yolo_bottleneck(c, shortcut, dt, dev), name);
    }
    return node_done(n, rc);
}

/**
 * SPPF(c1, c2, k=5): cv1 1x1 to c1/2, three chained 5x5/s1 maxpools, concat 4 maps, cv2 1x1.
 * @param c1 (int)
 * @param c2 (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_sppf(int c1, int c2, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_SPPF, "SPPF", 3);
    if (!n)
        return NULL;
    int c  = c1 / 2;
    int rc = node_set(n, 0, yolo_conv(c1, c, 1, 1, dt, dev), "cv1");
    rc     = rc ? rc : node_set(n, 1, yolo_conv(4 * c, c2, 1, 1, dt, dev), "cv2");
    rc     = rc ? rc : node_set(n, 2, (Module*)nn_maxpool2d(5, 1, 2, 1, false), "m");
    return node_done(n, rc);
}

/**
 * One Detect branch: Conv3x3(c_in, c_mid), Conv3x3(c_mid, c_mid), Conv2d 1x1 (bias) to c_out.
 * @param c_in (int)
 * @param c_mid (int)
 * @param c_out (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_branch(int c_in, int c_mid, int c_out, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_BRANCH, "DetectBranch", 3);
    if (!n)
        return NULL;
    int rc = node_set(n, 0, yolo_conv(c_in, c_mid, 3, 1, dt, dev), "0");
    rc     = rc ? rc : node_set(n, 1, yolo_conv(c_mid, c_mid, 3, 1, dt, dev), "1");
    rc = rc ? rc : node_set(n, 2, (Module*)nn_conv2d(c_mid, c_out, 1, 1, 0, 1, true, dt, dev), "2");
    return node_done(n, rc);
}

/**
 * Decoupled Detect head over three scales: box branches cv2.i (4*reg_max DFL logits, width
 * max(16, ch0/4, 4*reg_max)) and class branches cv3.i (nc, width max(ch0, min(nc, 100))).
 * @param ch (const int*)
 * @param nc (int)
 * @param dt (DType)
 * @param dev (DeviceType)
 * @return (Module*)
 */
static Module* yolo_detect(const int* ch, int nc, DType dt, DeviceType dev) {
    YoloNode* n = node_new(YOLO_DETECT_HEAD, "Detect", 6);
    if (!n)
        return NULL;
    n->num_classes = nc;
    int c2         = ch[0] / 4 > 4 * YOLOV8_REG_MAX ? ch[0] / 4 : 4 * YOLOV8_REG_MAX;
    int c3         = ch[0] > (nc < 100 ? nc : 100) ? ch[0] : (nc < 100 ? nc : 100);
    int rc         = 0;
    for (int i = 0; i < 3 && rc == 0; i++) {
        char box[16], cls[16];
        snprintf(box, sizeof(box), "cv2.%d", i);
        snprintf(cls, sizeof(cls), "cv3.%d", i);
        rc = node_set(n, i, yolo_branch(ch[i], c2, 4 * YOLOV8_REG_MAX, dt, dev), box);
        rc = rc ? rc : node_set(n, 3 + i, yolo_branch(ch[i], c3, nc, dt, dev), cls);
    }
    return node_done(n, rc);
}

/**
 * Concatenate two NCHW maps along channels.
 * @param a (Tensor*)
 * @param b (Tensor*)
 * @return (Tensor*)
 */
static Tensor* cat2(Tensor* a, Tensor* b) {
    Tensor* pair[2] = {a, b};
    return a && b ? uop_cat(pair, 2, 1) : NULL;
}

/**
 * 2x nearest upsample of an NCHW map.
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* up2(Tensor* x) {
    if (!x)
        return NULL;
    int size[2] = {2 * x->shape[2], 2 * x->shape[3]};
    return f_interpolate(x, size, 2, UPSAMPLE_NEAREST, false);
}

/**
 * C2f forward: split cv1(x) into halves, chain the bottlenecks on the last, concat, cv2.
 * @param n (YoloNode*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* c2f_forward(YoloNode* n, Tensor* x) {
    int nb      = n->num_sub - 2;
    Tensor* y   = module_forward(n->sub[0], x);
    Tensor** ys = cml_calloc((size_t)(2 + nb), sizeof(Tensor*));
    if (!y || !ys) {
        cml_free(ys);
        return NULL;
    }
    ys[0]          = tensor_narrow(y, 1, 0, n->hidden);
    ys[1]          = tensor_narrow(y, 1, n->hidden, n->hidden);
    Tensor* result = NULL;
    for (int i = 0; i < nb; i++)
        ys[2 + i] = ys[1 + i] ? module_forward(n->sub[2 + i], ys[1 + i]) : NULL;
    if (ys[0] && ys[1 + nb]) {
        Tensor* cat = uop_cat(ys, 2 + nb, 1);
        result      = cat ? module_forward(n->sub[1], cat) : NULL;
    }
    cml_free(ys);
    return result;
}

/**
 * Raw Detect outputs: per scale cat(box branch, class branch) -> [B, 4*reg_max + nc, H_i, W_i].
 * @param model (YoloNode*)
 * @param input (Tensor*)
 * @param out (Tensor**)
 * @return (int)
 */
static int model_levels(YoloNode* model, Tensor* input, Tensor** out) {
    if (!input || input->ndim != 4 || input->shape[2] % 32 || input->shape[3] % 32) {
        LOG_ERROR("YOLOv8: input must be [B, 3, H, W] with H and W multiples of 32");
        return -1;
    }
    Module** m = model->sub;
    Tensor* x[YOLO_LAYERS];
    x[0] = module_forward(m[0], input);
    for (int i = 1; i <= 9; i++)
        x[i] = x[i - 1] ? module_forward(m[i], x[i - 1]) : NULL;
    x[10] = up2(x[9]);
    x[11] = cat2(x[10], x[6]);
    x[12] = x[11] ? module_forward(m[12], x[11]) : NULL;
    x[13] = up2(x[12]);
    x[14] = cat2(x[13], x[4]);
    x[15] = x[14] ? module_forward(m[15], x[14]) : NULL;
    x[16] = x[15] ? module_forward(m[16], x[15]) : NULL;
    x[17] = cat2(x[16], x[12]);
    x[18] = x[17] ? module_forward(m[18], x[17]) : NULL;
    x[19] = x[18] ? module_forward(m[19], x[18]) : NULL;
    x[20] = cat2(x[19], x[9]);
    x[21] = x[20] ? module_forward(m[21], x[20]) : NULL;
    if (!x[21])
        return -1;

    YoloNode* det    = (YoloNode*)m[YOLO_DETECT];
    Tensor* feats[3] = {x[15], x[18], x[21]};
    for (int i = 0; i < 3; i++) {
        out[i] =
            cat2(module_forward(det->sub[i], feats[i]), module_forward(det->sub[3 + i], feats[i]));
        if (!out[i])
            return -1;
    }
    return 0;
}

/**
 * Node forward, dispatched on the node kind; the model returns [B, 4*reg_max + nc, sum H_i*W_i].
 * @param module (Module*)
 * @param x (Tensor*)
 * @return (Tensor*)
 */
static Tensor* node_forward(Module* module, Tensor* x) {
    YoloNode* n = (YoloNode*)module;
    if (!x)
        return NULL;
    switch (n->kind) {
    case YOLO_CONV: {
        Tensor* y = module_forward(n->sub[0], x);
        y         = y ? module_forward(n->sub[1], y) : NULL;
        return y ? f_silu(y) : NULL;
    }
    case YOLO_BOTTLENECK: {
        Tensor* y = module_forward(n->sub[0], x);
        y         = y ? module_forward(n->sub[1], y) : NULL;
        return y && n->shortcut ? uop_add(x, y) : y;
    }
    case YOLO_C2F:
        return c2f_forward(n, x);
    case YOLO_SPPF: {
        Tensor* ys[4] = {module_forward(n->sub[0], x), NULL, NULL, NULL};
        for (int i = 1; i < 4; i++)
            ys[i] = ys[i - 1] ? module_forward(n->sub[2], ys[i - 1]) : NULL;
        Tensor* cat = ys[3] ? uop_cat(ys, 4, 1) : NULL;
        return cat ? module_forward(n->sub[1], cat) : NULL;
    }
    case YOLO_BRANCH: {
        Tensor* y = x;
        for (int i = 0; i < 3 && y; i++)
            y = module_forward(n->sub[i], y);
        return y;
    }
    case YOLO_DETECT_HEAD:
        LOG_ERROR("YOLOv8 Detect needs three feature maps; run the full model");
        return NULL;
    case YOLO_MODEL: {
        Tensor* lv[3];
        if (model_levels(n, x, lv) != 0)
            return NULL;
        for (int i = 0; i < 3; i++) {
            int shape[3] = {lv[i]->shape[0], lv[i]->shape[1], lv[i]->shape[2] * lv[i]->shape[3]};
            lv[i]        = uop_reshape_to(lv[i], shape, 3);
            if (!lv[i])
                return NULL;
        }
        return uop_cat(lv, 3, 2);
    }
    }
    return NULL;
}

/**
 * Per-scale raw Detect outputs of a cml_zoo_yolov8* model (see yolov8.h).
 * @param model (Module*)
 * @param input (Tensor*)
 * @param out (Tensor**)
 * @return (int)
 */
int cml_zoo_yolov8_forward_levels(Module* model, Tensor* input, Tensor** out) {
    YoloNode* n = (YoloNode*)model;
    if (!n || !out || n->base.forward != node_forward || n->kind != YOLO_MODEL)
        return -1;
    return model_levels(n, input, out);
}

/**
 * Free the tensors and counts of a YOLOv8Detections and zero it.
 * @param d (YOLOv8Detections*)
 * @return (void)
 */
void cml_zoo_yolov8_detections_free(YOLOv8Detections* d) {
    if (!d)
        return;
    tensor_free(d->boxes);
    tensor_free(d->scores);
    tensor_free(d->labels);
    tensor_free(d->image_ids);
    tensor_free(d->decoded);
    cml_free(d->counts);
    memset(d, 0, sizeof(*d));
}

/**
 * Wrap @p n floats as a caller-owned CPU tensor of the given shape (NULL if the first dim is 0).
 * @param data (const float*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* host_tensor(const float* data, const int* shape, int ndim) {
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return shape[0] > 0 ? tensor_from_data(data, shape, ndim, &tc) : NULL;
}

/**
 * Ultralytics Detect inference decode into @p y [B, 4 + nc, A]: DFL expectation over reg_max
 * bins, dist2bbox around make_anchors centres (offset 0.5) as (cx, cy, w, h) times the stride,
 * class sigmoid.
 * @param lv (const float* const*)
 * @param hs (const int*)
 * @param ws (const int*)
 * @param B (int)
 * @param nc (int)
 * @param A (int)
 * @param y (float*)
 * @return (void)
 */
static void yolo_decode_levels(const float* const* lv, const int* hs, const int* ws, int B, int nc,
                               int A, float* y) {
    int no = 4 * YOLOV8_REG_MAX + nc;
    for (int b = 0; b < B; b++) {
        float* yb = y + (size_t)b * (4 + nc) * A;
        int base  = 0;
        for (int l = 0; l < 3; l++) {
            int hw         = hs[l] * ws[l];
            float stride   = (float)(8 << l);
            const float* x = lv[l] + (size_t)b * no * hw;
            for (int p = 0; p < hw; p++) {
                float dist[4];
                for (int s = 0; s < 4; s++) {
                    const float* bins = x + (size_t)s * YOLOV8_REG_MAX * hw + p;
                    float mx          = bins[0];
                    for (int k = 1; k < YOLOV8_REG_MAX; k++)
                        mx = fmaxf(mx, bins[(size_t)k * hw]);
                    float sum = 0.0f, acc = 0.0f;
                    for (int k = 0; k < YOLOV8_REG_MAX; k++) {
                        float e = expf(bins[(size_t)k * hw] - mx);
                        sum += e;
                        acc += e * (float)k;
                    }
                    dist[s] = acc / sum;
                }
                float ax = (float)(p % ws[l]) + 0.5f, ay = (float)(p / ws[l]) + 0.5f;
                float x1 = ax - dist[0], y1 = ay - dist[1], x2 = ax + dist[2], y2 = ay + dist[3];
                int a                 = base + p;
                yb[a]                 = (x1 + x2) / 2.0f * stride;
                yb[(size_t)A + a]     = (y1 + y2) / 2.0f * stride;
                yb[(size_t)2 * A + a] = (x2 - x1) * stride;
                yb[(size_t)3 * A + a] = (y2 - y1) * stride;
                for (int c = 0; c < nc; c++) {
                    float v                     = x[(size_t)(4 * YOLOV8_REG_MAX + c) * hw + p];
                    yb[(size_t)(4 + c) * A + a] = 1.0f / (1.0f + expf(-v));
                }
            }
            base += hw;
        }
    }
}

typedef struct {
    float score;
    int index;
} YoloRanked;

/**
 * qsort order: decreasing score, then increasing index.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int yolo_rank_desc(const void* a, const void* b) {
    const YoloRanked* x = a;
    const YoloRanked* y = b;
    if (x->score != y->score)
        return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

/**
 * Ultralytics non_max_suppression for one image of decoded @p yb [4 + nc, A]: best class per
 * anchor, conf > @p conf, top YOLO_MAX_NMS by score, class-aware NMS at @p iou, first @p max_det.
 * Appends (x1, y1, x2, y2), score and label rows; returns the count or -1.
 * @param yb (const float*)
 * @param nc (int)
 * @param A (int)
 * @param conf (float)
 * @param iou (float)
 * @param max_det (int)
 * @param boxes (float*)
 * @param scores (float*)
 * @param labels (float*)
 * @return (int)
 */
static int yolo_nms_image(const float* yb, int nc, int A, float conf, float iou, int max_det,
                          float* boxes, float* scores, float* labels) {
    YoloRanked* cand = cml_malloc((size_t)A * sizeof(YoloRanked));
    int* cls         = cml_malloc((size_t)A * sizeof(int));
    if (!cand || !cls) {
        cml_free(cand);
        cml_free(cls);
        return -1;
    }
    int n = 0;
    for (int a = 0; a < A; a++) {
        int best = 0;
        for (int c = 1; c < nc; c++)
            if (yb[(size_t)(4 + c) * A + a] > yb[(size_t)(4 + best) * A + a])
                best = c;
        float s = yb[(size_t)(4 + best) * A + a];
        if (s > conf) {
            cls[a]    = best;
            cand[n++] = (YoloRanked){s, a};
        }
    }
    qsort(cand, (size_t)n, sizeof(YoloRanked), yolo_rank_desc);
    if (n > YOLO_MAX_NMS)
        n = YOLO_MAX_NMS;
    float* cb = cml_malloc((size_t)(n > 0 ? n : 1) * 4 * sizeof(float));
    float* cs = cml_malloc((size_t)(n > 0 ? n : 1) * sizeof(float));
    int* cc   = cml_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int* keep = cml_malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int kept  = cb && cs && cc && keep ? 0 : -1;
    for (int i = 0; kept == 0 && i < n; i++) {
        int a   = cand[i].index;
        float w = yb[(size_t)2 * A + a], h = yb[(size_t)3 * A + a];
        cb[i * 4 + 0] = yb[a] - w / 2.0f;
        cb[i * 4 + 1] = yb[(size_t)A + a] - h / 2.0f;
        cb[i * 4 + 2] = yb[a] + w / 2.0f;
        cb[i * 4 + 3] = yb[(size_t)A + a] + h / 2.0f;
        cs[i]         = cand[i].score;
        cc[i]         = cls[a];
    }
    if (kept == 0)
        kept = cml_nms(cb, cs, cc, n, iou, keep);
    if (kept > max_det)
        kept = max_det;
    for (int i = 0; i < kept; i++) {
        memcpy(boxes + (size_t)i * 4, cb + (size_t)keep[i] * 4, 4 * sizeof(float));
        scores[i] = cs[keep[i]];
        labels[i] = (float)cc[keep[i]];
    }
    cml_free(cand);
    cml_free(cls);
    cml_free(cb);
    cml_free(cs);
    cml_free(cc);
    cml_free(keep);
    return kept;
}

/**
 * Decode raw per-scale Detect outputs into detections (see yolov8.h).
 * @param levels (Tensor**)
 * @param conf (float)
 * @param iou (float)
 * @param max_det (int)
 * @param out (YOLOv8Detections*)
 * @return (int)
 */
int cml_zoo_yolov8_decode(Tensor** levels, float conf, float iou, int max_det,
                          YOLOv8Detections* out) {
    if (!out)
        return -1;
    memset(out, 0, sizeof(*out));
    if (!levels || max_det <= 0)
        return -1;
    int hs[3], ws[3], B = 0, no = 0, A = 0;
    const float* lv[3];
    for (int l = 0; l < 3; l++) {
        Tensor* t = levels[l];
        if (!t || t->ndim != 4 || t->dtype != DTYPE_FLOAT32 ||
            (l > 0 && (t->shape[0] != B || t->shape[1] != no || t->shape[2] * 2 != hs[l - 1] ||
                       t->shape[3] * 2 != ws[l - 1])))
            return -1;
        B     = t->shape[0];
        no    = t->shape[1];
        hs[l] = t->shape[2];
        ws[l] = t->shape[3];
        A += hs[l] * ws[l];
        if (tensor_ensure_executed(t) != 0 || !(lv[l] = (const float*)tensor_data_ptr(t)))
            return -1;
    }
    int nc = no - 4 * YOLOV8_REG_MAX;
    if (nc <= 0 || B <= 0)
        return -1;
    int dshape[3] = {B, 4 + nc, A};
    out->batch    = B;
    out->decoded  = tensor_create(DTYPE_FLOAT32, DEVICE_CPU, 3, dshape, false);
    float* y      = out->decoded ? (float*)tensor_data_ptr(out->decoded) : NULL;
    out->counts   = cml_calloc((size_t)B, sizeof(int));
    int cap       = B * (max_det < A ? max_det : A);
    float* boxes  = cml_malloc((size_t)cap * 4 * sizeof(float));
    float* scores = cml_malloc((size_t)cap * sizeof(float));
    float* labels = cml_malloc((size_t)cap * sizeof(float));
    float* ids    = cml_malloc((size_t)cap * sizeof(float));
    int rc        = y && out->counts && boxes && scores && labels && ids ? 0 : -1;
    if (rc == 0)
        yolo_decode_levels(lv, hs, ws, B, nc, A, y);
    int N = 0;
    for (int b = 0; rc == 0 && b < B; b++) {
        int k = yolo_nms_image(y + (size_t)b * (4 + nc) * A, nc, A, conf, iou, max_det,
                               boxes + (size_t)N * 4, scores + N, labels + N);
        if (k < 0) {
            rc = -1;
            break;
        }
        for (int i = 0; i < k; i++)
            ids[N + i] = (float)b;
        out->counts[b] = k;
        N += k;
    }
    if (rc == 0 && N > 0) {
        int s4[2] = {N, 4}, s1[1] = {N};
        out->boxes     = host_tensor(boxes, s4, 2);
        out->scores    = host_tensor(scores, s1, 1);
        out->labels    = host_tensor(labels, s1, 1);
        out->image_ids = host_tensor(ids, s1, 1);
        rc             = out->boxes && out->scores && out->labels && out->image_ids ? 0 : -1;
    }
    out->num_detections = N;
    cml_free(boxes);
    cml_free(scores);
    cml_free(labels);
    cml_free(ids);
    if (rc != 0)
        cml_zoo_yolov8_detections_free(out);
    return rc;
}

/**
 * Forward a cml_zoo_yolov8* model and decode its detections (see yolov8.h).
 * @param model (Module*)
 * @param images (Tensor*)
 * @param conf (float)
 * @param iou (float)
 * @param max_det (int)
 * @param out (YOLOv8Detections*)
 * @return (int)
 */
int cml_zoo_yolov8_detect(Module* model, Tensor* images, float conf, float iou, int max_det,
                          YOLOv8Detections* out) {
    Tensor* lv[3];
    if (out)
        memset(out, 0, sizeof(*out));
    if (cml_zoo_yolov8_forward_levels(model, images, lv) != 0)
        return -1;
    for (int i = 0; i < 3; i++) {
        lv[i]->ref_count++;
        tensor_pin(lv[i]);
    }
    int rc = cml_zoo_yolov8_decode(lv, conf, iou, max_det, out);
    for (int i = 0; i < 3; i++)
        tensor_release(lv[i]);
    return rc;
}

/**
 * Default YOLOv8 config: 80 classes unless given, 640 input, 0.25 conf / 0.45 NMS, FP32 on CPU.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
static YOLOv8Config default_config(int num_classes) {
    YOLOv8Config cfg = {.num_classes    = num_classes > 0 ? num_classes : 80,
                        .input_size     = 640,
                        .conf_threshold = 0.25f,
                        .nms_threshold  = 0.45f,
                        .dtype          = DTYPE_FLOAT32,
                        .device         = DEVICE_CPU};
    return cfg;
}

/**
 * Default YOLOv8-n config.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
YOLOv8Config yolov8n_config(int num_classes) { return default_config(num_classes); }

/**
 * Default YOLOv8-s config.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
YOLOv8Config yolov8s_config(int num_classes) { return default_config(num_classes); }

/**
 * Default YOLOv8-m config.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
YOLOv8Config yolov8m_config(int num_classes) { return default_config(num_classes); }

/**
 * Default YOLOv8-l config.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
YOLOv8Config yolov8l_config(int num_classes) { return default_config(num_classes); }

/**
 * Default YOLOv8-x config.
 * @param num_classes (int)
 * @return (YOLOv8Config)
 */
YOLOv8Config yolov8x_config(int num_classes) { return default_config(num_classes); }

/**
 * Ultralytics channel scaling: ceil(min(base, max_ch) * width / 8) * 8.
 * @param base (int)
 * @param width (float)
 * @param max_ch (int)
 * @return (int)
 */
static int scale_ch(int base, float width, int max_ch) {
    return (int)ceilf((float)(base < max_ch ? base : max_ch) * width / 8.0f) * 8;
}

/**
 * Ultralytics repeat scaling: max(round(base_n * depth), 1).
 * @param base_n (int)
 * @param depth (float)
 * @return (int)
 */
static int scale_depth(int base_n, float depth) {
    int n = (int)lroundf((float)base_n * depth);
    return n < 1 ? 1 : n;
}

/**
 * Build the yolov8.yaml graph (layers 0-22) with depth/width/max-channel scaling.
 * @param depth (float)
 * @param width (float)
 * @param max_ch (int)
 * @param cfg (const YOLOv8Config*)
 * @param variant (const char*)
 * @return (Module*)
 */
static Module* build_yolov8(float depth, float width, int max_ch, const YOLOv8Config* cfg,
                            const char* variant) {
    if (cfg->num_classes <= 0)
        return NULL;
    DType dt                    = cfg->dtype;
    DeviceType dv               = cfg->device;
    int c64                     = scale_ch(64, width, max_ch);
    int c128                    = scale_ch(128, width, max_ch);
    int c256                    = scale_ch(256, width, max_ch);
    int c512                    = scale_ch(512, width, max_ch);
    int c1024                   = scale_ch(1024, width, max_ch);
    int n3                      = scale_depth(3, depth);
    int n6                      = scale_depth(6, depth);
    int det_ch[3]               = {c256, c512, c1024};
    Module* layers[YOLO_LAYERS] = {
        [0]  = yolo_conv(3, c64, 3, 2, dt, dv),
        [1]  = yolo_conv(c64, c128, 3, 2, dt, dv),
        [2]  = yolo_c2f(c128, c128, n3, true, dt, dv),
        [3]  = yolo_conv(c128, c256, 3, 2, dt, dv),
        [4]  = yolo_c2f(c256, c256, n6, true, dt, dv),
        [5]  = yolo_conv(c256, c512, 3, 2, dt, dv),
        [6]  = yolo_c2f(c512, c512, n6, true, dt, dv),
        [7]  = yolo_conv(c512, c1024, 3, 2, dt, dv),
        [8]  = yolo_c2f(c1024, c1024, n3, true, dt, dv),
        [9]  = yolo_sppf(c1024, c1024, dt, dv),
        [12] = yolo_c2f(c1024 + c512, c512, n3, false, dt, dv),
        [15] = yolo_c2f(c512 + c256, c256, n3, false, dt, dv),
        [16] = yolo_conv(c256, c256, 3, 2, dt, dv),
        [18] = yolo_c2f(c256 + c512, c512, n3, false, dt, dv),
        [19] = yolo_conv(c512, c512, 3, 2, dt, dv),
        [21] = yolo_c2f(c512 + c1024, c1024, n3, false, dt, dv),
        [22] = yolo_detect(det_ch, cfg->num_classes, dt, dv),
    };

    YoloNode* model = node_new(YOLO_MODEL, "YOLOv8", YOLO_LAYERS);
    int rc          = model ? 0 : -1;
    int i           = 0;
    for (; i < YOLO_LAYERS && rc == 0; i++) {
        bool param_free = i == 10 || i == 11 || i == 13 || i == 14 || i == 17 || i == 20;
        if (param_free)
            continue;
        char name[16];
        snprintf(name, sizeof(name), "model.%d", i);
        rc = node_set(model, i, layers[i], name);
    }
    if (rc != 0) {
        for (; i < YOLO_LAYERS; i++)
            module_free(layers[i]);
        return NULL;
    }
    LOG_INFO("Created YOLOv8-%s: %d classes, %dx%d input", variant, cfg->num_classes,
             cfg->input_size, cfg->input_size);
    return (Module*)model;
}

/**
 * Build YOLOv8-n (depth 0.33, width 0.25, max 1024 channels).
 * @param config (const YOLOv8Config*)
 * @return (Module*)
 */
Module* cml_zoo_yolov8n(const YOLOv8Config* config) {
    YOLOv8Config cfg = config ? *config : yolov8n_config(80);
    return build_yolov8(0.33f, 0.25f, 1024, &cfg, "n");
}

/**
 * Build YOLOv8-s (depth 0.33, width 0.50, max 1024 channels).
 * @param config (const YOLOv8Config*)
 * @return (Module*)
 */
Module* cml_zoo_yolov8s(const YOLOv8Config* config) {
    YOLOv8Config cfg = config ? *config : yolov8s_config(80);
    return build_yolov8(0.33f, 0.50f, 1024, &cfg, "s");
}

/**
 * Build YOLOv8-m (depth 0.67, width 0.75, max 768 channels).
 * @param config (const YOLOv8Config*)
 * @return (Module*)
 */
Module* cml_zoo_yolov8m(const YOLOv8Config* config) {
    YOLOv8Config cfg = config ? *config : yolov8m_config(80);
    return build_yolov8(0.67f, 0.75f, 768, &cfg, "m");
}

/**
 * Build YOLOv8-l (depth 1.00, width 1.00, max 512 channels).
 * @param config (const YOLOv8Config*)
 * @return (Module*)
 */
Module* cml_zoo_yolov8l(const YOLOv8Config* config) {
    YOLOv8Config cfg = config ? *config : yolov8l_config(80);
    return build_yolov8(1.00f, 1.00f, 512, &cfg, "l");
}

/**
 * Build YOLOv8-x (depth 1.00, width 1.25, max 512 channels).
 * @param config (const YOLOv8Config*)
 * @return (Module*)
 */
Module* cml_zoo_yolov8x(const YOLOv8Config* config) {
    YOLOv8Config cfg = config ? *config : yolov8x_config(80);
    return build_yolov8(1.00f, 1.25f, 512, &cfg, "x");
}
