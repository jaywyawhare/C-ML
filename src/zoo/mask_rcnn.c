#include "zoo/mask_rcnn.h"
#include "zoo/zoo.h"
#include "nn/layers.h"
#include "nn/roi_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RPN_LEVELS 5
#define ROI_LEVELS 4
#define NUM_MODULES 13

/**
 * Default Mask R-CNN config (torchvision maskrcnn_resnet50_fpn eval settings, 81 classes).
 * @return (MaskRCNNConfig)
 */
MaskRCNNConfig cml_zoo_mask_rcnn_default_config(void) {
    MaskRCNNConfig cfg = {.num_classes         = 81,
                          .num_anchors         = 3,
                          .fpn_channels        = 256,
                          .roi_output_size     = 7,
                          .mask_output_size    = 14,
                          .representation_size = 1024,
                          .rpn_pre_nms_top_n   = 1000,
                          .rpn_post_nms_top_n  = 1000,
                          .rpn_nms_thresh      = 0.7f,
                          .box_score_thresh    = 0.05f,
                          .box_nms_thresh      = 0.5f,
                          .detections_per_img  = 100};
    return cfg;
}

typedef struct {
    Module base;
    MaskRCNNConfig cfg;
    union {
        Module* all[NUM_MODULES];
        struct {
            Module* backbone;
            Module* fpn;
            Module* pool;
            Module* rpn_conv;
            Module* rpn_cls;
            Module* rpn_bbox;
            Module* fc6;
            Module* fc7;
            Module* cls_score;
            Module* bbox_pred;
            Module* mask_fcn;
            Module* mask_deconv;
            Module* mask_logits;
        };
    };
} MaskRCNN;

typedef struct {
    float* data;
    size_t len;
    size_t cap;
} FloatBuf;

/**
 * Append @p n floats to @p b, growing it geometrically.
 * @param b (FloatBuf*)
 * @param v (const float*)
 * @param n (size_t)
 * @return (int)
 */
static int buf_push(FloatBuf* b, const float* v, size_t n) {
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        while (cap < b->len + n)
            cap *= 2;
        float* d = cml_realloc(b->data, cap * sizeof(float));
        if (!d)
            return -1;
        b->data = d;
        b->cap  = cap;
    }
    memcpy(b->data + b->len, v, n * sizeof(float));
    b->len += n;
    return 0;
}

/**
 * Take a reference on a lazy result that survives graph execution and teardown.
 * @param t (Tensor*)
 * @return (void)
 */
static void hold(Tensor* t) {
    t->ref_count++;
    tensor_pin(t);
}

/**
 * Logistic sigmoid.
 * @param v (float)
 * @return (float)
 */
static float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

/**
 * Clip a box to [0, w] x [0, h] in place.
 * @param box (float*)
 * @param w (int)
 * @param h (int)
 * @return (void)
 */
static void clip_box(float* box, int w, int h) {
    box[0] = fminf(fmaxf(box[0], 0.0f), (float)w);
    box[1] = fminf(fmaxf(box[1], 0.0f), (float)h);
    box[2] = fminf(fmaxf(box[2], 0.0f), (float)w);
    box[3] = fminf(fmaxf(box[3], 0.0f), (float)h);
}

typedef struct {
    float score;
    int index;
} Ranked;

/**
 * qsort order: decreasing score, then increasing index.
 * @param a (const void*)
 * @param b (const void*)
 * @return (int)
 */
static int rank_desc(const void* a, const void* b) {
    const Ranked* x = a;
    const Ranked* y = b;
    if (x->score != y->score)
        return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

/**
 * RPN proposals for image @p b: per-level top-k objectness, anchor decoding, clipping, small-box
 * removal, NMS per level and the post-NMS top-n (torchvision RegionProposalNetwork, eval).
 * @param net (const MaskRCNN*)
 * @param obj (Tensor**)
 * @param del (Tensor**)
 * @param b (int)
 * @param img_h (int)
 * @param img_w (int)
 * @param out (FloatBuf*)
 * @return (int)
 */
static int rpn_proposals(const MaskRCNN* net, Tensor** obj, Tensor** del, int b, int img_h,
                         int img_w, FloatBuf* out) {
    const MaskRCNNConfig* c = &net->cfg;
    int A                   = c->num_anchors;
    int S                   = A / 3;
    const float ratios[3]   = {0.5f, 1.0f, 2.0f};
    FloatBuf boxes = {0}, scores = {0};
    int* levels = NULL;
    int rc      = 0;
    for (int l = 0; l < RPN_LEVELS && rc == 0; l++) {
        int Hl = obj[l]->shape[2], Wl = obj[l]->shape[3], n = Hl * Wl * A;
        const float* od = (const float*)tensor_data_ptr(obj[l]);
        const float* dd = (const float*)tensor_data_ptr(del[l]);
        float sizes[16];
        for (int s = 0; s < S; s++)
            sizes[s] = 32.0f * (float)(1 << l) * exp2f((float)s / (float)S);
        float* anchors = cml_malloc((size_t)n * 4 * sizeof(float));
        Ranked* rank   = cml_malloc((size_t)n * sizeof(Ranked));
        int* lv        = cml_realloc(levels, (boxes.len / 4 + (size_t)n) * sizeof(int));
        if (lv)
            levels = lv;
        if (!od || !dd || !anchors || !rank || !lv ||
            cml_anchor_grid(sizes, S, ratios, 3, Hl, Wl, img_h / Hl, img_w / Wl, anchors) != n) {
            rc = -1;
        } else {
            for (int i = 0; i < n; i++) {
                int a = i % A, y = (i / A) / Wl, x = (i / A) % Wl;
                rank[i] = (Ranked){od[(((size_t)b * A + a) * Hl + y) * Wl + x], i};
            }
            qsort(rank, (size_t)n, sizeof(Ranked), rank_desc);
            int k = c->rpn_pre_nms_top_n < n ? c->rpn_pre_nms_top_n : n;
            for (int t = 0; t < k && rc == 0; t++) {
                int i = rank[t].index, a = i % A, y = (i / A) / Wl, x = (i / A) % Wl;
                float d[4], box[4], score = sigmoidf(rank[t].score);
                for (int j = 0; j < 4; j++)
                    d[j] = dd[(((size_t)b * 4 * A + a * 4 + j) * Hl + y) * Wl + x];
                const float unit[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                cml_box_decode(anchors + (size_t)i * 4, d, 1, unit, logf(1000.0f / 16.0f), box);
                clip_box(box, img_w, img_h);
                if (box[2] - box[0] < 1e-3f || box[3] - box[1] < 1e-3f)
                    continue;
                levels[boxes.len / 4] = l;
                rc = buf_push(&boxes, box, 4) || buf_push(&scores, &score, 1) ? -1 : 0;
            }
        }
        cml_free(anchors);
        cml_free(rank);
    }
    int n     = (int)scores.len;
    int* keep = rc == 0 && n > 0 ? cml_malloc((size_t)n * sizeof(int)) : NULL;
    int kept  = keep ? cml_nms(boxes.data, scores.data, levels, n, c->rpn_nms_thresh, keep) : 0;
    if (kept > c->rpn_post_nms_top_n)
        kept = c->rpn_post_nms_top_n;
    for (int i = 0; i < kept && rc == 0; i++)
        rc = buf_push(out, boxes.data + (size_t)keep[i] * 4, 4);
    if (n > 0 && !keep)
        rc = -1;
    cml_free(keep);
    cml_free(levels);
    cml_free(boxes.data);
    cml_free(scores.data);
    return rc;
}

/**
 * MultiScaleRoIAlign over P2-P5: each box (image @p b) is pooled from level
 * floor(4 + log2(sqrt(area) / 224) + 1e-6) clamped to the available levels.
 * @param feats (Tensor**)
 * @param img_h (int)
 * @param boxes (const float*)
 * @param n (int)
 * @param b (int)
 * @param size (int)
 * @return (Tensor*)
 */
static Tensor* multiscale_roi_align(Tensor** feats, int img_h, const float* boxes, int n, int b,
                                    int size) {
    float scale[ROI_LEVELS];
    for (int l = 0; l < ROI_LEVELS; l++)
        scale[l] = exp2f(rintf(log2f((float)feats[l]->shape[2] / (float)img_h)));
    float k_min = -log2f(scale[0]), k_max = -log2f(scale[ROI_LEVELS - 1]);
    int C = feats[0]->shape[1], shape[4] = {n, C, size, size};
    size_t per_roi = (size_t)C * size * size;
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
    for (int l = 0; ok && l < ROI_LEVELS; l++) {
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (level[i] != l)
                continue;
            float* r = rois + (size_t)m * 5;
            r[0]     = (float)b;
            memcpy(r + 1, boxes + (size_t)i * 4, 4 * sizeof(float));
            which[m++] = i;
        }
        if (m == 0)
            continue;
        int rshape[2]   = {m, 5};
        TensorConfig tc = {
            .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
        Tensor* rt      = tensor_from_data(rois, rshape, 2, &tc);
        Tensor* pooled  = rt ? cml_roi_align(feats[l], rt, size, size, scale[l], 2, true) : NULL;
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

/**
 * Box head + postprocess for one image: class softmax, per-class (10, 10, 5, 5) decoding,
 * clipping, score > thresh, small-box removal, per-class NMS and the top detections.
 * @param net (const MaskRCNN*)
 * @param feats (Tensor**)
 * @param props (const float*)
 * @param P (int)
 * @param b (int)
 * @param img_h (int)
 * @param img_w (int)
 * @param det_boxes (FloatBuf*)
 * @param det_scores (FloatBuf*)
 * @param det_labels (FloatBuf*)
 * @return (int)
 */
static int box_head(const MaskRCNN* net, Tensor** feats, const float* props, int P, int b,
                    int img_h, int img_w, FloatBuf* det_boxes, FloatBuf* det_scores,
                    FloatBuf* det_labels) {
    const MaskRCNNConfig* c = &net->cfg;
    int NC                  = c->num_classes;
    int R                   = c->roi_output_size;
    Tensor* pooled          = multiscale_roi_align(feats, img_h, props, P, b, R);
    if (!pooled)
        return -1;
    int flat[2]    = {P, feats[0]->shape[1] * R * R};
    Tensor* x      = uop_reshape_to(pooled, flat, 2);
    x              = x ? module_forward(net->fc6, x) : NULL;
    x              = x ? module_forward(net->fc7, uop_relu(x)) : NULL;
    x              = x ? uop_relu(x) : NULL;
    Tensor* logits = x ? module_forward(net->cls_score, x) : NULL;
    Tensor* deltas = x ? module_forward(net->bbox_pred, x) : NULL;
    if (!logits || !deltas) {
        tensor_free(pooled);
        return -1;
    }
    hold(logits);
    hold(deltas);
    int rc          = tensor_ensure_executed(logits) || tensor_ensure_executed(deltas) ? -1 : 0;
    const float* ld = rc == 0 ? (const float*)tensor_data_ptr(logits) : NULL;
    const float* dd = rc == 0 ? (const float*)tensor_data_ptr(deltas) : NULL;
    FloatBuf cb = {0}, cs = {0};
    int* cl     = cml_malloc((size_t)P * (NC > 1 ? NC - 1 : 1) * sizeof(int));
    float* prob = cml_malloc((size_t)NC * sizeof(float));
    int n       = 0;
    if (!ld || !dd || !cl || !prob)
        rc = -1;
    const float wts[4] = {10.0f, 10.0f, 5.0f, 5.0f};
    for (int i = 0; rc == 0 && i < P; i++) {
        const float* row = ld + (size_t)i * NC;
        float mx = row[0], sum = 0.0f;
        for (int j = 1; j < NC; j++)
            mx = fmaxf(mx, row[j]);
        for (int j = 0; j < NC; j++)
            sum += (prob[j] = expf(row[j] - mx));
        for (int j = 1; j < NC && rc == 0; j++) {
            float s = prob[j] / sum, box[4];
            cml_box_decode(props + (size_t)i * 4, dd + ((size_t)i * NC + j) * 4, 1, wts,
                           logf(1000.0f / 16.0f), box);
            clip_box(box, img_w, img_h);
            if (!(s > c->box_score_thresh) || box[2] - box[0] < 1e-2f || box[3] - box[1] < 1e-2f)
                continue;
            cl[n++] = j;
            rc      = buf_push(&cb, box, 4) || buf_push(&cs, &s, 1) ? -1 : 0;
        }
    }
    int* keep = rc == 0 && n > 0 ? cml_malloc((size_t)n * sizeof(int)) : NULL;
    int kept  = keep ? cml_nms(cb.data, cs.data, cl, n, c->box_nms_thresh, keep) : 0;
    if (n > 0 && (!keep || kept < 0))
        rc = -1;
    if (kept > c->detections_per_img)
        kept = c->detections_per_img;
    for (int i = 0; rc == 0 && i < kept; i++) {
        float label = (float)cl[keep[i]];
        rc          = buf_push(det_boxes, cb.data + (size_t)keep[i] * 4, 4) ||
                     buf_push(det_scores, cs.data + keep[i], 1) || buf_push(det_labels, &label, 1)
                          ? -1
                          : 0;
    }
    cml_free(keep);
    cml_free(cl);
    cml_free(prob);
    cml_free(cb.data);
    cml_free(cs.data);
    tensor_release(logits);
    tensor_release(deltas);
    tensor_free(pooled);
    return rc;
}

/**
 * Mask head for @p D detections of image @p b: RoIAlign, 4 conv+ReLU, deconv+ReLU, 1x1 logits;
 * appends the sigmoid of each detection's predicted-class channel to @p masks.
 * @param net (const MaskRCNN*)
 * @param feats (Tensor**)
 * @param boxes (const float*)
 * @param labels (const float*)
 * @param D (int)
 * @param b (int)
 * @param img_h (int)
 * @param masks (FloatBuf*)
 * @return (int)
 */
static int mask_head(const MaskRCNN* net, Tensor** feats, const float* boxes, const float* labels,
                     int D, int b, int img_h, FloatBuf* masks) {
    Tensor* pooled = multiscale_roi_align(feats, img_h, boxes, D, b, net->cfg.mask_output_size);
    if (!pooled)
        return -1;
    Tensor* x = module_forward(net->mask_fcn, pooled);
    x         = x ? module_forward(net->mask_deconv, x) : NULL;
    x         = x ? module_forward(net->mask_logits, uop_relu(x)) : NULL;
    if (!x) {
        tensor_free(pooled);
        return -1;
    }
    hold(x);
    int rc          = tensor_ensure_executed(x);
    const float* md = rc == 0 ? (const float*)tensor_data_ptr(x) : NULL;
    size_t plane    = (size_t)x->shape[2] * x->shape[3];
    float* tmp      = cml_malloc(plane * sizeof(float));
    rc              = md && tmp ? 0 : -1;
    for (int d = 0; rc == 0 && d < D; d++) {
        const float* src = md + ((size_t)d * net->cfg.num_classes + (size_t)labels[d]) * plane;
        for (size_t i = 0; i < plane; i++)
            tmp[i] = sigmoidf(src[i]);
        rc = buf_push(masks, tmp, plane);
    }
    cml_free(tmp);
    tensor_release(x);
    tensor_free(pooled);
    return rc;
}

/**
 * Wrap @p n floats from @p data as a caller-owned CPU tensor of the given shape (NULL if n == 0).
 * @param data (const float*)
 * @param shape (const int*)
 * @param ndim (int)
 * @return (Tensor*)
 */
static Tensor* to_tensor(const float* data, const int* shape, int ndim) {
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    return shape[0] > 0 ? tensor_from_data(data, shape, ndim, &tc) : NULL;
}

static Tensor* mask_rcnn_forward(Module* module, Tensor* input);

/**
 * Free the tensors of a MaskRCNNDetections and zero it.
 * @param dets (MaskRCNNDetections*)
 * @return (void)
 */
void cml_zoo_mask_rcnn_detections_free(MaskRCNNDetections* dets) {
    if (!dets)
        return;
    tensor_free(dets->boxes);
    tensor_free(dets->scores);
    tensor_free(dets->labels);
    tensor_free(dets->image_ids);
    tensor_free(dets->masks);
    memset(dets, 0, sizeof(*dets));
}

/**
 * Eval-mode Mask R-CNN inference (see mask_rcnn.h for the output layout).
 * @param model (Module*)
 * @param images (Tensor*)
 * @param out (MaskRCNNDetections*)
 * @return (int)
 */
int cml_zoo_mask_rcnn_detect(Module* model, Tensor* images, MaskRCNNDetections* out) {
    if (!out)
        return -1;
    memset(out, 0, sizeof(*out));
    MaskRCNN* net = (MaskRCNN*)model;
    if (!net || net->base.forward != mask_rcnn_forward || !images || images->ndim != 4)
        return -1;
    if (net->base.training) {
        LOG_ERROR("Mask R-CNN: training-mode losses are not implemented; call "
                  "module_set_training(model, false)");
        return -1;
    }
    int B = images->shape[0], H = images->shape[2], W = images->shape[3];
    Tensor *c[4], *feats[RPN_LEVELS], *obj[RPN_LEVELS], *del[RPN_LEVELS];
    if (zoo_resnet50_body_features(net->backbone, images, c) != 0 ||
        zoo_fpn_features(net->fpn, c, feats) != 0)
        return -1;
    feats[4] = module_forward(net->pool, feats[3]);
    for (int l = 0; l < RPN_LEVELS; l++) {
        Tensor* t = feats[l] ? module_forward(net->rpn_conv, feats[l]) : NULL;
        t         = t ? uop_relu(t) : NULL;
        obj[l]    = t ? module_forward(net->rpn_cls, t) : NULL;
        del[l]    = t ? module_forward(net->rpn_bbox, t) : NULL;
        if (!obj[l] || !del[l])
            return -1;
    }
    Tensor* held[ROI_LEVELS + 2 * RPN_LEVELS];
    int nh = 0;
    for (int l = 0; l < ROI_LEVELS; l++)
        held[nh++] = feats[l];
    for (int l = 0; l < RPN_LEVELS; l++) {
        held[nh++] = obj[l];
        held[nh++] = del[l];
    }
    for (int i = 0; i < nh; i++)
        hold(held[i]);
    int rc = 0;
    for (int i = 0; i < nh && rc == 0; i++)
        rc = tensor_ensure_executed(held[i]);

    FloatBuf boxes = {0}, scores = {0}, labels = {0}, ids = {0}, masks = {0};
    for (int b = 0; b < B && rc == 0; b++) {
        FloatBuf props = {0};
        size_t first   = scores.len;
        rc             = rpn_proposals(net, obj, del, b, H, W, &props);
        int P          = (int)(props.len / 4);
        if (rc == 0 && P > 0)
            rc = box_head(net, feats, props.data, P, b, H, W, &boxes, &scores, &labels);
        int D = (int)(scores.len - first);
        if (rc == 0 && D > 0)
            rc =
                mask_head(net, feats, boxes.data + first * 4, labels.data + first, D, b, H, &masks);
        float id = (float)b;
        for (int d = 0; rc == 0 && d < D; d++)
            rc = buf_push(&ids, &id, 1);
        cml_free(props.data);
    }
    for (int i = 0; i < nh; i++)
        tensor_release(held[i]);

    int N  = (int)scores.len;
    int Mo = 2 * net->cfg.mask_output_size;
    if (rc == 0 && N > 0) {
        int s4[2] = {N, 4}, s1[1] = {N}, sm[4] = {N, 1, Mo, Mo};
        out->num_detections = N;
        out->boxes          = to_tensor(boxes.data, s4, 2);
        out->scores         = to_tensor(scores.data, s1, 1);
        out->labels         = to_tensor(labels.data, s1, 1);
        out->image_ids      = to_tensor(ids.data, s1, 1);
        out->masks          = to_tensor(masks.data, sm, 4);
        if (!out->boxes || !out->scores || !out->labels || !out->image_ids || !out->masks) {
            cml_zoo_mask_rcnn_detections_free(out);
            rc = -1;
        }
    }
    cml_free(boxes.data);
    cml_free(scores.data);
    cml_free(labels.data);
    cml_free(ids.data);
    cml_free(masks.data);
    return rc;
}

/**
 * Module forward: cml_zoo_mask_rcnn_detect packed as caller-owned
 * [N, 7 + (2*mask_output_size)^2] rows (image_id, x1, y1, x2, y2, score, label, mask...).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* mask_rcnn_forward(Module* module, Tensor* input) {
    MaskRCNNDetections d;
    if (cml_zoo_mask_rcnn_detect(module, input, &d) != 0 || d.num_detections == 0)
        return NULL;
    int N = d.num_detections, mm = d.masks->shape[2] * d.masks->shape[3], cols = 7 + mm;
    int shape[2]    = {N, cols};
    Tensor* out     = tensor_create(DTYPE_FLOAT32, DEVICE_CPU, 2, shape, false);
    float* o        = out ? (float*)tensor_data_ptr(out) : NULL;
    const float* bx = (const float*)tensor_data_ptr(d.boxes);
    const float* sc = (const float*)tensor_data_ptr(d.scores);
    const float* lb = (const float*)tensor_data_ptr(d.labels);
    const float* id = (const float*)tensor_data_ptr(d.image_ids);
    const float* mk = (const float*)tensor_data_ptr(d.masks);
    for (int i = 0; o && i < N; i++) {
        float* row = o + (size_t)i * cols;
        row[0]     = id[i];
        memcpy(row + 1, bx + (size_t)i * 4, 4 * sizeof(float));
        row[5] = sc[i];
        row[6] = lb[i];
        memcpy(row + 7, mk + (size_t)i * mm, (size_t)mm * sizeof(float));
    }
    cml_zoo_mask_rcnn_detections_free(&d);
    return out;
}

/**
 * Free every Mask R-CNN submodule.
 * @param module (Module*)
 * @return (void)
 */
static void mask_rcnn_free(Module* module) {
    MaskRCNN* net = (MaskRCNN*)module;
    for (int i = 0; i < NUM_MODULES; i++)
        module_free(net->all[i]);
    cml_free(net);
}

/**
 * Four 3x3 conv+ReLU layers (torchvision MaskRCNNHeads).
 * @param ch (int)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
static Module* create_mask_fcn(int ch, DType dtype, DeviceType device) {
    Sequential* seq = nn_sequential();
    for (int i = 0; seq && i < 4; i++) {
        Module* conv = (Module*)nn_conv2d(ch, ch, 3, 1, 1, 1, true, dtype, device);
        Module* relu = (Module*)nn_relu(false);
        if (!conv || !relu || sequential_add(seq, conv) != 0 || sequential_add(seq, relu) != 0) {
            module_free((Module*)seq);
            return NULL;
        }
    }
    return (Module*)seq;
}

/**
 * Build Mask R-CNN from @p cfg (see mask_rcnn.h).
 * @param cfg (const MaskRCNNConfig*)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (Module*)
 */
Module* cml_zoo_mask_rcnn_create(const MaskRCNNConfig* cfg, DType dtype, DeviceType device) {
    MaskRCNNConfig d  = cml_zoo_mask_rcnn_default_config();
    MaskRCNNConfig c  = cfg ? *cfg : d;
    int* ints[]       = {&c.num_classes,       &c.num_anchors,        &c.fpn_channels,
                         &c.roi_output_size,   &c.mask_output_size,   &c.representation_size,
                         &c.rpn_pre_nms_top_n, &c.rpn_post_nms_top_n, &c.detections_per_img};
    const int* defs[] = {&d.num_classes,       &d.num_anchors,        &d.fpn_channels,
                         &d.roi_output_size,   &d.mask_output_size,   &d.representation_size,
                         &d.rpn_pre_nms_top_n, &d.rpn_post_nms_top_n, &d.detections_per_img};
    for (int i = 0; i < 9; i++)
        if (*ints[i] <= 0)
            *ints[i] = *defs[i];
    if (c.rpn_nms_thresh <= 0.0f)
        c.rpn_nms_thresh = d.rpn_nms_thresh;
    if (c.box_score_thresh <= 0.0f)
        c.box_score_thresh = d.box_score_thresh;
    if (c.box_nms_thresh <= 0.0f)
        c.box_nms_thresh = d.box_nms_thresh;
    if (c.num_anchors % 3 != 0 || c.num_anchors > 48 || c.num_classes < 2) {
        LOG_ERROR("Mask R-CNN: num_anchors must be a multiple of 3 (<= 48), num_classes >= 2");
        return NULL;
    }

    MaskRCNN* net = cml_calloc(1, sizeof(MaskRCNN));
    if (!net)
        return NULL;
    if (module_init((Module*)net, "MaskRCNN", mask_rcnn_forward, mask_rcnn_free) != 0) {
        cml_free(net);
        return NULL;
    }
    net->cfg = c;

    int ch = c.fpn_channels, A = c.num_anchors, NC = c.num_classes, rep = c.representation_size;
    int fpn_in[4] = {256, 512, 1024, 2048};
    net->backbone = zoo_resnet50_body(dtype, device);
    net->fpn      = zoo_fpn_create(fpn_in, 4, 2, ch, dtype, device);
    net->pool     = (Module*)nn_maxpool2d(1, 2, 0, 1, false);
    net->rpn_conv = (Module*)nn_conv2d(ch, ch, 3, 1, 1, 1, true, dtype, device);
    net->rpn_cls  = (Module*)nn_conv2d(ch, A, 1, 1, 0, 1, true, dtype, device);
    net->rpn_bbox = (Module*)nn_conv2d(ch, 4 * A, 1, 1, 0, 1, true, dtype, device);
    net->fc6 =
        (Module*)nn_linear(ch * c.roi_output_size * c.roi_output_size, rep, dtype, device, true);
    net->fc7         = (Module*)nn_linear(rep, rep, dtype, device, true);
    net->cls_score   = (Module*)nn_linear(rep, NC, dtype, device, true);
    net->bbox_pred   = (Module*)nn_linear(rep, NC * 4, dtype, device, true);
    net->mask_fcn    = create_mask_fcn(ch, dtype, device);
    net->mask_deconv = (Module*)nn_conv_transpose2d(ch, ch, 2, 2, 0, 0, true, dtype, device);
    net->mask_logits = (Module*)nn_conv2d(ch, NC, 1, 1, 0, 1, true, dtype, device);

    const char* names[NUM_MODULES] = {"backbone",
                                      "fpn",
                                      "fpn.pool",
                                      "rpn.conv",
                                      "rpn.cls_logits",
                                      "rpn.bbox_pred",
                                      "roi_heads.fc6",
                                      "roi_heads.fc7",
                                      "roi_heads.cls_score",
                                      "roi_heads.bbox_pred",
                                      "mask_head.mask_fcn",
                                      "mask_head.conv5_mask",
                                      "mask_head.mask_fcn_logits"};
    for (int i = 0; i < NUM_MODULES; i++) {
        if (!net->all[i] || module_adopt((Module*)net, net->all[i], names[i]) != 0) {
            module_free((Module*)net);
            return NULL;
        }
    }

    LOG_INFO("Created Mask R-CNN (%d classes, %d anchors, FPN %d, ROI %dx%d, mask %dx%d)", NC, A,
             ch, c.roi_output_size, c.roi_output_size, 2 * c.mask_output_size,
             2 * c.mask_output_size);
    return (Module*)net;
}
