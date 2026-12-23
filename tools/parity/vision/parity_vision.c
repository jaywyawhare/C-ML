#include "cml.h"
#include "nn.h"
#include "core/safetensors.h"
#include "nn/roi_ops.h"
#include "zoo/zoo.h"
#include "zoo/efficientnet.h"
#include "zoo/yolov8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LEAVES 8192

typedef struct {
    Tensor* t;
    char path[512];
    char kind;
} Leaf;

static Leaf g_leaves[MAX_LEAVES];
static int g_num_leaves;

/** @brief True if @p t is a parameter or buffer of @p m or any of its descendants. */
static int module_holds(const Module* m, const Tensor* t) {
    for (int i = 0; i < m->num_parameters; i++)
        if (m->parameters[i] && m->parameters[i]->tensor == t)
            return 1;
    for (int i = 0; i < m->num_buffers; i++)
        if (m->buffers[i] == t)
            return 1;
    for (int i = 0; i < m->num_children; i++)
        if (module_holds(m->children[i], t))
            return 1;
    return 0;
}

/** @brief True if @p t was already collected. */
static int seen(const Tensor* t) {
    for (int i = 0; i < g_num_leaves; i++)
        if (g_leaves[i].t == t)
            return 1;
    return 0;
}

/** @brief Record one leaf tensor under @p prefix. */
static void add_leaf(Tensor* t, const char* prefix, const char* name, char kind) {
    if (!t || seen(t) || g_num_leaves >= MAX_LEAVES)
        return;
    Leaf* l = &g_leaves[g_num_leaves++];
    l->t    = t;
    l->kind = kind;
    snprintf(l->path, sizeof(l->path), "%s%s", prefix, name ? name : "?");
}

/** @brief Depth-first leaf collection: own tensors not held by a child, then children in order. */
static void collect(const Module* m, const char* prefix) {
    for (int i = 0; i < m->num_parameters; i++) {
        Parameter* p = m->parameters[i];
        int child    = 0;
        for (int c = 0; p && c < m->num_children && !child; c++)
            child = module_holds(m->children[c], p->tensor);
        if (p && !child)
            add_leaf(p->tensor, prefix, p->name, 'P');
    }
    for (int i = 0; i < m->num_buffers; i++) {
        int child = 0;
        for (int c = 0; c < m->num_children && !child; c++)
            child = module_holds(m->children[c], m->buffers[i]);
        if (!child)
            add_leaf(m->buffers[i], prefix, m->buffer_names ? m->buffer_names[i] : "buf", 'B');
    }
    for (int c = 0; c < m->num_children; c++) {
        char sub[512];
        snprintf(sub, sizeof(sub), "%s%d:%s/", prefix, c, m->children[c]->name);
        collect(m->children[c], sub);
    }
}

/** @brief Build the small parity configuration of model @p name. */
static Module* build(const char* name) {
    DType f      = DTYPE_FLOAT32;
    DeviceType d = DEVICE_CPU;
    if (!strcmp(name, "resnet18"))
        return cml_zoo_resnet18_create(10, f, d);
    if (!strcmp(name, "resnet50"))
        return cml_zoo_resnet50_create(10, f, d);
    if (!strcmp(name, "vit")) {
        ViTConfig c = {.image_size  = 32,
                       .patch_size  = 8,
                       .num_classes = 10,
                       .n_layer     = 2,
                       .n_head      = 4,
                       .hidden_size = 64,
                       .mlp_dim     = 128};
        return cml_zoo_vit_create(&c, f, d);
    }
    if (!strcmp(name, "convnext")) {
        ConvNeXtConfig c = {.dims = {16, 32, 64, 128}, .depths = {1, 1, 2, 1}};
        return cml_zoo_convnext_create(&c, 10, f, d);
    }
    if (!strcmp(name, "effb0")) {
        EfficientNetConfig c = efficientnet_b0_config(10);
        return cml_zoo_efficientnet_b0(&c);
    }
    if (!strcmp(name, "effb2")) {
        EfficientNetConfig c = efficientnet_b2_config(10);
        return cml_zoo_efficientnet_b2(&c);
    }
    if (!strcmp(name, "effb5")) {
        EfficientNetConfig c = efficientnet_b5_config(10);
        return cml_zoo_efficientnet_b5(&c);
    }
    if (!strcmp(name, "inception"))
        return cml_zoo_inception_v3_create(10, f, d);
    if (!strcmp(name, "retinanet")) {
        RetinaNetConfig c = {.num_classes = 91, .num_anchors = 9, .fpn_channels = 256};
        return cml_zoo_retinanet_create(&c, f, d);
    }
    if (!strcmp(name, "unet")) {
        CMLUNetConfig c = {.in_channels = 1, .num_classes = 2, .depth = 2, .base_filters = 4};
        return cml_zoo_unet_create(&c, f, d);
    }
    if (!strcmp(name, "unet3d")) {
        CMLUNet3DConfig c = {.in_channels = 1, .num_classes = 2, .depth = 2, .base_filters = 2};
        return cml_zoo_unet3d_create(&c, f, d);
    }
    if (!strcmp(name, "maskrcnn")) {
        MaskRCNNConfig c = cml_zoo_mask_rcnn_default_config();
        c.num_classes    = 5;
        return cml_zoo_mask_rcnn_create(&c, f, d);
    }
    return NULL;
}

/** @brief Copy the ordered tensors t00000.. of @p path into the collected leaves. */
static int load_leaves(const char* path) {
    SafeTensorsContext* ctx = safetensors_open_read(path);
    if (!ctx)
        return -1;
    int n = safetensors_get_num_tensors(ctx);
    if (n != g_num_leaves) {
        fprintf(stderr, "weights: %d tensors, model has %d leaves\n", n, g_num_leaves);
        safetensors_close(ctx);
        return -1;
    }
    int rc = 0;
    for (int i = 0; i < n && rc == 0; i++) {
        char key[32];
        snprintf(key, sizeof(key), "t%05d", i);
        Tensor* src = safetensors_read_tensor(ctx, key);
        Tensor* dst = g_leaves[i].t;
        float* dd   = dst ? (float*)tensor_data_ptr(dst) : NULL;
        if (!src || !dd || src->numel != dst->numel) {
            fprintf(stderr, "leaf %d (%s): size mismatch\n", i, g_leaves[i].path);
            rc = -1;
        } else {
            memcpy(dd, tensor_data_ptr(src), dst->numel * sizeof(float));
        }
        tensor_free(src);
    }
    safetensors_close(ctx);
    return rc;
}

/** @brief Write the leaf list (kind, path, shape) of a model. */
static int dump_keys(const char* out_path) {
    FILE* fp = fopen(out_path, "w");
    if (!fp)
        return -1;
    for (int i = 0; i < g_num_leaves; i++) {
        Tensor* t = g_leaves[i].t;
        fprintf(fp, "%c %s", g_leaves[i].kind, g_leaves[i].path);
        for (int k = 0; k < t->ndim; k++)
            fprintf(fp, " %d", t->shape[k]);
        fprintf(fp, "\n");
    }
    fclose(fp);
    return 0;
}

typedef struct {
    SafeTensorsContext* ctx;
    int count;
} Out;

/** @brief Execute @p t and write it to the output file under @p name. */
static int put(Out* o, const char* name, Tensor* t) {
    if (!t || tensor_ensure_executed(t) != 0) {
        fprintf(stderr, "output %s missing\n", name);
        return -1;
    }
    o->count++;
    return safetensors_write_tensor(o->ctx, name, t);
}

/** @brief Wrap @p n ints as a float tensor. */
static Tensor* ints_tensor(const int* v, int n) {
    TensorConfig tc = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    float* f = malloc((size_t)(n > 0 ? n : 1) * sizeof(float));
    for (int i = 0; i < n; i++)
        f[i] = (float)v[i];
    int shape[1] = {n > 0 ? n : 1};
    if (n == 0)
        f[0] = -1.0f;
    Tensor* t = tensor_from_data(f, shape, 1, &tc);
    free(f);
    return t;
}

/** @brief Read tensor @p name from @p ctx or report it. */
static Tensor* need(SafeTensorsContext* ctx, const char* name) {
    Tensor* t = safetensors_read_tensor(ctx, name);
    if (!t)
        fprintf(stderr, "input %s missing\n", name);
    return t;
}

/** @brief cml_roi_align / cml_nms / cml_multiscale_roi_align / YOLOv8 decode on given inputs. */
static int run_op(const char* op, SafeTensorsContext* in, Out* o) {
    if (!strcmp(op, "roi_align")) {
        Tensor *x = need(in, "x"), *rois = need(in, "rois"), *meta = need(in, "meta");
        if (!x || !rois || !meta)
            return -1;
        const float* m = tensor_data_ptr(meta);
        Tensor* y = cml_roi_align(x, rois, (int)m[0], (int)m[1], m[2], (int)m[3], m[4] != 0.0f);
        return put(o, "out", y);
    }
    if (!strcmp(op, "nms")) {
        Tensor *b = need(in, "boxes"), *s = need(in, "scores"), *c = need(in, "cats"),
               *m = need(in, "meta");
        if (!b || !s || !c || !m)
            return -1;
        int n           = s->shape[0];
        int* cats       = malloc((size_t)n * sizeof(int));
        int* keep       = malloc((size_t)n * sizeof(int));
        const float* cf = tensor_data_ptr(c);
        for (int i = 0; i < n; i++)
            cats[i] = (int)cf[i];
        const float* mf = tensor_data_ptr(m);
        int k1          = cml_nms(tensor_data_ptr(b), tensor_data_ptr(s), NULL, n, mf[0], keep);
        int rc          = put(o, "keep", ints_tensor(keep, k1));
        int k2          = cml_nms(tensor_data_ptr(b), tensor_data_ptr(s), cats, n, mf[0], keep);
        rc              = rc ? rc : put(o, "keep_batched", ints_tensor(keep, k2));
        free(cats);
        free(keep);
        return rc;
    }
    if (!strcmp(op, "interpolate")) {
        Tensor *x = need(in, "x"), *g = need(in, "g"), *meta = need(in, "meta");
        if (!x || !g || !meta)
            return -1;
        const float* m = tensor_data_ptr(meta);
        int size[3]    = {(int)m[3], (int)m[4], (int)m[5]};
        tensor_set_requires_grad(x, true);
        Tensor* y = NULL;
        if (m[2] > 0.0f) {
            Upsample* up = nn_upsample(m[2], NULL, 0, (UpsampleMode)m[0], m[1] != 0.0f);
            y            = up ? module_forward((Module*)up, x) : NULL;
            module_free((Module*)up);
        } else {
            y = f_interpolate(x, size, x->ndim - 2, (UpsampleMode)m[0], m[1] != 0.0f);
        }
        Tensor* loss = y ? tensor_sum(tensor_mul(y, g), -1, false) : NULL;
        if (!loss || tensor_ensure_executed(loss) != 0)
            return -1;
        cml_backward(loss, NULL, false, false);
        int rc = put(o, "y", y);
        return rc ? rc : put(o, "grad", x->grad);
    }
    if (!strcmp(op, "yolo_decode")) {
        Tensor* lv[3] = {need(in, "l0"), need(in, "l1"), need(in, "l2")};
        Tensor* m     = need(in, "meta");
        if (!lv[0] || !lv[1] || !lv[2] || !m)
            return -1;
        const float* mf = tensor_data_ptr(m);
        YOLOv8Detections det;
        if (cml_zoo_yolov8_decode(lv, mf[0], mf[1], (int)mf[2], &det) != 0)
            return -1;
        int rc = 0;
        for (int b = 0; b < det.batch && rc == 0; b++) {
            char name[32];
            snprintf(name, sizeof(name), "count%d", b);
            rc = put(o, name, ints_tensor(&det.counts[b], 1));
        }
        if (rc == 0 && det.num_detections > 0) {
            rc = put(o, "boxes", det.boxes);
            rc = rc ? rc : put(o, "scores", det.scores);
            rc = rc ? rc : put(o, "labels", det.labels);
        }
        rc = rc ? rc : put(o, "decoded", det.decoded);
        cml_zoo_yolov8_detections_free(&det);
        return rc;
    }
    return -1;
}

/** @brief Run model @p name on input x and write its outputs. */
static int run_model(const char* name, Module* model, SafeTensorsContext* in, Out* o) {
    Tensor* x = need(in, "x");
    if (!x)
        return -1;
    if (!strncmp(name, "unet", 4)) {
        Tensor* g = need(in, "g");
        tensor_set_requires_grad(x, true);
        Tensor* y    = g ? module_forward(model, x) : NULL;
        Tensor* loss = y ? tensor_sum(tensor_mul(y, g), -1, false) : NULL;
        if (!loss || tensor_ensure_executed(loss) != 0)
            return -1;
        cml_backward(loss, NULL, false, false);
        int rc = put(o, "out", y);
        rc     = rc ? rc : put(o, "grad_x", x->grad);
        return rc ? rc : put(o, "grad_w0", model->parameters[0]->tensor->grad);
    }
    if (strcmp(name, "maskrcnn") != 0)
        return put(o, "out", module_forward(model, x));

    Tensor *feats[5], *obj[5], *del[5];
    if (cml_zoo_mask_rcnn_features(model, x, feats, obj, del) != 0)
        return -1;
    int rc = 0;
    for (int l = 0; l < 5 && rc == 0; l++) {
        char k[32];
        snprintf(k, sizeof(k), "feat%d", l);
        rc = put(o, k, feats[l]);
        snprintf(k, sizeof(k), "obj%d", l);
        rc = rc ? rc : put(o, k, obj[l]);
        snprintf(k, sizeof(k), "del%d", l);
        rc = rc ? rc : put(o, k, del[l]);
    }
    Tensor* boxes = need(in, "boxes");
    if (rc == 0 && boxes) {
        int n = boxes->shape[0];
        for (int s = 0; s < 2 && rc == 0; s++) {
            int size = s ? 14 : 7;
            for (int al = 0; al < 2 && rc == 0; al++) {
                Tensor* y = cml_multiscale_roi_align(feats, 4, x->shape[2], tensor_data_ptr(boxes),
                                                     NULL, n, size, 2, al);
                char k[32];
                snprintf(k, sizeof(k), "msroi%d_a%d", size, al);
                rc = put(o, k, y);
                tensor_free(y);
            }
        }
    }
    MaskRCNNDetections det;
    if (rc == 0 && cml_zoo_mask_rcnn_detect(model, x, &det) == 0) {
        if (det.num_detections > 0) {
            rc = put(o, "det_boxes", det.boxes);
            rc = rc ? rc : put(o, "det_scores", det.scores);
            rc = rc ? rc : put(o, "det_labels", det.labels);
            rc = rc ? rc : put(o, "det_masks", det.masks);
        }
        cml_zoo_mask_rcnn_detections_free(&det);
    } else if (rc == 0) {
        rc = -1;
    }
    return rc;
}

/** @brief parity_vision <model|op> keys <out.txt> | run <weights> <in> <out>. */
int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s <model> keys <out.txt> | <model> run <w> <in> <out> | "
                "op <name> <in> <out>\n",
                argv[0]);
        return 2;
    }
    cml_init();
    int rc = 1;
    if (!strcmp(argv[1], "op") && argc >= 5) {
        SafeTensorsContext* in = safetensors_open_read(argv[3]);
        Out o                  = {safetensors_open_write(argv[4]), 0};
        rc                     = in && o.ctx && run_op(argv[2], in, &o) == 0 ? 0 : 1;
        if (o.ctx)
            safetensors_close(o.ctx);
        if (in)
            safetensors_close(in);
    } else {
        Module* model = build(argv[1]);
        if (!model) {
            fprintf(stderr, "unknown model %s\n", argv[1]);
            return 2;
        }
        module_set_training(model, false);
        collect(model, "");
        if (!strcmp(argv[2], "keys")) {
            rc = dump_keys(argv[3]) == 0 ? 0 : 1;
        } else if (!strcmp(argv[2], "run") && argc >= 6 && load_leaves(argv[3]) == 0) {
            SafeTensorsContext* in = safetensors_open_read(argv[4]);
            Out o                  = {safetensors_open_write(argv[5]), 0};
            rc                     = in && o.ctx && run_model(argv[1], model, in, &o) == 0 ? 0 : 1;
            if (o.ctx)
                safetensors_close(o.ctx);
            if (in)
                safetensors_close(in);
        }
        module_free(model);
    }
    cml_cleanup();
    return rc;
}
