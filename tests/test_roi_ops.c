#include <math.h>
#include <string.h>

#include "cml.h"
#include "nn/roi_ops.h"
#include "test_harness.h"

static const TensorConfig cpu = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

/**
 * True when the n floats of a and b differ by at most tol.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (int)
 * @param tol (float)
 * @return (int)
 */
static int close_to(const float* a, const float* b, int n, float tol) {
    for (int i = 0; i < n; i++)
        if (!(fabsf(a[i] - b[i]) <= tol))
            return 0;
    return 1;
}

/**
 * RoIAlign of [2, 1, 4, 4] planes f(y, x) = 4y + x (+100 for image 1) against hand values.
 * @param box (const float*) one (batch, x1, y1, x2, y2) row
 * @param out (int)
 * @param scale (float)
 * @param ratio (int)
 * @param aligned (bool)
 * @param want (const float*)
 * @return (int)
 */
static int roi_case(const float* box, int out, float scale, int ratio, bool aligned,
                    const float* want) {
    float img[32];
    for (int i = 0; i < 32; i++)
        img[i] = (float)(i % 16) + (i >= 16 ? 100.0f : 0.0f);
    int ish[4] = {2, 1, 4, 4}, rsh[2] = {1, 5};
    Tensor* in = tensor_from_data(img, ish, 4, &cpu);
    Tensor* r  = tensor_from_data(box, rsh, 2, &cpu);
    Tensor* o  = cml_roi_align(in, r, out, out, scale, ratio, aligned);
    int ok     = o && o->shape[0] == 1 && o->shape[1] == 1 && o->shape[2] == out &&
             close_to((const float*)tensor_data_ptr(o), want, out * out, 1e-5f);
    tensor_free(o);
    tensor_free(r);
    tensor_free(in);
    return ok;
}

static int test_roi_align_aligned_vs_legacy(void) {
    const float box[5]  = {0, 0, 0, 2, 2};
    const float half[1] = {2.5f};
    const float full[1] = {5.0f};
    return roi_case(box, 1, 1.0f, 2, true, half) && roi_case(box, 1, 1.0f, 2, false, full);
}

static int test_roi_align_border_clamp(void) {
    const float box[5]  = {0, 0, 0, 4, 4};
    const float want[4] = {5.0f, 6.75f, 12.0f, 13.75f};
    return roi_case(box, 2, 1.0f, 2, false, want);
}

static int test_roi_align_outside_is_zero(void) {
    const float box[5]  = {0, -4, -4, -2, -2};
    const float want[1] = {0.0f};
    return roi_case(box, 1, 1.0f, 1, false, want);
}

static int test_roi_align_scale_batch_adaptive(void) {
    const float half_scale[5] = {1, 0, 0, 4, 4};
    const float want_b1[1]    = {105.0f};
    const float adaptive[5]   = {0, 0, 0, 4, 4};
    const float want_ad[1]    = {9.375f};
    return roi_case(half_scale, 1, 0.5f, 2, false, want_b1) &&
           roi_case(adaptive, 1, 1.0f, 0, false, want_ad);
}

static int test_roi_align_rejects_bad_batch(void) {
    const float box[5] = {2, 0, 0, 2, 2};
    float img[16]      = {0};
    int ish[4] = {1, 1, 4, 4}, rsh[2] = {1, 5};
    Tensor* in = tensor_from_data(img, ish, 4, &cpu);
    Tensor* r  = tensor_from_data(box, rsh, 2, &cpu);
    Tensor* o  = cml_roi_align(in, r, 1, 1, 1.0f, 2, true);
    int ok     = o == NULL;
    tensor_free(o);
    tensor_free(r);
    tensor_free(in);
    return ok;
}

static int test_nms_reference(void) {
    const float boxes[16] = {0, 0, 10, 10, 1, 1, 11, 11, 20, 20, 30, 30, 0, 0, 10, 10};
    const float scores[4] = {0.9f, 0.8f, 0.7f, 0.95f};
    const int cats[4]     = {0, 0, 0, 1};
    int keep[4];
    int n_all = cml_nms(boxes, scores, NULL, 4, 0.5f, keep);
    int ok    = n_all == 2 && keep[0] == 3 && keep[1] == 2;
    int n_cat = cml_nms(boxes, scores, cats, 4, 0.5f, keep);
    ok        = ok && n_cat == 3 && keep[0] == 3 && keep[1] == 0 && keep[2] == 2;
    int n_hi  = cml_nms(boxes, scores, NULL, 4, 0.7f, keep);
    return ok && n_hi == 3 && keep[0] == 3 && keep[1] == 1 && keep[2] == 2;
}

static int test_nms_threshold_is_strict_and_ties_stable(void) {
    const float boxes[8]  = {0, 0, 4, 1, 0, 0, 2, 1};
    const float scores[2] = {0.5f, 0.5f};
    int keep[2];
    int n_eq = cml_nms(boxes, scores, NULL, 2, 0.5f, keep);
    int ok   = n_eq == 2 && keep[0] == 0 && keep[1] == 1;
    int n_lo = cml_nms(boxes, scores, NULL, 2, 0.49f, keep);
    return ok && n_lo == 1 && keep[0] == 0 && cml_nms(NULL, NULL, NULL, 0, 0.5f, keep) == 0;
}

static int test_box_decode_reference(void) {
    const float ref[8]  = {0, 0, 10, 20, 0, 0, 10, 20};
    const float d[8]    = {1, 2, 5 * logf(2.0f), 0, 0, 0, 100, 0};
    const float w[4]    = {10, 10, 5, 5};
    const float want[8] = {-4, 4, 16, 24, 5 - 312.5f, 0, 5 + 312.5f, 20};
    float out[8];
    cml_box_decode(ref, d, 2, w, logf(1000.0f / 16.0f), out);
    return close_to(out, want, 8, 1e-3f);
}

static int test_anchor_grid_torchvision(void) {
    const float sizes[1]  = {32};
    const float ratios[3] = {0.5f, 1.0f, 2.0f};
    const float want[24]  = {-23, -11, 23, 11, -16, -16, 16, 16, -11, -23, 11, 23,
                             -19, -11, 27, 11, -12, -16, 20, 16, -7,  -23, 15, 23};
    float out[24];
    int n = cml_anchor_grid(sizes, 1, ratios, 3, 1, 2, 4, 4, out);
    return n == 6 && close_to(out, want, 24, 0.0f);
}

/**
 * MultiScaleRoIAlign level mapping on constant planes (level l holds l + 1, image 128):
 * a 16 px box maps below k_min to P2 (scale 1/4), a 120 px box to level 3 (scale 1/8).
 * @return (int)
 */
static int test_multiscale_roi_align_levels(void) {
    float p2[32 * 32], p3[16 * 16];
    for (int i = 0; i < 32 * 32; i++)
        p2[i] = 1.0f;
    for (int i = 0; i < 16 * 16; i++)
        p3[i] = 2.0f;
    int s2[4] = {1, 1, 32, 32}, s3[4] = {1, 1, 16, 16};
    Tensor* feats[2]     = {tensor_from_data(p2, s2, 4, &cpu), tensor_from_data(p3, s3, 4, &cpu)};
    const float boxes[8] = {0, 0, 16, 16, 0, 0, 120, 120};
    Tensor* o            = feats[0] && feats[1]
                               ? cml_multiscale_roi_align(feats, 2, 128, boxes, NULL, 2, 2, 2, false)
                               : NULL;
    const float want[8]  = {1, 1, 1, 1, 2, 2, 2, 2};
    int ok =
        o && o->shape[0] == 2 && o->shape[1] == 1 && close_to(tensor_data_ptr(o), want, 8, 1e-6f);
    tensor_free(o);
    tensor_free(feats[0]);
    tensor_free(feats[1]);
    return ok;
}

/**
 * Deterministic pseudo-random fill in [-1, 1).
 * @param v (float*)
 * @param n (int)
 * @param seed (unsigned)
 * @return (void)
 */
static void fill_random(float* v, int n, unsigned seed) {
    for (int i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        v[i] = (float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
}

/**
 * Sum of a[i] * b[i] in double.
 * @param a (const float*)
 * @param b (const float*)
 * @param n (size_t)
 * @return (double)
 */
static double dot(const float* a, const float* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++)
        s += (double)a[i] * (double)b[i];
    return s;
}

/**
 * Adjoint check of the RoIAlign backward: RoIAlign is linear in its features, so the gradient of
 * sum(g * roi_align(x)) must satisfy <grad, v> = <g, roi_align(v)> for any v; also checks one
 * central finite difference per case. Boxes cover the border clamp, samples outside the map,
 * both batch images, the adaptive grid and aligned / legacy rounding.
 * @return (int)
 */
static int test_roi_align_backward_adjoint(void) {
    enum { N = 2, C = 2, H = 6, W = 7, K = 4, NX = N * C * H * W };
    const float rois[K * 5] = {0, 1, 1, 9, 7, 1, -3, -2, 4, 5, 0, 10, 8, 14, 14, 1, 0, 0, 13, 11};
    const struct {
        int oh, ow, ratio;
        float scale;
        bool aligned;
    } cases[] = {{3, 3, 2, 0.5f, false}, {2, 3, 0, 0.5f, true}, {4, 2, 1, 0.75f, false}};
    int ok    = 1;
    for (size_t c = 0; ok && c < sizeof(cases) / sizeof(cases[0]); c++) {
        float xd[NX], vd[NX];
        fill_random(xd, NX, 3 + (unsigned)c);
        fill_random(vd, NX, 101 + (unsigned)c);
        int ish[4] = {N, C, H, W}, rsh[2] = {K, 5};
        Tensor* x = tensor_from_data(xd, ish, 4, &cpu);
        Tensor* v = tensor_from_data(vd, ish, 4, &cpu);
        Tensor* r = tensor_from_data(rois, rsh, 2, &cpu);
        tensor_set_requires_grad(x, true);
        Tensor* y  = cml_roi_align(x, r, cases[c].oh, cases[c].ow, cases[c].scale, cases[c].ratio,
                                   cases[c].aligned);
        Tensor* yv = cml_roi_align(v, r, cases[c].oh, cases[c].ow, cases[c].scale, cases[c].ratio,
                                   cases[c].aligned);
        int ny     = K * C * cases[c].oh * cases[c].ow;
        float* gd  = malloc((size_t)ny * sizeof(float));
        fill_random(gd, ny, 7 + (unsigned)c);
        int gsh[4]   = {K, C, cases[c].oh, cases[c].ow};
        Tensor* g    = tensor_from_data(gd, gsh, 4, &cpu);
        Tensor* loss = y && g ? tensor_sum(tensor_mul(y, g), -1, false) : NULL;
        ok           = loss && yv && tensor_ensure_executed(loss) == 0;
        if (ok)
            cml_backward(loss, NULL, false, false);
        ok = ok && x->grad && tensor_ensure_executed(x->grad) == 0;
        if (ok) {
            const float* gx = tensor_data_ptr(x->grad);
            double lhs      = dot(gx, vd, NX);
            double rhs      = dot(gd, tensor_data_ptr(yv), (size_t)ny);
            ok              = fabs(lhs - rhs) <= 1e-5 * (1.0 + fabs(rhs));
            int probe       = (1 * C + 1) * H * W + 2 * W + 3;
            float h         = 0.25f;
            float xp[NX], xm[NX];
            memcpy(xp, xd, sizeof(xp));
            memcpy(xm, xd, sizeof(xm));
            xp[probe] += h;
            xm[probe] -= h;
            Tensor* tp = tensor_from_data(xp, ish, 4, &cpu);
            Tensor* tm = tensor_from_data(xm, ish, 4, &cpu);
            Tensor* yp = cml_roi_align(tp, r, cases[c].oh, cases[c].ow, cases[c].scale,
                                       cases[c].ratio, cases[c].aligned);
            Tensor* ym = cml_roi_align(tm, r, cases[c].oh, cases[c].ow, cases[c].scale,
                                       cases[c].ratio, cases[c].aligned);
            double fd  = yp && ym ? (dot(gd, tensor_data_ptr(yp), (size_t)ny) -
                                    dot(gd, tensor_data_ptr(ym), (size_t)ny)) /
                                       (2.0 * h)
                                  : 1e30;
            ok         = ok && fabs(fd - gx[probe]) <= 1e-4 * (1.0 + fabs(fd)) && fabs(fd) > 0.0;
            tensor_free(yp);
            tensor_free(ym);
            tensor_free(tp);
            tensor_free(tm);
        }
        free(gd);
        tensor_free(g);
        tensor_free(y);
        tensor_free(yv);
        tensor_free(r);
        tensor_free(v);
        tensor_free(x);
        cml_reset_ir_context();
    }
    return ok;
}

/**
 * MultiScaleRoIAlign backward reaches every level through the lazy level concatenation, with the
 * per-image batch index: adjoint check over both levels (leaf features with requires_grad; the
 * 115 px box maps to the coarser level).
 * @return (int)
 */
static int test_multiscale_roi_align_backward(void) {
    enum { C = 2, N2 = 2 * C * 16 * 16, N3 = 2 * C * 8 * 8, K = 3, O = 2 };
    float p2[N2], p3[N3], v2[N2], v3[N3];
    fill_random(p2, N2, 11);
    fill_random(p3, N3, 12);
    fill_random(v2, N2, 13);
    fill_random(v3, N3, 14);
    int s2[4] = {2, C, 16, 16}, s3[4] = {2, C, 8, 8};
    Tensor* f[2]          = {tensor_from_data(p2, s2, 4, &cpu), tensor_from_data(p3, s3, 4, &cpu)};
    Tensor* fv[2]         = {tensor_from_data(v2, s2, 4, &cpu), tensor_from_data(v3, s3, 4, &cpu)};
    const float boxes[12] = {2, 3, 20, 30, 0, 0, 120, 110, 10, 5, 50, 40};
    const int bidx[K]     = {1, 0, 1};
    tensor_set_requires_grad(f[0], true);
    tensor_set_requires_grad(f[1], true);
    Tensor* y  = cml_multiscale_roi_align(f, 2, 64, boxes, bidx, K, O, 2, false);
    Tensor* yv = cml_multiscale_roi_align(fv, 2, 64, boxes, bidx, K, O, 2, false);
    float gd[K * C * O * O];
    fill_random(gd, K * C * O * O, 15);
    int gsh[4]   = {K, C, O, O};
    Tensor* g    = tensor_from_data(gd, gsh, 4, &cpu);
    Tensor* loss = y && yv ? tensor_sum(tensor_mul(y, g), -1, false) : NULL;
    int ok       = loss && tensor_ensure_executed(loss) == 0;
    if (ok)
        cml_backward(loss, NULL, false, false);
    ok = ok && f[0]->grad && f[1]->grad && tensor_ensure_executed(f[0]->grad) == 0 &&
         tensor_ensure_executed(f[1]->grad) == 0;
    if (ok) {
        double l2  = dot(tensor_data_ptr(f[0]->grad), v2, N2);
        double l3  = dot(tensor_data_ptr(f[1]->grad), v3, N3);
        double rhs = dot(gd, tensor_data_ptr(yv), K * C * O * O);
        ok         = fabs(l2 + l3 - rhs) <= 1e-5 * (1.0 + fabs(rhs)) && l2 != 0.0 && l3 != 0.0;
    }
    tensor_free(g);
    tensor_free(y);
    tensor_free(yv);
    for (int i = 0; i < 2; i++) {
        tensor_free(f[i]);
        tensor_free(fv[i]);
    }
    cml_reset_ir_context();
    return ok;
}

/**
 * Box encode inverts decode (torchvision BoxCoder) and IoU of half-overlapping boxes is 1/3.
 * @return (int)
 */
static int test_box_encode_roundtrip_and_iou(void) {
    const float ref[8] = {0, 0, 10, 20, 5, 5, 9, 17};
    const float tgt[8] = {2, -3, 14, 19, 4, 6, 12, 30};
    const float w[4]   = {10, 10, 5, 5};
    float d[8], back[8];
    cml_box_encode(ref, tgt, 2, w, d);
    cml_box_decode(ref, d, 2, w, logf(1000.0f / 16.0f), back);
    const float a[4] = {0, 0, 2, 1}, b[4] = {1, 0, 3, 1};
    return close_to(back, tgt, 8, 1e-4f) && fabsf(cml_box_iou(a, b) - 1.0f / 3.0f) < 1e-7f &&
           fabsf(d[0] - 10.0f * 3.0f / 10.0f) < 1e-6f;
}

int main(void) {
    cml_init();
    printf("=== RoI ops ===\n");
    TEST(roi_align_aligned_vs_legacy);
    TEST(roi_align_border_clamp);
    TEST(roi_align_outside_is_zero);
    TEST(roi_align_scale_batch_adaptive);
    TEST(roi_align_rejects_bad_batch);
    TEST(nms_reference);
    TEST(nms_threshold_is_strict_and_ties_stable);
    TEST(box_decode_reference);
    TEST(anchor_grid_torchvision);
    TEST(multiscale_roi_align_levels);
    TEST(roi_align_backward_adjoint);
    TEST(multiscale_roi_align_backward);
    TEST(box_encode_roundtrip_and_iou);
    cml_cleanup();
    return TEST_SUMMARY();
}
