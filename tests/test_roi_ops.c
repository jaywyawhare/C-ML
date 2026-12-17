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
                               ? cml_multiscale_roi_align(feats, 2, 128, boxes, 2, 0, 2, 2, false)
                               : NULL;
    const float want[8]  = {1, 1, 1, 1, 2, 2, 2, 2};
    int ok =
        o && o->shape[0] == 2 && o->shape[1] == 1 && close_to(tensor_data_ptr(o), want, 8, 1e-6f);
    tensor_free(o);
    tensor_free(feats[0]);
    tensor_free(feats[1]);
    return ok;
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
    cml_cleanup();
    return TEST_SUMMARY();
}
