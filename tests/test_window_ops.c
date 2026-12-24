#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cml.h"
#include "ops/uops.h"
#include "ops/uops_internal.h"
#include "test_harness.h"

static uint32_t g_seed = 12345;

/**
 * Next pseudo-random integer in [lo, hi].
 * @param lo (int)
 * @param hi (int)
 * @return (int)
 */
static int pick(int lo, int hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (int)((g_seed >> 8) % (uint32_t)(hi - lo + 1));
}

/**
 * Tensor of pseudo-random values in [-2, 2].
 * @param shape (int*)
 * @param nd (int)
 * @return (Tensor*)
 */
static Tensor* noise(int* shape, int nd) {
    static float v[1 << 16];
    size_t n = 1;
    for (int i = 0; i < nd; i++)
        n *= (size_t)shape[i];
    for (size_t i = 0; i < n; i++)
        v[i] = (float)pick(-2000, 2000) / 1000.0f;
    return tensor_from_data(v, shape, nd, NULL);
}

/**
 * Number of elements of got that differ from want by more than a relative 2e-5.
 * @param got (Tensor*)
 * @param want (const double*)
 * @param n (size_t)
 * @return (int)
 */
static int differs(Tensor* got, const double* want, size_t n) {
    if (!got || got->numel != n)
        return -1;
    int bad = 0;
    for (size_t i = 0; i < n; i++)
        bad += !(fabs(tensor_get_float(got, i) - want[i]) <= 2e-5 * (1.0 + fabs(want[i])));
    return bad;
}

/**
 * Random max and average pools of one to three axes equal a direct loop over every window.
 * @return (int)
 */
static int test_pool_matches_loops(void) {
    int ok = 1, ran = 0;
    for (int trial = 0; trial < 300 && ok; trial++) {
        int nd = pick(1, 3), max = pick(0, 1), ceil = pick(0, 1), inc = pick(0, 1);
        int k[3] = {1, 1, 1}, s[3] = {1, 1, 1}, p[3] = {0}, d[3] = {1, 1, 1};
        int len[3] = {1, 1, 1}, out[3] = {1, 1, 1}, shape[5] = {2, 1}, fits = 1;
        for (int i = 0; i < nd; i++) {
            k[i]   = pick(1, 3);
            s[i]   = pick(1, 3);
            p[i]   = pick(0, k[i] / 2);
            d[i]   = max ? pick(1, 2) : 1;
            len[i] = shape[2 + i] = pick(3, 7);
            out[i]                = cml_pool_out_dim(len[i], k[i], s[i], p[i], d[i], ceil);
            fits &= out[i] > 0;
        }
        if (!fits)
            continue;
        Tensor* x = noise(shape, nd + 2);
        Tensor* y = uop_pool_nd(x, nd, k, s, p, d, ceil, inc, max);
        int plane = len[0] * len[1] * len[2], cells = out[0] * out[1] * out[2];
        double* w  = malloc((size_t)cells * 2 * sizeof(double));
        int bounds = 1;
        for (int c = 0; c < 2 * cells; c++) {
            int o[3]   = {c % cells / (out[1] * out[2]), c % cells / out[2] % out[1], c % out[2]};
            double acc = max ? -INFINITY : 0.0;
            int count  = 0;
            for (int t = 0; t < k[0] * k[1] * k[2]; t++) {
                int j[3] = {t / (k[1] * k[2]), t / k[2] % k[1], t % k[2]}, in = 1, padded = 1;
                for (int a = 0; a < 3; a++) {
                    j[a] = o[a] * s[a] - p[a] + j[a] * d[a];
                    in &= j[a] >= 0 && j[a] < len[a];
                    padded &= j[a] < len[a] + p[a];
                }
                count += inc ? padded : in;
                if (!in)
                    continue;
                double v = tensor_get_float(x, (size_t)(c / cells) * plane +
                                                   (j[0] * len[1] + j[1]) * len[2] + j[2]);
                acc      = max ? fmax(acc, v) : acc + v;
            }
            w[c] = max ? acc : acc / count;
            bounds &= isfinite(w[c]) != 0;
        }
        if (bounds) {
            ok = differs(y, w, (size_t)cells * 2) == 0;
            ran++;
        }
        if (!ok)
            printf("\n  nd %d max %d ceil %d include_pad %d\n", nd, max, ceil, inc);
        free(w);
        tensor_free(x);
        cml_reset_ir_context();
    }
    return ok && ran > 200;
}

/**
 * Random dilated 3-D convolutions equal the direct sum.
 * @return (int)
 */
static int test_conv3d_dilated(void) {
    int ok = 1, ran = 0;
    for (int trial = 0; trial < 60 && ok; trial++) {
        Conv3DParams p = {0};
        int xs[5] = {2, 2}, ws[5] = {3, 2}, out[3], fits = 1;
        for (int i = 0; i < 3; i++) {
            xs[2 + i]     = pick(3, 6);
            ws[2 + i]     = pick(1, 3);
            p.stride[i]   = pick(1, 2);
            p.padding[i]  = pick(0, 2);
            p.dilation[i] = pick(1, 3);
            int span      = xs[2 + i] + 2 * p.padding[i] - p.dilation[i] * (ws[2 + i] - 1) - 1;
            out[i]        = span / p.stride[i] + 1;
            fits &= span >= 0;
        }
        if (!fits)
            continue;
        Tensor *x = noise(xs, 5), *w = noise(ws, 5), *b = noise(ws, 1);
        Tensor* y    = uop_conv3d(x, w, b, &p);
        size_t cells = (size_t)out[0] * out[1] * out[2], n = cells * 6;
        double* want = malloc(n * sizeof(double));
        for (size_t c = 0; c < n; c++) {
            int batch = (int)(c / (cells * 3)), oc = (int)(c / cells % 3), at = (int)(c % cells);
            int o[3] = {at / (out[1] * out[2]), at / out[2] % out[1], at % out[2]};
            want[c]  = tensor_get_float(b, (size_t)oc);
            for (int t = 0; t < 2 * ws[2] * ws[3] * ws[4]; t++) {
                int taps = ws[2] * ws[3] * ws[4], r = t % taps, in = 1;
                int j[3] = {r / (ws[3] * ws[4]), r / ws[4] % ws[3], r % ws[4]};
                for (int a = 0; a < 3; a++) {
                    j[a] = o[a] * p.stride[a] - p.padding[a] + j[a] * p.dilation[a];
                    in &= j[a] >= 0 && j[a] < xs[2 + a];
                }
                if (in)
                    want[c] +=
                        (double)tensor_get_float(w, (size_t)(oc * 2 * taps + t)) *
                        tensor_get_float(
                            x, (size_t)((((batch * 2 + t / taps) * xs[2] + j[0]) * xs[3] + j[1]) *
                                            xs[4] +
                                        j[2]));
            }
        }
        ok = differs(y, want, n) == 0;
        ran++;
        free(want);
        tensor_free(x);
        tensor_free(w);
        tensor_free(b);
        cml_reset_ir_context();
    }
    return ok && ran > 20;
}

/**
 * Random transposed 2-D convolutions with dilation and output padding equal the direct scatter.
 * @return (int)
 */
static int test_conv_transpose_general(void) {
    int ok = 1, ran = 0;
    for (int trial = 0; trial < 100 && ok; trial++) {
        ConvTranspose2DParams p = {0};
        int xs[4] = {2, 3}, ws[4] = {3, 2}, out[2], fits = 1;
        for (int i = 0; i < 2; i++) {
            xs[2 + i]           = pick(1, 4);
            ws[2 + i]           = pick(1, 3);
            p.stride[i]         = pick(1, 3);
            p.padding[i]        = pick(0, 2);
            p.dilation[i]       = pick(1, 3);
            p.output_padding[i] = pick(0, 3);
            out[i]              = (xs[2 + i] - 1) * p.stride[i] - 2 * p.padding[i] +
                     p.dilation[i] * (ws[2 + i] - 1) + p.output_padding[i] + 1;
            fits &= out[i] > 0;
        }
        if (!fits)
            continue;
        Tensor *x = noise(xs, 4), *w = noise(ws, 4), *b = noise(ws + 1, 1);
        Tensor* y    = uop_conv_transpose2d(x, w, b, &p);
        size_t cells = (size_t)out[0] * out[1], n = cells * 4;
        double* want = malloc(n * sizeof(double));
        for (size_t c = 0; c < n; c++)
            want[c] = tensor_get_float(b, c / cells % 2);
        for (size_t i = 0; i < x->numel; i++)
            for (size_t t = 0; t < w->numel; t++) {
                int iw = (int)(i % xs[3]), ih = (int)(i / xs[3] % xs[2]);
                int ic = (int)(i / (xs[3] * xs[2]) % 3), batch = (int)(i / (xs[3] * xs[2] * 3));
                int kw = (int)(t % ws[3]), kh = (int)(t / ws[3] % ws[2]);
                int oc = (int)(t / (ws[3] * ws[2]) % 2), wc = (int)(t / (ws[3] * ws[2] * 2));
                int oh = ih * p.stride[0] - p.padding[0] + kh * p.dilation[0];
                int ow = iw * p.stride[1] - p.padding[1] + kw * p.dilation[1];
                if (wc == ic && oh >= 0 && oh < out[0] && ow >= 0 && ow < out[1])
                    want[(size_t)(batch * 2 + oc) * cells + (size_t)(oh * out[1] + ow)] +=
                        (double)tensor_get_float(x, i) * tensor_get_float(w, t);
            }
        ok = differs(y, want, n) == 0;
        ran++;
        free(want);
        tensor_free(x);
        tensor_free(w);
        tensor_free(b);
        cml_reset_ir_context();
    }
    return ok && ran > 50;
}

/**
 * Random grouped 2-D convolutions and both their gradients equal the direct sums.
 * @return (int)
 */
static int test_conv2d_gradients(void) {
    int ok = 1, ran = 0;
    for (int trial = 0; trial < 40 && ok; trial++) {
        int groups = trial % 4 == 0 ? 6 : pick(1, 2), ic = trial % 4 == 0 ? 1 : pick(1, 20);
        int oc = trial % 4 == 0 ? 1 : pick(1, 18), unit = trial % 3 == 0;
        int s[2], pad[2], d[2], out[2], fits = 1;
        int xs[4] = {2, groups * ic, pick(5, 20), pick(5, 20)};
        int ws[4] = {groups * oc, ic, unit ? 3 : pick(1, 4), unit ? 3 : pick(1, 4)};
        for (int a = 0; a < 2; a++) {
            s[a]     = unit ? 1 : pick(1, 3);
            d[a]     = unit ? 1 : pick(1, 2);
            pad[a]   = pick(0, 2);
            int span = xs[2 + a] + 2 * pad[a] - d[a] * (ws[2 + a] - 1) - 1;
            out[a]   = span / s[a] + 1;
            fits &= span >= 0;
        }
        if (!fits)
            continue;
        Conv2DParams p = {.stride = s, .padding = pad, .dilation = d, .groups = groups};
        int gs[4]      = {2, ws[0], out[0], out[1]};
        Tensor *x = noise(xs, 4), *w = noise(ws, 4), *g = noise(gs, 4);
        x->requires_grad = w->requires_grad = true;
        double *y = calloc(g->numel, sizeof(double)), *dx = calloc(x->numel, sizeof(double)),
               *dw      = calloc(w->numel, sizeof(double));
        const float *xv = tensor_data_ptr(x), *wv = tensor_data_ptr(w), *gv = tensor_data_ptr(g);
        for (size_t i = 0; i < g->numel; i++)
            for (int t = 0; t < ic * ws[2] * ws[3]; t++) {
                int channel = (int)(i / (size_t)(out[0] * out[1])), o = channel % ws[0];
                int at = (int)(i % (size_t)(out[0] * out[1])), taps = ws[2] * ws[3];
                int row = at / out[1] * s[0] - pad[0] + t % taps / ws[3] * d[0];
                int col = at % out[1] * s[1] - pad[1] + t % ws[3] * d[1];
                if (row < 0 || row >= xs[2] || col < 0 || col >= xs[3])
                    continue;
                int from  = channel / ws[0] * xs[1] + o / oc * ic + t / taps;
                size_t xi = (size_t)((from * xs[2] + row) * xs[3] + col);
                size_t wi = (size_t)(o * ic * taps + t);
                y[i] += (double)xv[xi] * wv[wi];
                dx[xi] += (double)gv[i] * wv[wi];
                dw[wi] += (double)gv[i] * xv[xi];
            }
        Tensor* got = uop_conv2d(x, w, NULL, &p);
        tensor_backward(uop_sum(uop_mul(got, g), NULL), NULL, true, false);
        ok = differs(got, y, g->numel) == 0 && differs(x->grad, dx, x->numel) == 0 &&
             differs(w->grad, dw, w->numel) == 0;
        if (!ok)
            printf("\n  groups %d channels %d -> %d kernel %dx%d\n", groups, ic, oc, ws[2], ws[3]);
        ran++;
        free(y);
        free(dx);
        free(dw);
        tensor_free(x);
        tensor_free(w);
        tensor_free(g);
        cml_reset_ir_context();
    }
    return ok && ran > 25;
}

int main(void) {
    cml_init();
    printf("=== Window ops against direct loops ===\n");
    TEST(pool_matches_loops);
    TEST(conv3d_dilated);
    TEST(conv_transpose_general);
    TEST(conv2d_gradients);
    cml_cleanup();
    return TEST_SUMMARY();
}
