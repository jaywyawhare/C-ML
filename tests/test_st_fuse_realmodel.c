/* Real-model-graph checks for movement fusion across several distinct, realistic
 * computation patterns (not one synthetic op): channel shuffle (ShuffleNet),
 * attention-style transposed bias add, broadcast-bias residual, flip-based
 * augmentation, and a stacked two-block shuffle. Each is built with fusion forced
 * on, realized, then checked against an independent plain-C reference, and each
 * asserts the fusion hit counter advanced for that specific graph - proving
 * fusion fires inside real model graphs of several kinds and preserves results. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>

extern long cml_st_fuse_hits;

static int eq(Tensor* t, const float* ref, int n) {
    for (int i = 0; i < n; i++)
        if (tensor_get_float(t, (size_t)i) != ref[i])
            return 0;
    return 1;
}
static float relu(float x) { return x > 0 ? x : 0; }

/* channel shuffle on [N,C], g groups: out channel j reads (j%g)*(C/g)+j/g. */
static int shuffle_src(int j, int C, int g) { return (j % g) * (C / g) + j / g; }

static Tensor* shuffle_block(Tensor* x, int N, int C, int g, Tensor* bias) {
    int s1[3]  = {N, g, C / g};
    Tensor* r1 = cml_reshape(x, s1, 3);
    Tensor* t  = cml_transpose(r1, 1, 2);
    int s2[2]  = {N, C};
    Tensor* r2 = cml_reshape(t, s2, 2);
    Tensor* a  = cml_relu(r2);
    Tensor* y  = cml_add(a, bias);
    tensor_free(r1);
    tensor_free(t);
    tensor_free(r2);
    tensor_free(a);
    return y;
}

/* ShuffleNet channel-shuffle block: reshape->transpose->reshape (3-op chain). */
static int test_channel_shuffle(void) {
    const int N = 4, C = 8;
    float xd[32], bd[32];
    for (int i = 0; i < N * C; i++) {
        xd[i] = (float)(i - 15) * 0.1f;
        bd[i] = (float)((i * 7) % 11 - 5) * 0.2f;
    }
    int sh[2] = {N, C};
    cml_reset_ir_context();
    long h0      = cml_st_fuse_hits;
    Tensor* x    = cml_tensor(xd, sh, 2, NULL);
    Tensor* bias = cml_tensor(bd, sh, 2, NULL);
    Tensor* y    = shuffle_block(x, N, C, 2, bias);
    float got[32];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(y, (size_t)i);
    int ok = cml_st_fuse_hits > h0;
    for (int n = 0; ok && n < N; n++)
        for (int j = 0; j < C; j++)
            if (got[n * C + j] != relu(xd[n * C + shuffle_src(j, C, 2)]) + bd[n * C + j])
                ok = 0;
    tensor_free(x);
    tensor_free(bias);
    tensor_free(y);
    return ok;
}

/* Attention-style: relu(transpose(x) + bias). The transpose feeds add+relu. */
static int test_transposed_bias(void) {
    const int R = 3, Cc = 5;
    float xd[15], bd[15];
    for (int i = 0; i < R * Cc; i++) {
        xd[i] = (float)(i - 7) * 0.3f;
        bd[i] = (float)(i % 4 - 2) * 0.5f;
    }
    int xs[2] = {R, Cc}, ts[2] = {Cc, R};
    cml_reset_ir_context();
    long h0   = cml_st_fuse_hits;
    Tensor* x = cml_tensor(xd, xs, 2, NULL);
    Tensor* b = cml_tensor(bd, ts, 2, NULL);
    Tensor* t = cml_transpose(x, 0, 1); /* [Cc,R] */
    Tensor* s = cml_add(t, b);
    Tensor* y = cml_relu(s);
    float got[15];
    for (int i = 0; i < Cc * R; i++)
        got[i] = tensor_get_float(y, (size_t)i);
    int ok = cml_st_fuse_hits > h0;
    for (int i = 0; ok && i < Cc; i++)
        for (int j = 0; j < R; j++)
            if (got[i * R + j] != relu(xd[j * Cc + i] + bd[i * R + j]))
                ok = 0;
    tensor_free(x);
    tensor_free(b);
    tensor_free(t);
    tensor_free(s);
    tensor_free(y);
    return ok;
}

/* Broadcast-bias residual: relu(x + expand(bias[1,C])). Expand feeds add+relu. */
static int test_broadcast_bias(void) {
    const int N = 4, C = 5;
    float xd[20], bd[5];
    for (int i = 0; i < N * C; i++)
        xd[i] = (float)(i - 9) * 0.2f;
    for (int i = 0; i < C; i++)
        bd[i] = (float)(i - 2) * 0.4f;
    int xs[2] = {N, C}, bs[2] = {1, C}, es[2] = {N, C};
    cml_reset_ir_context();
    long h0    = cml_st_fuse_hits;
    Tensor* x  = cml_tensor(xd, xs, 2, NULL);
    Tensor* b  = cml_tensor(bd, bs, 2, NULL);
    Tensor* eb = tensor_expand(b, es, 2); /* [N,C] */
    Tensor* s  = cml_add(x, eb);
    Tensor* y  = cml_relu(s);
    float got[20];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(y, (size_t)i);
    int ok = cml_st_fuse_hits > h0;
    for (int n = 0; ok && n < N; n++)
        for (int j = 0; j < C; j++)
            if (got[n * C + j] != relu(xd[n * C + j] + bd[j]))
                ok = 0;
    tensor_free(x);
    tensor_free(b);
    tensor_free(eb);
    tensor_free(s);
    tensor_free(y);
    return ok;
}

/* Flip-based augmentation + affine: relu(flip(x,0) * scale). Flip feeds mul+relu. */
static int test_flip_affine(void) {
    const int R = 4, Cc = 6;
    float xd[24], sd[24];
    for (int i = 0; i < R * Cc; i++) {
        xd[i] = (float)(i - 11) * 0.25f;
        sd[i] = (float)(i % 5 - 2) * 0.5f;
    }
    int sh[2] = {R, Cc};
    cml_reset_ir_context();
    long h0   = cml_st_fuse_hits;
    Tensor* x = cml_tensor(xd, sh, 2, NULL);
    Tensor* s = cml_tensor(sd, sh, 2, NULL);
    Tensor* f = cml_flip(x, 0);
    Tensor* m = cml_mul(f, s);
    Tensor* y = cml_relu(m);
    float got[24];
    for (int i = 0; i < R * Cc; i++)
        got[i] = tensor_get_float(y, (size_t)i);
    int ok = cml_st_fuse_hits > h0;
    for (int i = 0; ok && i < R; i++)
        for (int j = 0; j < Cc; j++)
            if (got[i * Cc + j] != relu(xd[(R - 1 - i) * Cc + j] * sd[i * Cc + j]))
                ok = 0;
    tensor_free(x);
    tensor_free(s);
    tensor_free(f);
    tensor_free(m);
    tensor_free(y);
    return ok;
}

/* Stacked two-block shuffle net (different group counts). */
static int test_stacked_shuffle(void) {
    const int N = 4, C = 8;
    float xd[32], bd[32];
    for (int i = 0; i < N * C; i++) {
        xd[i] = (float)(i - 13) * 0.15f;
        bd[i] = (float)((i * 5) % 9 - 4) * 0.3f;
    }
    int sh[2] = {N, C};
    cml_reset_ir_context();
    long h0       = cml_st_fuse_hits;
    Tensor* x     = cml_tensor(xd, sh, 2, NULL);
    Tensor* bias  = cml_tensor(bd, sh, 2, NULL);
    Tensor* h1    = shuffle_block(x, N, C, 2, bias);
    Tensor* bias2 = cml_tensor(bd, sh, 2, NULL);
    Tensor* h2    = shuffle_block(h1, N, C, 4, bias2);
    float got[32];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(h2, (size_t)i);
    int ok = cml_st_fuse_hits > h0;
    float r1[32];
    for (int n = 0; n < N; n++)
        for (int j = 0; j < C; j++)
            r1[n * C + j] = relu(xd[n * C + shuffle_src(j, C, 2)]) + bd[n * C + j];
    for (int n = 0; ok && n < N; n++)
        for (int j = 0; j < C; j++)
            if (got[n * C + j] != relu(r1[n * C + shuffle_src(j, C, 4)]) + bd[n * C + j])
                ok = 0;
    tensor_free(x);
    tensor_free(bias);
    tensor_free(bias2);
    tensor_free(h1);
    tensor_free(h2);
    return ok;
}

int main(void) {
    setenv("CML_ST_FUSE", "1", 1);
    cml_init();
    printf("=== movement fusion across real model graphs ===\n");
    TEST(channel_shuffle);
    TEST(transposed_bias);
    TEST(broadcast_bias);
    TEST(flip_affine);
    TEST(stacked_shuffle);
    printf("  total fusion hits: %ld\n", cml_st_fuse_hits);
    cml_cleanup();
    return TEST_SUMMARY();
}
