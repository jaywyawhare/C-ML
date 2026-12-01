/* Real-model-graph check for movement fusion. Builds two channel-shuffle blocks
 * (the ShuffleNet primitive: reshape -> transpose -> reshape, a 3-movement chain)
 * each with a relu + bias epilogue - a realistic computation graph, not a single
 * synthetic op. With fusion on (forced here), the whole 3-movement chain is fused
 * into one base read per block. The output is checked against an independent
 * plain-C reference that implements the shuffle as an explicit channel index map,
 * and the fusion hit counter must be nonzero, proving fusion fires inside a real
 * model graph and preserves its result. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdlib.h>

extern long cml_st_fuse_hits;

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

/* output channel j of a [N,C] shuffle with g groups reads input channel
 * (j%g)*(C/g) + j/g (derived from reshape[N,g,C/g] -> transpose -> reshape). */
static int shuffle_src(int j, int C, int g) { return (j % g) * (C / g) + j / g; }

static int test_channel_shuffle_model(void) {
    const int N = 4, C = 8;
    float xd[32], bd[32];
    for (int i = 0; i < N * C; i++) {
        xd[i] = (float)(i - 15) * 0.1f;
        bd[i] = (float)((i * 7) % 11 - 5) * 0.2f;
    }
    int sh[2] = {N, C};

    Tensor* x     = cml_tensor(xd, sh, 2, NULL);
    Tensor* bias  = cml_tensor(bd, sh, 2, NULL);
    Tensor* h1    = shuffle_block(x, N, C, 2, bias);
    Tensor* bias2 = cml_tensor(bd, sh, 2, NULL);
    Tensor* h2    = shuffle_block(h1, N, C, 4, bias2);

    /* Realize the model first so fusion runs, then check the hit count. */
    float got[32];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(h2, (size_t)i);
    int ok = (cml_st_fuse_hits > 0); /* fusion must have fired inside the model graph */

    /* independent reference: shuffle(2) + relu + bias, then shuffle(4) + relu + bias */
    float ref1[32], ref2[32];
    for (int n = 0; n < N; n++)
        for (int j = 0; j < C; j++) {
            float v         = xd[n * C + shuffle_src(j, C, 2)];
            ref1[n * C + j] = (v > 0 ? v : 0) + bd[n * C + j];
        }
    for (int n = 0; n < N; n++)
        for (int j = 0; j < C; j++) {
            float v         = ref1[n * C + shuffle_src(j, C, 4)];
            ref2[n * C + j] = (v > 0 ? v : 0) + bd[n * C + j];
        }

    for (int i = 0; ok && i < N * C; i++)
        if (got[i] != ref2[i])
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
    printf("=== movement fusion in a real model graph (channel shuffle) ===\n");
    TEST(channel_shuffle_model);
    printf("  fusion hits: %ld\n", cml_st_fuse_hits);
    cml_cleanup();
    return TEST_SUMMARY();
}
