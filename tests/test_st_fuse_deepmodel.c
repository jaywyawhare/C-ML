/* Direct per-model correctness-with-fusion check on a real deep model: a
 * six-layer ShuffleNet-style stack (each layer: reshape->transpose->reshape
 * channel shuffle + relu + bias), which fires movement fusion many times. The
 * model output is (1) checked against an independent plain-C reference that
 * composes the shuffle index map, relu and bias through all six layers, and
 * (2) printed in full so the same binary run with CML_ST_FUSE=0 can be diffed
 * against the fused run - a direct numeric fused-vs-non-fused comparison, not a
 * pass/fail parity. The hit counter must reach at least one per layer. */
#include "cml.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <stdio.h>
#include <stdlib.h>

extern long cml_st_fuse_hits;

#define N 6
#define C 12
#define LAYERS 6

static int shuffle_src(int j, int g) { return (j % g) * (C / g) + j / g; }
static float relu(float x) { return x > 0 ? x : 0; }

static const int GROUPS[LAYERS] = {2, 3, 4, 6, 2, 3};

static Tensor* shuffle_layer(Tensor* x, int g, Tensor* bias) {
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

static int test_deep_shufflenet(void) {
    float xd[N * C], bd[N * C];
    for (int i = 0; i < N * C; i++) {
        xd[i] = (float)((i * 13) % 29 - 14) * 0.07f;
        bd[i] = (float)((i * 5) % 17 - 8) * 0.11f;
    }
    int sh[2] = {N, C};

    long h0     = cml_st_fuse_hits;
    Tensor* cur = cml_tensor(xd, sh, 2, NULL);
    Tensor* holds[LAYERS];
    Tensor* biases[LAYERS];
    for (int l = 0; l < LAYERS; l++) {
        biases[l] = cml_tensor(bd, sh, 2, NULL);
        Tensor* y = shuffle_layer(cur, GROUPS[l], biases[l]);
        holds[l]  = y;
        cur       = y;
    }

    float got[N * C];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(cur, (size_t)i);
    long fired = cml_st_fuse_hits - h0;

    /* independent reference: apply shuffle(GROUPS[l]) + relu + bias per layer */
    float ref[N * C], nxt[N * C];
    for (int i = 0; i < N * C; i++)
        ref[i] = xd[i];
    for (int l = 0; l < LAYERS; l++) {
        for (int n = 0; n < N; n++)
            for (int j = 0; j < C; j++)
                nxt[n * C + j] = relu(ref[n * C + shuffle_src(j, GROUPS[l])]) + bd[n * C + j];
        for (int i = 0; i < N * C; i++)
            ref[i] = nxt[i];
    }

    /* correctness always; firing asserted only when fusion is enabled (default) */
    const char* fe = getenv("CML_ST_FUSE");
    int fusion_on  = !(fe && fe[0] == '0');
    int ok         = (!fusion_on || fired >= LAYERS);
    for (int i = 0; ok && i < N * C; i++)
        if (got[i] != ref[i])
            ok = 0;

    /* print the full output for an external fused-vs-non-fused diff */
    printf("DEEP_OUTPUT:");
    for (int i = 0; i < N * C; i++)
        printf(" %.6f", got[i]);
    printf("\nDEEP_FIRED: %ld\n", fired);

    for (int l = 0; l < LAYERS; l++) {
        tensor_free(holds[l]);
        tensor_free(biases[l]);
    }
    return ok;
}

int main(void) {
    cml_init();
    printf("=== deep ShuffleNet-style model, fusion correctness ===\n");
    TEST(deep_shufflenet);
    cml_cleanup();
    return TEST_SUMMARY();
}
