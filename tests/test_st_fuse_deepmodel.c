#include "channel_shuffle.h"
#include "test_harness.h"
#include <stdio.h>
#include <stdlib.h>

#define N 6
#define C 12
#define LAYERS 6

static const int GROUPS[LAYERS] = {2, 3, 4, 6, 2, 3};

static int test_deep_shufflenet(void) {
    float xd[N * C], bd[N * C];
    for (int i = 0; i < N * C; i++) {
        xd[i] = (float)((i * 13) % 29 - 14) * 0.07f;
        bd[i] = (float)((i * 5) % 17 - 8) * 0.11f;
    }
    int sh[2] = {N, C};

    long h0     = cml_st_fuse_hits;
    Tensor* cur = cml_tensor(xd, sh, 2, NULL);
    Tensor* in  = cur;
    Tensor* holds[LAYERS];
    Tensor* biases[LAYERS];
    for (int l = 0; l < LAYERS; l++) {
        biases[l] = cml_tensor(bd, sh, 2, NULL);
        Tensor* y = shuffle_block(cur, N, C, GROUPS[l], biases[l]);
        holds[l]  = y;
        cur       = y;
    }

    float got[N * C];
    for (int i = 0; i < N * C; i++)
        got[i] = tensor_get_float(cur, (size_t)i);
    long fired = cml_st_fuse_hits - h0;

    float ref[N * C], nxt[N * C];
    for (int i = 0; i < N * C; i++)
        ref[i] = xd[i];
    for (int l = 0; l < LAYERS; l++) {
        for (int n = 0; n < N; n++)
            for (int j = 0; j < C; j++)
                nxt[n * C + j] = relu(ref[n * C + shuffle_src(j, C, GROUPS[l])]) + bd[n * C + j];
        for (int i = 0; i < N * C; i++)
            ref[i] = nxt[i];
    }

    const char* fe = getenv("CML_ST_FUSE");
    int fusion_on  = !(fe && fe[0] == '0');
    int ok         = (!fusion_on || fired >= LAYERS);
    for (int i = 0; ok && i < N * C; i++)
        if (got[i] != ref[i])
            ok = 0;

    printf("DEEP_OUTPUT:");
    for (int i = 0; i < N * C; i++)
        printf(" %.6f", got[i]);
    printf("\nDEEP_FIRED: %ld\n", fired);

    for (int l = 0; l < LAYERS; l++) {
        tensor_free(holds[l]);
        tensor_free(biases[l]);
    }
    tensor_free(in);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== deep ShuffleNet-style model, fusion correctness ===\n");
    TEST(deep_shufflenet);
    cml_cleanup();
    return TEST_SUMMARY();
}
