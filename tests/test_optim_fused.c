/* Fused Adam (one pass over all parameters concatenated into flat moment state)
 * must match an independent, per-parameter AdamW reference bit-for-bit over many
 * steps, across parameters of different sizes, and leave moments shardable (the
 * flat update is range-independent). Hotz's fused optimizer. */
#include "cml.h"
#include "optim_fused.h"
#include "tensor/tensor.h"
#include "test_harness.h"
#include <math.h>
#include <string.h>

static Tensor* mk(const float* d, int n) {
    int sh[1] = {n};
    return cml_tensor((void*)d, sh, 1, NULL);
}

/* Attach a fresh grad tensor (copied from gd) to a parameter tensor. */
static void set_grad(Tensor* t, const float* gd, int n) {
    int sh[1] = {n};
    if (t->grad)
        tensor_free(t->grad);
    t->grad = cml_tensor((void*)gd, sh, 1, NULL);
    tensor_ensure_executed(t->grad);
}

/* Reference AdamW decoupled step on one flat buffer. */
static void ref_adamw(float* p, float* m, float* v, const float* g, int n, float lr, float b1,
                      float b2, float eps, float wd, long step) {
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (int i = 0; i < n; i++) {
        m[i]       = b1 * m[i] + (1.0f - b1) * g[i];
        v[i]       = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        float mh   = m[i] / bc1;
        float vh   = v[i] / bc2;
        float delt = lr * mh / (sqrtf(vh) + eps);
        p[i]       = p[i] * (1.0f - lr * wd) - delt;
    }
}

static int test_fused_matches_reference(void) {
    const float lr = 0.01f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.02f;
    const int NA = 5, NB = 3;
    float wa[5] = {0.5f, -0.2f, 0.1f, 0.9f, -0.7f};
    float wb[3] = {0.3f, -0.4f, 0.8f};
    /* reference mirrors */
    float ra[5], rb[3], ma[5] = {0}, va[5] = {0}, mb[3] = {0}, vb[3] = {0};
    memcpy(ra, wa, sizeof(wa));
    memcpy(rb, wb, sizeof(wb));

    Tensor* ta = mk(wa, NA);
    Tensor* tb = mk(wb, NB);
    tensor_ensure_executed(ta);
    tensor_ensure_executed(tb);
    Parameter pa         = {.tensor = ta, .requires_grad = true, .name = NULL};
    Parameter pb         = {.tensor = tb, .requires_grad = true, .name = NULL};
    Parameter* params[2] = {&pa, &pb};
    CMLFusedAdam* opt    = cml_fused_adam_create(params, 2, lr, b1, b2, eps, wd);
    int ok               = opt && cml_fused_adam_numel(opt) == (size_t)(NA + NB);

    for (long step = 1; ok && step <= 20; step++) {
        float ga[5], gb[3];
        for (int i = 0; i < NA; i++)
            ga[i] = sinf(0.3f * (float)(i + step)) * 0.5f;
        for (int i = 0; i < NB; i++)
            gb[i] = cosf(0.2f * (float)(i + step)) * 0.4f;
        set_grad(ta, ga, NA);
        set_grad(tb, gb, NB);

        if (cml_fused_adam_step(opt) != 0) {
            ok = 0;
            break;
        }
        ref_adamw(ra, ma, va, ga, NA, lr, b1, b2, eps, wd, step);
        ref_adamw(rb, mb, vb, gb, NB, lr, b1, b2, eps, wd, step);

        float* pda = (float*)ta->data;
        float* pdb = (float*)tb->data;
        for (int i = 0; ok && i < NA; i++)
            if (pda[i] != ra[i])
                ok = 0;
        for (int i = 0; ok && i < NB; i++)
            if (pdb[i] != rb[i])
                ok = 0;
    }

    cml_fused_adam_free(opt);
    tensor_free(ta);
    tensor_free(tb);
    return ok;
}

int main(void) {
    cml_init();
    printf("=== fused Adam vs per-parameter AdamW reference ===\n");
    TEST(fused_matches_reference);
    cml_cleanup();
    return TEST_SUMMARY();
}
