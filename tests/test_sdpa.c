#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cml.h"
#include "autograd/autograd.h"
#include "ops/uops.h"
#include "test_harness.h"

#define B 1
#define H 2
#define SQ 3
#define SK 3
#define DH 4
#define NEL (B * H * SQ * DH)

static float QD[NEL], KD[NEL], VD[NEL];
static float MASKD[B * H * SQ * SK], BIASD[B * H * SQ * SK];

static void init_data(void) {
    for (int i = 0; i < NEL; i++) {
        QD[i] = 0.1f * (float)((i * 7) % 11 - 5);
        KD[i] = 0.1f * (float)((i * 5) % 9 - 4);
        VD[i] = 0.1f * (float)((i * 3) % 13 - 6);
    }
    for (int i = 0; i < B * H * SQ * SK; i++) {
        MASKD[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        BIASD[i] = 0.05f * (float)((i % 5) - 2);
    }
}

static int qs[] = {B, H, SQ, DH}, ks[] = {B, H, SK, DH}, ms[] = {B, H, SQ, SK};

/** Release up to seven tensors (NULL entries are skipped). */
static void free_tensors(Tensor* a, Tensor* b, Tensor* c, Tensor* d, Tensor* e, Tensor* f,
                         Tensor* g) {
    Tensor* ts[] = {a, b, c, d, e, f, g};
    for (int i = 0; i < 7; i++)
        tensor_free(ts[i]);
}

/**
 * Independent naive attention reference straight from the arrays.
 * @param with_mask (int)
 * @param with_bias (int)
 * @param scale (float)
 * @param out (float*)
 * @return (void)
 */
static void naive(int with_mask, int with_bias, float scale, float* out) {
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int sq = 0; sq < SQ; sq++) {
                float s[SK], mx = -1e30f, sum = 0.0f;
                for (int sk = 0; sk < SK; sk++) {
                    float dot = 0.0f;
                    for (int d = 0; d < DH; d++)
                        dot += QD[((b * H + h) * SQ + sq) * DH + d] *
                               KD[((b * H + h) * SK + sk) * DH + d];
                    s[sk] = dot * scale;
                    if (with_bias)
                        s[sk] += BIASD[((b * H + h) * SQ + sq) * SK + sk];
                    if (with_mask && MASKD[((b * H + h) * SQ + sq) * SK + sk] != 0.0f)
                        s[sk] = -1e9f;
                    if (s[sk] > mx)
                        mx = s[sk];
                }
                for (int sk = 0; sk < SK; sk++) {
                    s[sk] = expf(s[sk] - mx);
                    sum += s[sk];
                }
                for (int d = 0; d < DH; d++) {
                    float acc = 0.0f;
                    for (int sk = 0; sk < SK; sk++)
                        acc += (s[sk] / sum) * VD[((b * H + h) * SK + sk) * DH + d];
                    out[((b * H + h) * SQ + sq) * DH + d] = acc;
                }
            }
}

/**
 * Forward: fused vs an independent naive attention (ground truth).
 * @param name (const char*)
 * @param with_mask (int)
 * @param with_bias (int)
 * @return (int)
 */
static int check_forward(const char* name, int with_mask, int with_bias) {
    float scale = 1.0f / sqrtf((float)DH);
    float nref[NEL], got[NEL];
    naive(with_mask, with_bias, scale, nref);
    Tensor* q       = cml_tensor(QD, qs, 4, &cpu_f32);
    Tensor* k       = cml_tensor(KD, ks, 4, &cpu_f32);
    Tensor* v       = cml_tensor(VD, ks, 4, &cpu_f32);
    Tensor* mask    = with_mask ? cml_tensor(MASKD, ms, 4, &cpu_f32) : NULL;
    Tensor* bias    = with_bias ? cml_tensor(BIASD, ms, 4, &cpu_f32) : NULL;
    Tensor* o       = uop_sdpa(q, k, v, mask, bias, scale);
    const float* od = (const float*)tensor_data_ptr(o);
    for (int i = 0; i < NEL; i++)
        got[i] = od ? od[i] : 0.0f / 0.0f;
    free_tensors(q, k, v, mask, bias, o, NULL);
    cml_reset_ir_context();
    float md = 0.0f;
    for (int i = 0; i < NEL; i++)
        md = fmaxf(md, fabsf(nref[i] - got[i]));
    int ok = md < 1e-5f;
    printf("  %-16s fwd fused-vs-naive maxdiff=%.3e %s\n", name, (double)md, ok ? "PASS" : "FAIL");
    return ok;
}

/**
 * sum(fused SDPA); with grads set, backpropagates and copies the q, k and v gradients.
 * @param with_mask (int)
 * @param with_bias (int)
 * @param scale (float)
 * @param grads (float (*)[NEL]) - may be NULL
 * @return (float) loss, or 0 with grads set
 */
static float fwd_loss(int with_mask, int with_bias, float scale, float (*grads)[NEL]) {
    Tensor* q        = cml_tensor(QD, qs, 4, &cpu_f32);
    Tensor* k        = cml_tensor(KD, ks, 4, &cpu_f32);
    Tensor* v        = cml_tensor(VD, ks, 4, &cpu_f32);
    q->requires_grad = k->requires_grad = v->requires_grad = grads != NULL;
    Tensor* mask = with_mask ? cml_tensor(MASKD, ms, 4, &cpu_f32) : NULL;
    Tensor* bias = with_bias ? cml_tensor(BIASD, ms, 4, &cpu_f32) : NULL;
    Tensor* o    = uop_sdpa(q, k, v, mask, bias, scale);
    Tensor* loss = uop_sum(o, &(ReduceParams){0});
    float val    = 0.0f;
    if (grads) {
        tensor_backward(loss, NULL, false, false);
        copy_grad(grads[0], q, NEL);
        copy_grad(grads[1], k, NEL);
        copy_grad(grads[2], v, NEL);
    } else {
        val = tensor_get_float(loss, 0);
    }
    free_tensors(q, k, v, mask, bias, o, loss);
    cml_reset_ir_context();
    return val;
}

/**
 * Gradient check: analytic dq/dk/dv vs finite differences of the fused forward.
 * @param name (const char*)
 * @param with_mask (int)
 * @param with_bias (int)
 * @return (int)
 */
static int check_grad(const char* name, int with_mask, int with_bias) {
    float scale = 1.0f / sqrtf((float)DH);
    float grads[3][NEL], md = 0.0f;
    float* inputs[3] = {QD, KD, VD};
    fwd_loss(with_mask, with_bias, scale, grads);
    for (int i = 0; i < 3; i++) {
        float d;
        MAX_GRAD_DIFF(d, inputs[i], grads[i], NEL, 1e-3f,
                      fwd_loss(with_mask, with_bias, scale, NULL));
        md = fmaxf(md, d);
    }
    int ok = md < 5e-3f;
    printf("  %-16s grad vs finite-diff maxdiff=%.3e %s\n", name, (double)md, ok ? "PASS" : "FAIL");
    return ok;
}

/**
 * Native bf16 forward matches the f32 reference within bf16 precision.
 * @return (int)
 */
static int check_bf16(void) {
    float scale = 1.0f / sqrtf((float)DH);
    float ref[NEL];
    {
        Tensor* q       = cml_tensor(QD, qs, 4, &cpu_f32);
        Tensor* k       = cml_tensor(KD, ks, 4, &cpu_f32);
        Tensor* v       = cml_tensor(VD, ks, 4, &cpu_f32);
        Tensor* o       = uop_sdpa(q, k, v, NULL, NULL, scale);
        const float* od = (const float*)tensor_data_ptr(o);
        for (int i = 0; i < NEL; i++)
            ref[i] = od[i];
        free_tensors(q, k, v, NULL, NULL, o, NULL);
        cml_reset_ir_context();
    }
    Tensor* qf = cml_tensor(QD, qs, 4, &cpu_f32);
    Tensor* kf = cml_tensor(KD, ks, 4, &cpu_f32);
    Tensor* vf = cml_tensor(VD, ks, 4, &cpu_f32);
    Tensor* q  = cml_cast(qf, DTYPE_BFLOAT16);
    Tensor* k  = cml_cast(kf, DTYPE_BFLOAT16);
    Tensor* v  = cml_cast(vf, DTYPE_BFLOAT16);
    Tensor* o  = uop_sdpa(q, k, v, NULL, NULL, scale);
    float md   = 0.0f;
    for (int i = 0; i < NEL; i++)
        md = fmaxf(md, fabsf(tensor_get_float(o, i) - ref[i]));
    free_tensors(q, k, v, qf, kf, o, vf);
    cml_reset_ir_context();
    int ok = md < 3e-2f;
    printf("  %-16s bf16-vs-f32 maxdiff=%.3e %s\n", "native-bf16", (double)md,
           ok ? "PASS" : "FAIL");
    return ok;
}

#define PACKED_H 2
#define PACKED_S 70
#define PACKED_D 12
#define PACKED_N (2 * PACKED_S * PACKED_D)

/**
 * Attention over [2, S, H * D] operands with the heads packed or split out, and its gradients.
 * @param packed (bool)
 * @param causal (bool)
 * @param out (float*) - PACKED_N outputs, then the q, k and v gradients
 * @return (void)
 */
static void run_packed(bool packed, bool causal, float* out) {
    static float x[3 * PACKED_N], m[PACKED_S * PACKED_S];
    for (int i = 0; i < 3 * PACKED_N; i++)
        x[i] = 0.07f * (float)((i * 31) % 41 - 20);
    for (int i = 0; i < PACKED_S * PACKED_S; i++)
        m[i] = i % PACKED_S > i / PACKED_S;
    int shape[] = {2, PACKED_S, PACKED_D}, square[] = {1, 1, PACKED_S, PACKED_S};
    int heads[] = {2, PACKED_S, PACKED_H, PACKED_D / PACKED_H}, swap[] = {0, 2, 1, 3};
    Tensor *leaf[3], *op[3], *mask = causal ? cml_tensor(m, square, 4, &cpu_f32) : NULL;
    for (int i = 0; i < 3; i++) {
        leaf[i]                = cml_tensor(x + i * PACKED_N, shape, 3, &cpu_f32);
        leaf[i]->requires_grad = true;
        op[i]                  = packed ? leaf[i]
                                        : uop_permute(uop_reshape(leaf[i], &(ReshapeParams){heads, 4}),
                                                      &(PermuteParams){swap, 4});
    }
    Tensor* y = packed ? uop_sdpa_packed(op[0], op[1], op[2], PACKED_H, mask, NULL)
                       : uop_scaled_dot_product_attention(op[0], op[1], op[2], mask);
    if (!packed)
        y = uop_reshape(uop_permute(y, &(PermuteParams){swap, 4}), &(ReshapeParams){shape, 3});
    memcpy(out, tensor_data_ptr(y), PACKED_N * sizeof(float));
    tensor_backward(uop_sum(uop_mul(y, y), &(ReduceParams){0}), NULL, false, false);
    for (int i = 0; i < 3; i++)
        copy_grad(out + (i + 1) * PACKED_N, leaf[i], PACKED_N);
    cml_reset_ir_context();
}

/**
 * Packed-head attention and its gradients match splitting the heads out first.
 * @param causal (bool)
 * @return (int)
 */
static int check_packed(bool causal) {
    static float split[4 * PACKED_N], packed[4 * PACKED_N];
    run_packed(false, causal, split);
    run_packed(true, causal, packed);
    int ok = arrays_close(packed, split, 4 * PACKED_N, 1e-4f);
    printf("  %-16s packed-vs-split %s\n", causal ? "causal" : "plain", ok ? "PASS" : "FAIL");
    return ok;
}

int main(void) {
    cml_init();
    init_data();
    printf("Fused SDPA (UOP_SDPA) vs compose\n");
    int ok = 1;
    ok &= check_forward("plain", 0, 0);
    ok &= check_forward("mask", 1, 0);
    ok &= check_forward("bias", 0, 1);
    ok &= check_forward("mask+bias", 1, 1);
    ok &= check_grad("plain", 0, 0);
    ok &= check_grad("mask", 1, 0);
    ok &= check_grad("bias", 0, 1);
    ok &= check_bf16();
    ok &= check_packed(false);
    ok &= check_packed(true);
    printf(ok ? "Fused SDPA equivalence holds.\n" : "FAILED.\n");
    return ok ? 0 : 1;
}
