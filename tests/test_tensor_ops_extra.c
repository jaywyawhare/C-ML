#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cml.h"
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "test_harness.h"

static const TensorConfig cpu_f32 = {
    .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

#define APPROX(a, b) (fabsf((a) - (b)) < 1e-4f)

static int test_where(void) {
    float cond_data[] = {1.0f, 0.0f, 1.0f, 0.0f};
    float x_data[]    = {10.0f, 20.0f, 30.0f, 40.0f};
    float y_data[]    = {-1.0f, -2.0f, -3.0f, -4.0f};
    int shape[]       = {4};

    Tensor* cond = tensor_from_data(cond_data, shape, 1, &cpu_f32);
    Tensor* x    = tensor_from_data(x_data, shape, 1, &cpu_f32);
    Tensor* y    = tensor_from_data(y_data, shape, 1, &cpu_f32);

    Tensor* result = tensor_where(cond, x, y);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 10.0f))
        return 0;
    if (!APPROX(out[1], -2.0f))
        return 0;
    if (!APPROX(out[2], 30.0f))
        return 0;
    if (!APPROX(out[3], -4.0f))
        return 0;

    tensor_free(cond);
    tensor_free(x);
    tensor_free(y);
    tensor_free(result);
    return 1;
}

static int test_one_hot(void) {
    float idx_data[] = {0.0f, 2.0f, 1.0f};
    int shape[]      = {3};
    Tensor* indices  = tensor_from_data(idx_data, shape, 1, &cpu_f32);

    Tensor* result = tensor_one_hot(indices, 4);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 2)
        return 0;
    if (result->shape[0] != 3 || result->shape[1] != 4)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 1.0f))
        return 0;
    if (!APPROX(out[1], 0.0f))
        return 0;
    if (!APPROX(out[4], 0.0f))
        return 0;
    if (!APPROX(out[6], 1.0f))
        return 0;
    if (!APPROX(out[9], 1.0f))
        return 0;

    tensor_free(indices);
    tensor_free(result);
    return 1;
}

static int test_roll(void) {
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    int shape[]  = {5};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);

    Tensor* result = tensor_roll(t, 2, 0);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 4.0f))
        return 0;
    if (!APPROX(out[1], 5.0f))
        return 0;
    if (!APPROX(out[2], 1.0f))
        return 0;
    if (!APPROX(out[3], 2.0f))
        return 0;
    if (!APPROX(out[4], 3.0f))
        return 0;

    tensor_free(t);
    tensor_free(result);
    return 1;
}

static int test_nonzero(void) {
    float data[] = {0.0f, 3.0f, 0.0f, 5.0f, 7.0f, 0.0f};
    int shape[]  = {2, 3};
    Tensor* t    = tensor_from_data(data, shape, 2, &cpu_f32);

    Tensor* result = tensor_nonzero(t);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 2)
        return 0;
    if (result->shape[0] != 3)
        return 0;
    if (result->shape[1] != 2)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 0.0f))
        return 0;
    if (!APPROX(out[1], 1.0f))
        return 0;
    if (!APPROX(out[2], 1.0f))
        return 0;
    if (!APPROX(out[3], 0.0f))
        return 0;
    if (!APPROX(out[4], 1.0f))
        return 0;
    if (!APPROX(out[5], 1.0f))
        return 0;

    tensor_free(t);
    tensor_free(result);
    return 1;
}

static int test_copysign(void) {
    float a_data[] = {1.0f, -2.0f, 3.0f, -4.0f};
    float b_data[] = {-1.0f, 1.0f, -1.0f, 1.0f};
    int shape[]    = {4};

    Tensor* a = tensor_from_data(a_data, shape, 1, &cpu_f32);
    Tensor* b = tensor_from_data(b_data, shape, 1, &cpu_f32);

    Tensor* result = tensor_copysign(a, b);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], -1.0f))
        return 0;
    if (!APPROX(out[1], 2.0f))
        return 0;
    if (!APPROX(out[2], -3.0f))
        return 0;
    if (!APPROX(out[3], 4.0f))
        return 0;

    tensor_free(a);
    tensor_free(b);
    tensor_free(result);
    return 1;
}

static int test_logaddexp(void) {
    float a_data[] = {1.0f, 2.0f};
    float b_data[] = {3.0f, 4.0f};
    int shape[]    = {2};

    Tensor* a = tensor_from_data(a_data, shape, 1, &cpu_f32);
    Tensor* b = tensor_from_data(b_data, shape, 1, &cpu_f32);

    Tensor* result = tensor_logaddexp(a, b);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out      = (float*)result->data;
    float expected0 = logf(expf(1.0f) + expf(3.0f));
    float expected1 = logf(expf(2.0f) + expf(4.0f));
    if (!APPROX(out[0], expected0))
        return 0;
    if (!APPROX(out[1], expected1))
        return 0;

    tensor_free(a);
    tensor_free(b);
    tensor_free(result);
    return 1;
}

static int test_multinomial(void) {
    float probs_data[] = {0.0f, 0.0f, 1.0f, 0.0f};
    int shape[]        = {4};
    Tensor* probs      = tensor_from_data(probs_data, shape, 1, &cpu_f32);

    Tensor* result = tensor_multinomial(probs, 3, true);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->shape[0] != 3)
        return 0;

    int32_t* out = (int32_t*)result->data;
    for (int i = 0; i < 3; i++) {
        if (out[i] != 2)
            return 0;
    }

    tensor_free(probs);
    tensor_free(result);
    return 1;
}

static int test_einsum_matmul(void) {
    float a_data[] = {1, 2, 3, 4, 5, 6};
    float b_data[] = {7, 8, 9, 10, 11, 12};
    int a_shape[]  = {2, 3};
    int b_shape[]  = {3, 2};

    Tensor* a = tensor_from_data(a_data, a_shape, 2, &cpu_f32);
    Tensor* b = tensor_from_data(b_data, b_shape, 2, &cpu_f32);

    Tensor* tensors[] = {a, b};
    Tensor* result    = tensor_einsum("ij,jk->ik", tensors, 2);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 2 || result->shape[0] != 2 || result->shape[1] != 2)
        return 0;

    float* out = (float*)result->data;

    if (!APPROX(out[0], 58.0f))
        return 0;
    if (!APPROX(out[1], 64.0f))
        return 0;
    if (!APPROX(out[2], 139.0f))
        return 0;
    if (!APPROX(out[3], 154.0f))
        return 0;

    tensor_free(a);
    tensor_free(b);
    tensor_free(result);
    return 1;
}

static int test_einsum_trace(void) {
    float data[] = {1, 2, 3, 4};
    int shape[]  = {2, 2};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);

    Tensor* tensors[] = {a};
    Tensor* result    = tensor_einsum("ii->", tensors, 1);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 5.0f))
        return 0;

    tensor_free(a);
    tensor_free(result);
    return 1;
}

static int test_einsum_diagonal(void) {
    float data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int shape[]  = {3, 3};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);

    Tensor* tensors[] = {a};
    Tensor* result    = tensor_einsum("ii->i", tensors, 1);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 1 || result->shape[0] != 3)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 1.0f))
        return 0;
    if (!APPROX(out[1], 5.0f))
        return 0;
    if (!APPROX(out[2], 9.0f))
        return 0;

    tensor_free(a);
    tensor_free(result);
    return 1;
}

static int test_einsum_outer(void) {
    float a_data[] = {1, 2, 3};
    float b_data[] = {4, 5};
    int a_shape[]  = {3};
    int b_shape[]  = {2};

    Tensor* a = tensor_from_data(a_data, a_shape, 1, &cpu_f32);
    Tensor* b = tensor_from_data(b_data, b_shape, 1, &cpu_f32);

    Tensor* tensors[] = {a, b};
    Tensor* result    = tensor_einsum("i,j->ij", tensors, 2);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 2 || result->shape[0] != 3 || result->shape[1] != 2)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 4.0f))
        return 0;
    if (!APPROX(out[1], 5.0f))
        return 0;
    if (!APPROX(out[2], 8.0f))
        return 0;
    if (!APPROX(out[3], 10.0f))
        return 0;
    if (!APPROX(out[4], 12.0f))
        return 0;
    if (!APPROX(out[5], 15.0f))
        return 0;

    tensor_free(a);
    tensor_free(b);
    tensor_free(result);
    return 1;
}

static int test_einsum_sum_all(void) {
    float data[] = {1, 2, 3, 4, 5, 6};
    int shape[]  = {2, 3};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);

    Tensor* tensors[] = {a};
    Tensor* result    = tensor_einsum("ij->", tensors, 1);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 21.0f))
        return 0;

    tensor_free(a);
    tensor_free(result);
    return 1;
}

static int test_einsum_transpose(void) {
    float data[] = {1, 2, 3, 4, 5, 6};
    int shape[]  = {2, 3};
    Tensor* a    = tensor_from_data(data, shape, 2, &cpu_f32);

    Tensor* tensors[] = {a};
    Tensor* result    = tensor_einsum("ij->ji", tensors, 1);
    if (!result)
        return 0;
    tensor_ensure_executed(result);
    if (!result->data)
        return 0;

    if (result->ndim != 2 || result->shape[0] != 3 || result->shape[1] != 2)
        return 0;

    float* out = (float*)result->data;
    if (!APPROX(out[0], 1.0f))
        return 0;
    if (!APPROX(out[1], 4.0f))
        return 0;
    if (!APPROX(out[2], 2.0f))
        return 0;
    if (!APPROX(out[3], 5.0f))
        return 0;
    if (!APPROX(out[4], 3.0f))
        return 0;
    if (!APPROX(out[5], 6.0f))
        return 0;

    tensor_free(a);
    tensor_free(result);
    return 1;
}

/**
 * Compare an einsum over seeded operands, and its gradients, with direct summation over all labels.
 * @param eq (const char*)
 * @param shapes (int[][4]) shape per operand
 * @param n (int) number of operands
 * @param dtype (DType)
 * @return (int)
 */
static int einsum_vs_loops(const char* eq, int shapes[][4], int n, DType dtype) {
    static float want[4096], dg[3][512], dv[3][512];
    int size[128] = {0}, idx[128] = {0}, pos[3];
    Tensor* t[3];
    const char* arrow = strstr(eq, "->");
    const char* sub[3];
    int len[3];
    const char* s  = eq;
    TensorConfig c = {.dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    memset(want, 0, sizeof(want));
    memset(dg, 0, sizeof(dg));
    for (int i = 0; i < n; i++) {
        sub[i] = s;
        len[i] = (int)strcspn(s, ",-");
        s += len[i] + 1;
        for (int d = 0; d < len[i]; d++)
            size[(int)sub[i][d]] = shapes[i][d];
        t[i] = tensor_zeros(shapes[i], len[i], &c);
        for (size_t k = 0; k < t[i]->numel; k++) {
            dv[i][k] = (float)((k * 7 + (size_t)i * 3) % 9) - 3.0f;
            tensor_set_float(t[i], k, dv[i][k]);
        }
        t[i]->requires_grad = dtype == DTYPE_FLOAT32;
    }
    const char* ol = arrow + 2;
    for (;;) {
        size_t o = 0;
        float p  = 1.0f;
        for (int d = 0; ol[d]; d++)
            o = o * (size_t)size[(int)ol[d]] + (size_t)idx[(int)ol[d]];
        for (int i = 0; i < n; i++) {
            pos[i] = 0;
            for (int d = 0; d < len[i]; d++)
                pos[i] = pos[i] * size[(int)sub[i][d]] + idx[(int)sub[i][d]];
            p *= dv[i][pos[i]];
        }
        want[o] += p;
        for (int i = 0; i < n; i++) {
            float q = 1.0f;
            for (int j = 0; j < n; j++)
                q *= j == i ? 1.0f : dv[j][pos[j]];
            dg[i][pos[i]] += q;
        }
        int l = 0;
        while (l < 128 && (!size[l] || ++idx[l] == size[l]))
            idx[l++] = 0;
        if (l == 128)
            break;
    }
    Tensor* r = tensor_einsum(eq, t, n);
    int ok    = r != NULL;
    if (ok && dtype == DTYPE_FLOAT32)
        cml_backward(uop_sum(r, &(ReduceParams){0}), NULL, false, false);
    ok = ok && tensor_ensure_executed(r) == 0;
    for (size_t k = 0; ok && k < r->numel; k++)
        ok = fabsf(tensor_get_float(r, k) - want[k]) < 1e-3f;
    for (int i = 0; ok && dtype == DTYPE_FLOAT32 && i < n; i++) {
        ok = t[i]->grad && tensor_ensure_executed(t[i]->grad) == 0;
        for (size_t k = 0; ok && k < t[i]->numel; k++)
            ok = fabsf(tensor_get_float(t[i]->grad, k) - dg[i][k]) < 1e-3f;
    }
    if (!ok)
        printf("(%s dtype %d) ", eq, (int)dtype);
    for (int i = 0; i < n; i++)
        tensor_free(t[i]);
    cml_reset_ir_context();
    return ok;
}

static int test_einsum_matches_loops(void) {
    int ok               = 1;
    const DType types[3] = {DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_INT32};
    for (int k = 0; k < 3; k++) {
        ok &= einsum_vs_loops("ij,jk->ki", (int[][4]){{2, 3}, {3, 4}}, 2, types[k]);
        ok &= einsum_vs_loops("bij,bjk->bik", (int[][4]){{2, 3, 4}, {2, 4, 5}}, 2, types[k]);
        ok &=
            einsum_vs_loops("bhqd,bhkd->bhqk", (int[][4]){{2, 2, 3, 4}, {2, 2, 5, 4}}, 2, types[k]);
        ok &= einsum_vs_loops("i,i->", (int[][4]){{4}, {4}}, 2, types[k]);
        ok &= einsum_vs_loops("ij,ij->i", (int[][4]){{3, 4}, {3, 4}}, 2, types[k]);
        ok &= einsum_vs_loops("ij,kl->", (int[][4]){{2, 3}, {2, 2}}, 2, types[k]);
        ok &= einsum_vs_loops("ijk->k", (int[][4]){{2, 3, 4}}, 1, types[k]);
        ok &= einsum_vs_loops("iij->j", (int[][4]){{3, 3, 2}}, 1, types[k]);
        ok &= einsum_vs_loops("iji->ij", (int[][4]){{3, 2, 3}}, 1, types[k]);
        ok &= einsum_vs_loops("ij,jk,kl->il", (int[][4]){{2, 3}, {3, 4}, {4, 2}}, 3, types[k]);
        ok &= einsum_vs_loops("i,ijk,k->j", (int[][4]){{2}, {2, 3, 4}, {4}}, 3, types[k]);
        ok &= einsum_vs_loops("ii,i->i", (int[][4]){{3, 3}, {3}}, 2, types[k]);
        ok &= einsum_vs_loops("ijkl,jl->ki", (int[][4]){{2, 3, 2, 4}, {3, 4}}, 2, types[k]);
    }
    return ok;
}

static int test_einsum_rejects_bad_equations(void) {
    int sh[2]   = {2, 3};
    Tensor* a   = tensor_ones(sh, 2, &cpu_f32);
    Tensor* t[] = {a, a};
    int ok      = !tensor_einsum("ij", t, 1) && !tensor_einsum("ijk->i", t, 1) &&
             !tensor_einsum("ij->k", t, 1) && !tensor_einsum("ij->ii", t, 1) &&
             !tensor_einsum("ij,jk->ik", t, 2) && !tensor_einsum("ij->i", t, 2) &&
             !tensor_einsum("ij,ij->i", t, 1) && tensor_einsum("ij, ij -> i", t, 2);
    tensor_free(a);
    cml_reset_ir_context();
    return ok;
}

static int test_bool_reductions_count(void) {
    float v[4]       = {1, -2, 3, 4};
    int n            = 4;
    Tensor* x        = tensor_from_data(v, &n, 1, &cpu_f32);
    Tensor* m        = uop_cmpgt(x, uop_fill(&n, 1, 0.0f));
    ReduceParams all = {0};
    Tensor *s = uop_sum(m, &all), *c = uop_cumsum(m, 0), *u = uop_mean(m, &all);
    int ok = tensor_ensure_executed(s) == 0 && tensor_ensure_executed(c) == 0 &&
             tensor_ensure_executed(u) == 0 && tensor_get_float(s, 0) == 3.0f &&
             tensor_get_float(c, 3) == 3.0f && tensor_get_float(u, 0) == 0.75f;
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

int main(void) {
    printf("=== Tensor Ops Extra Tests ===\n");

    TEST(where);
    TEST(one_hot);
    TEST(roll);
    TEST(nonzero);
    TEST(copysign);
    TEST(logaddexp);
    TEST(multinomial);
    TEST(einsum_matmul);
    TEST(einsum_trace);
    TEST(einsum_diagonal);
    TEST(einsum_outer);
    TEST(einsum_sum_all);
    TEST(einsum_transpose);
    TEST(einsum_matches_loops);
    TEST(einsum_rejects_bad_equations);
    TEST(bool_reductions_count);

    printf("\n%d / %d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
