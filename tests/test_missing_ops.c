#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "tensor/tensor.h"
#include "ops/uops.h"
#include "autograd/autograd.h"
#include "test_harness.h"

#define APPROX(a, b) (fabsf((a) - (b)) < 1e-4f)

static int test_sort_ascending(void) {
    float data[] = {3.0f, 1.0f, 4.0f, 1.0f, 5.0f};
    int shape[]  = {5};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_sort(t, 0, false);
    tensor_ensure_executed(out);
    float* d = out->data;
    if (!arrays_close(d, (float[]){1.0f, 1.0f, 3.0f, 4.0f, 5.0f}, 5, 1e-4f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_sort_descending(void) {
    float data[] = {3.0f, 1.0f, 4.0f, 1.0f, 5.0f};
    int shape[]  = {5};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_sort(t, 0, true);
    tensor_ensure_executed(out);
    float* d = out->data;
    if (!arrays_close(d, (float[]){5.0f, 4.0f, 3.0f, 1.0f, 1.0f}, 5, 1e-4f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_topk(void) {
    float data[] = {3.0f, 1.0f, 4.0f, 1.0f, 5.0f, 9.0f, 2.0f, 6.0f};
    int shape[]  = {8};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_topk(t, 3, 0, true, NULL);
    tensor_ensure_executed(out);
    if (out->numel != 3)
        return 0;
    float* d = out->data;
    if (!arrays_close(d, (float[]){9.0f, 6.0f, 5.0f}, 3, 1e-4f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_topk_large_k(void) {
    enum { LANES = 3, N = 1000, K = 70 };
    static float data[LANES * N], ref[LANES * N];
    int shape[] = {N, LANES};
    for (int i = 0; i < LANES * N; i++)
        data[i] = ref[i] = (float)((i * 7919) % 101) - 50.0f;
    for (int largest = 0; largest < 2; largest++) {
        Tensor* t    = tensor_from_data(data, shape, 2, &cpu_f32);
        Tensor* idx  = NULL;
        Tensor* out  = uop_topk(t, K, 0, largest, &idx);
        Tensor* full = uop_argsort(t, 0, largest);
        tensor_ensure_executed(out);
        tensor_ensure_executed(idx);
        tensor_ensure_executed(full);
        for (int i = 0; i < K * LANES; i++) {
            float at = ((float*)full->data)[i];
            if (((float*)idx->data)[i] != at ||
                ((float*)out->data)[i] != ref[(int)at * LANES + i % LANES])
                return 0;
        }
        tensor_free(full);
        tensor_free(idx);
        tensor_free(out);
        tensor_free(t);
    }
    return 1;
}

static int test_topk_v_shaped(void) {
    enum { N = 1 << 18, K = N / 2 };
    static float data[N];
    int shape[] = {N};
    for (int i = 0; i < N; i++)
        data[i] = (float)abs(i - N / 2);
    for (int largest = 0; largest < 2; largest++) {
        Tensor* t   = tensor_from_data(data, shape, 1, &cpu_f32);
        Tensor* out = uop_topk(t, K, 0, largest, NULL);
        tensor_ensure_executed(out);
        for (int i = 0; i < K; i++)
            if (((float*)out->data)[i] != (float)(largest ? N / 2 - (i + 1) / 2 : (i + 1) / 2))
                return 0;
        tensor_free(out);
        tensor_free(t);
    }
    return 1;
}

static int test_topk_indices_have_no_gradient(void) {
    float data[]     = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    int shape[]      = {5};
    Tensor* t        = tensor_from_data(data, shape, 1, &cpu_f32);
    t->requires_grad = true;
    Tensor* idx      = NULL;
    Tensor* out      = uop_topk(t, 2, 0, true, &idx);
    Tensor* loss     = uop_sum(uop_mul(out, idx), NULL);
    tensor_backward(loss, NULL, false, false);
    tensor_ensure_executed(t->grad);
    return arrays_close(t->grad->data, (float[]){0.0f, 0.0f, 0.0f, 3.0f, 4.0f}, 5, 1e-4f);
}

static int test_topk_create_and_execute_checks_params(void) {
    float data[]     = {1.0f, 3.0f, 2.0f};
    int shape[]      = {3};
    Tensor* t        = tensor_from_data(data, shape, 1, &cpu_f32);
    TopkParams fits  = {2, -1, true, false};
    TopkParams large = {4, 0, true, false};
    TopkParams axis  = {1, 1, true, false};
    Tensor* out      = uop_create_and_execute(UOP_TOPK, &t, 1, &fits);
    tensor_ensure_executed(out);
    return arrays_close(out->data, (float[]){3.0f, 2.0f}, 2, 1e-4f) &&
           !uop_create_and_execute(UOP_TOPK, &t, 1, &large) &&
           !uop_create_and_execute(UOP_TOPK, &t, 1, &axis);
}

static int test_any_all(void) {
    {
        float data[] = {0.0f, 0.0f, 1.0f, 0.0f};
        int shape[]  = {4};
        Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
        Tensor* out  = uop_any(t, NULL);
        tensor_ensure_executed(out);
        if (!APPROX(((float*)out->data)[0], 1.0f)) {
            tensor_free(t);
            tensor_free(out);
            return 0;
        }
        tensor_free(t);
        tensor_free(out);
    }
    {
        float data[] = {0.0f, 0.0f, 0.0f};
        int shape[]  = {3};
        Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
        Tensor* out  = uop_any(t, NULL);
        tensor_ensure_executed(out);
        if (!APPROX(((float*)out->data)[0], 0.0f)) {
            tensor_free(t);
            tensor_free(out);
            return 0;
        }
        tensor_free(t);
        tensor_free(out);
    }
    {
        float data[] = {1.0f, 2.0f, 3.0f};
        int shape[]  = {3};
        Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
        Tensor* out  = uop_all(t, NULL);
        tensor_ensure_executed(out);
        if (!APPROX(((float*)out->data)[0], 1.0f)) {
            tensor_free(t);
            tensor_free(out);
            return 0;
        }
        tensor_free(t);
        tensor_free(out);
    }
    {
        float data[] = {1.0f, 0.0f, 3.0f};
        int shape[]  = {3};
        Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
        Tensor* out  = uop_all(t, NULL);
        tensor_ensure_executed(out);
        if (!APPROX(((float*)out->data)[0], 0.0f)) {
            tensor_free(t);
            tensor_free(out);
            return 0;
        }
        tensor_free(t);
        tensor_free(out);
    }
    return 1;
}

static int test_hard_sigmoid(void) {
    float data[] = {-4.0f, -3.0f, 0.0f, 3.0f, 4.0f};
    int shape[]  = {5};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_hard_sigmoid(t);
    tensor_ensure_executed(out);
    float* d = out->data;

    if (!arrays_close(d, (float[]){0.0f, 0.0f, 0.5f, 1.0f, 1.0f}, 5, 1e-4f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_hard_tanh(void) {
    float data[] = {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f};
    int shape[]  = {6};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_hard_tanh(t);
    tensor_ensure_executed(out);
    float* d = out->data;
    if (!arrays_close(d, (float[]){-1.0f, -1.0f, 0.0f, 0.5f, 1.0f, 1.0f}, 6, 1e-4f))
        return 0;
    tensor_free(t);
    tensor_free(out);
    return 1;
}

static int test_quick_gelu(void) {
    float data[] = {-1.0f, 0.0f, 1.0f, 2.0f};
    int shape[]  = {4};
    Tensor* t    = tensor_from_data(data, shape, 1, &cpu_f32);
    Tensor* out  = uop_quick_gelu(t);
    tensor_ensure_executed(out);
    float* d = out->data;
    for (int i = 0; i < 4; i++) {
        float x        = data[i];
        float expected = x * (1.0f / (1.0f + expf(-1.702f * x)));
        if (!APPROX(d[i], expected))
            return 0;
    }
    tensor_free(t);
    tensor_free(out);
    return 1;
}

int main(void) {
    printf("Missing Ops Tests\n");

    TEST(sort_ascending);
    TEST(sort_descending);
    TEST(topk);
    TEST(topk_large_k);
    TEST(topk_v_shaped);
    TEST(topk_indices_have_no_gradient);
    TEST(topk_create_and_execute_checks_params);
    TEST(any_all);
    TEST(hard_sigmoid);
    TEST(hard_tanh);
    TEST(quick_gelu);

    return TEST_SUMMARY();
}
