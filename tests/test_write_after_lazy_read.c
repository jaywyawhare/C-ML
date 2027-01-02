#include <stdio.h>
#include "cml.h"
#include "tensor/tensor_views.h"
#include "ops/uops.h"
#include "test_harness.h"

static Tensor* f32_1(float v) {
    Tensor* t = cml_tensor_1d(&v, 1);
    if (t)
        tensor_ensure_executed(t);
    return t;
}

int main(void) {
    cml_init();
    printf("=== Write after lazy read ===\n");

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        tensor_set_float(x, 0, 5.0f);
        CHECK("element write keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        CHECK("element write updates the destination", tensor_get_float(x, 0) == 5.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        tensor_fill_range(x, 0, 2, 5.0f);
        CHECK("row fill keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x     = cml_ones_2d(2, 2);
        float vals[2] = {5.0f, 5.0f};
        Tensor* src   = cml_tensor_1d(vals, 2);
        Tensor* two   = f32_1(2.0f);
        Tensor* y;
        tensor_ensure_executed(x);
        tensor_ensure_executed(src);
        y = cml_mul(x, two);
        tensor_copy_range(x, 0, src);
        CHECK("copy_range keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(src);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        float vals[4] = {5.0f, 5.0f, 5.0f, 5.0f};
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        tensor_assign_data(x, vals, sizeof vals);
        CHECK("assign_data keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x     = cml_ones_2d(2, 2);
        float vals[4] = {5.0f, 1.0f, 1.0f, 1.0f};
        Tensor* src   = cml_tensor_2d(vals, 2, 2);
        Tensor* two   = f32_1(2.0f);
        Tensor* y;
        tensor_ensure_executed(x);
        tensor_ensure_executed(src);
        y = cml_mul(x, two);
        tensor_assign(x, src);
        CHECK("assign keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        CHECK("assign updates the destination", tensor_get_float(x, 0) == 5.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(src);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        int shape[1] = {4};
        Tensor* v;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        v = tensor_reshape_view(x, shape, 1);
        tensor_set_float(v, 0, 5.0f);
        CHECK("view alias write keeps pending reader of base", tensor_get_float(y, 0) == 2.0f);
        tensor_free(v);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x    = cml_ones_2d(2, 2);
        int shape[1] = {4};
        Tensor* v;
        Tensor* two;
        Tensor* y;
        tensor_ensure_executed(x);
        v   = tensor_reshape_view(x, shape, 1);
        two = f32_1(2.0f);
        y   = cml_mul(v, two);
        tensor_set_float(x, 0, 5.0f);
        CHECK("base write keeps pending reader of view", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(v);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x     = cml_ones_2d(2, 2);
        Tensor* two   = f32_1(2.0f);
        Tensor* three = f32_1(3.0f);
        Tensor* y;
        Tensor* z;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        z = cml_mul(x, three);
        tensor_set_float(x, 0, 5.0f);
        CHECK("first pending reader sees old value", tensor_get_float(y, 0) == 2.0f);
        CHECK("second pending reader sees old value", tensor_get_float(z, 0) == 3.0f);
        tensor_free(z);
        tensor_free(y);
        tensor_free(three);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        Tensor* z;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        z = cml_add(y, two);
        tensor_set_float(x, 0, 5.0f);
        CHECK("chained graph sees old value", tensor_get_float(z, 0) == 4.0f);
        tensor_free(z);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x = cml_ones_2d(2, 2);
        Tensor* two;
        Tensor* y;
        tensor_set_float(x, 0, 5.0f);
        CHECK("write with no pending reader updates x", tensor_get_float(x, 0) == 5.0f);
        two = f32_1(2.0f);
        y   = cml_mul(x, two);
        CHECK("later reader sees the written value", tensor_get_float(y, 0) == 10.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        Tensor* z;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        tensor_set_float(x, 0, 5.0f);
        CHECK("pending reader still sees old value", tensor_get_float(y, 0) == 2.0f);
        z = cml_mul(x, two);
        CHECK("later reader sees new value", tensor_get_float(z, 0) == 10.0f);
        tensor_free(z);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        float* p;
        tensor_ensure_executed(x);
        tensor_track_writes(x);
        y = cml_mul(x, two);
        p = (float*)tensor_data_ptr(x);
        CHECK("data_ptr is writable", p != NULL);
        if (p)
            p[0] = 5.0f;
        CHECK("data_ptr write keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x    = cml_ones_2d(2, 2);
        int start[2] = {0, 0}, end[2] = {1, 2}, step[2] = {1, 1};
        SliceParams prm = {.start = start, .end = end, .step = step, .num_dims = 2};
        Tensor* s;
        Tensor* two;
        Tensor* y;
        tensor_ensure_executed(x);
        s   = uop_slice(x, &prm);
        two = f32_1(2.0f);
        y   = cml_mul(s, two);
        tensor_set_float(x, 0, 5.0f);
        CHECK("pending slice reader sees old value", tensor_get_float(y, 0) == 2.0f);
        tensor_free(y);
        tensor_free(two);
        tensor_free(s);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x   = cml_ones_2d(2, 2);
        Tensor* two = f32_1(2.0f);
        Tensor* y;
        Tensor* loss;
        tensor_ensure_executed(x);
        tensor_set_requires_grad(x, true);
        y = cml_mul(x, two);
        tensor_set_float(x, 0, 5.0f);
        loss = cml_sum(y, -1, false);
        cml_backward(loss, NULL, false, false);
        CHECK("autograd forward uses old value", tensor_get_float(y, 0) == 2.0f);
        CHECK("autograd gradient stays correct", x->grad && tensor_get_float(x->grad, 0) == 2.0f);
        tensor_free(loss);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    {
        Tensor* x     = cml_ones_2d(2, 2);
        Tensor* two   = f32_1(2.0f);
        Tensor* three = f32_1(3.0f);
        Tensor* y;
        tensor_ensure_executed(x);
        y = cml_mul(x, two);
        cml_mul_(x, three);
        CHECK("in-place write keeps pending reader", tensor_get_float(y, 0) == 2.0f);
        CHECK("in-place write updates destination", tensor_get_float(x, 0) == 3.0f);
        tensor_free(three);
        tensor_free(y);
        tensor_free(two);
        tensor_free(x);
        cml_reset_ir_context();
    }

    return TEST_SUMMARY();
}
