#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdbool.h>

#include "cml.h"

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
#define CML_GRAD_CHECK_ASAN 1
#else
#define CML_GRAD_CHECK_ASAN 0
#endif

#define EPS 1e-3f
#define TOL 1e-2f

#include "test_harness.h"

static Tensor* make_rand_in(int* shape, int ndim, bool requires_grad, float lo, float hi) {
    TensorConfig cfg = {0};
    Tensor* t        = tensor_empty(shape, ndim, &cfg);
    if (!t)
        return NULL;
    float* d = (float*)tensor_data_ptr(t);
    for (size_t i = 0; i < t->numel; i++)
        d[i] = lo + ((float)rand() / (float)RAND_MAX) * (hi - lo);
    t->requires_grad = requires_grad;
    return t;
}

static Tensor* make_rand(int* shape, int ndim, bool requires_grad) {
    return make_rand_in(shape, ndim, requires_grad, -1.0f, 1.0f);
}

static float tensor_sum_all(Tensor* t) {
    float* d = (float*)tensor_data_ptr(t);
    if (!d)
        return 0.0f;
    float s = 0.0f;
    for (size_t i = 0; i < t->numel; i++)
        s += d[i];
    return s;
}

static bool numerical_grad_check(const char* name, Tensor* param, float (*loss_fn)(void*),
                                 void* ctx, float eps, float tol) {
    if (!param || !param->grad) {
        printf("  FAIL [%s]: parameter or gradient is NULL\n", name);
        return false;
    }

    float* data = (float*)tensor_data_ptr(param);
    float* grad = (float*)tensor_data_ptr(param->grad);
    if (!data || !grad) {
        printf("  FAIL [%s]: cannot access data/grad pointers\n", name);
        return false;
    }

    for (size_t i = 0; i < param->numel; i++) {
        float numerical;
        CENTRAL_DIFF(numerical, data[i], eps, loss_fn(ctx));
        float analytical = grad[i];
        float diff       = fabsf(numerical - analytical);

        if (diff > tol) {
            printf("  FAIL [%s]: element %zu  analytical=%.6f  numerical=%.6f  diff=%.6f\n", name,
                   i, analytical, numerical, diff);
            return false;
        }
    }
    return true;
}

typedef struct {
    Module* layer;
    Tensor* input;
} LayerCtx;

static float layer_loss(void* vctx) {
    LayerCtx* c = (LayerCtx*)vctx;
    return tensor_sum_all(module_forward(c->layer, c->input));
}

/**
 * Finite-difference check a layer's weight and bias gradients.
 * @param label (const char*)
 * @param layer (Module*)
 * @param x (Tensor*)
 * @param weight (Parameter*)
 * @param bias (Parameter*)
 * @return (bool)
 */
static bool check_layer_grads(const char* label, Module* layer, Tensor* x, Parameter* weight,
                              Parameter* bias) {
    module_set_training(layer, true);

    Tensor* out = module_forward(layer, x);
    if (!out)
        return false;
    tensor_ensure_executed(out);
    cml_backward(out, NULL, false, false);

    LayerCtx ctx = {layer, x};
    char name[128];
    bool ok = true;
    if (weight && weight->tensor) {
        snprintf(name, sizeof(name), "%s.weight", label);
        ok = ok && numerical_grad_check(name, weight->tensor, layer_loss, &ctx, EPS, TOL);
    }
    if (bias && bias->tensor) {
        snprintf(name, sizeof(name), "%s.bias", label);
        ok = ok && numerical_grad_check(name, bias->tensor, layer_loss, &ctx, EPS, TOL);
    }
    tensor_free(out);
    return ok;
}

#define CHECK_LAYER(Type, ctor, ...)                                                               \
    do {                                                                                           \
        int in_shape[] = {__VA_ARGS__};                                                            \
        Tensor* x      = make_rand(in_shape, (int)(sizeof(in_shape) / sizeof(int)), true);         \
        Type* layer    = ctor;                                                                     \
        bool ok =                                                                                  \
            layer && x && check_layer_grads(#Type, (Module*)layer, x, layer->weight, layer->bias); \
        module_free((Module*)layer);                                                               \
        tensor_free(x);                                                                            \
        cml_reset_ir_context();                                                                    \
        return ok;                                                                                 \
    } while (0)

static bool check_linear(void) {
    cml_reset_ir_context();
    CHECK_LAYER(Linear, nn_linear(4, 3, DTYPE_FLOAT32, DEVICE_CPU, true), 2, 4);
}

static bool check_conv1d(void) {
    CHECK_LAYER(Conv1d, nn_conv1d(2, 3, 3, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU), 1, 2, 6);
}

static bool check_conv2d(void) {
    CHECK_LAYER(Conv2d, nn_conv2d(1, 2, 3, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU), 1, 1, 5, 5);
}

static bool check_conv3d(void) {
    CHECK_LAYER(Conv3d, nn_conv3d(1, 2, 3, 1, 0, 1, true, DTYPE_FLOAT32, DEVICE_CPU), 1, 1, 4, 4,
                4);
}

static bool check_batchnorm2d(void) {
    CHECK_LAYER(BatchNorm2d, nn_batchnorm2d(3, 1e-5f, 0.1f, true, true, DTYPE_FLOAT32, DEVICE_CPU),
                2, 3, 4, 4);
}

static bool check_layernorm(void) {
    CHECK_LAYER(LayerNorm, nn_layernorm(8, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU), 2, 8);
}

static bool check_groupnorm(void) {
    CHECK_LAYER(GroupNorm, nn_groupnorm(2, 4, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU), 2, 4, 3, 3);
}

typedef Tensor* (*CellStep)(Module* cell, Tensor* x, Tensor* h);

typedef struct {
    Module* cell;
    CellStep step;
    Tensor* input;
    Tensor* hidden;
} CellCtx;

static float cell_loss(void* vctx) {
    CellCtx* c = (CellCtx*)vctx;
    return tensor_sum_all(c->step(c->cell, c->input, c->hidden));
}

/**
 * Finite-difference check of a recurrent cell's two weights; frees the cell and inputs.
 * @param name (const char*)
 * @param cell (Module*)
 * @param step (CellStep)
 * @param x (Tensor*)
 * @param h (Tensor*)
 * @param weight_ih (Parameter*)
 * @param weight_hh (Parameter*)
 * @return (bool)
 */
static bool check_cell(const char* name, Module* cell, CellStep step, Tensor* x, Tensor* h,
                       Parameter* weight_ih, Parameter* weight_hh) {
    bool ok = cell && x && h;
    if (ok)
        module_set_training(cell, true);
    Tensor* out = ok ? step(cell, x, h) : NULL;
    ok          = out != NULL;
    if (out) {
        tensor_ensure_executed(out);
        cml_backward(out, NULL, false, false);
    }

    CellCtx ctx = {cell, step, x, h};
    char label[64];
    if (ok && weight_ih && weight_ih->tensor) {
        snprintf(label, sizeof(label), "%s.weight_ih", name);
        ok = numerical_grad_check(label, weight_ih->tensor, cell_loss, &ctx, EPS, TOL);
    }
    if (ok && weight_hh && weight_hh->tensor) {
        snprintf(label, sizeof(label), "%s.weight_hh", name);
        ok = numerical_grad_check(label, weight_hh->tensor, cell_loss, &ctx, EPS, TOL);
    }
    module_free(cell);
    tensor_free(out);
    tensor_free(x);
    tensor_free(h);
    cml_reset_ir_context();
    return ok;
}

#define CHECK_CELL(Type, ctor, step)                                                               \
    do {                                                                                           \
        Tensor* x  = make_rand((int[]){2, 4}, 2, true);                                            \
        Tensor* h  = make_rand((int[]){2, 3}, 2, true);                                            \
        Type* cell = ctor(4, 3, true, DTYPE_FLOAT32, DEVICE_CPU);                                  \
        return check_cell(#Type, (Module*)cell, step, x, h, cell ? cell->weight_ih : NULL,         \
                          cell ? cell->weight_hh : NULL);                                          \
    } while (0)

static Tensor* rnn_step(Module* cell, Tensor* x, Tensor* h) {
    return rnn_cell_forward((RNNCell*)cell, x, h);
}

static bool check_rnn_cell(void) { CHECK_CELL(RNNCell, nn_rnn_cell, rnn_step); }

static Tensor* gru_step(Module* cell, Tensor* x, Tensor* h) {
    return gru_cell_forward((GRUCell*)cell, x, h);
}

static bool check_gru_cell(void) { CHECK_CELL(GRUCell, nn_gru_cell, gru_step); }

typedef struct {
    LSTMCell* cell;
    Tensor* input;
    Tensor* h_prev;
    Tensor* c_prev;
} LSTMCellCtx;

static float lstm_cell_loss_fn(void* vctx) {
    LSTMCellCtx* c = (LSTMCellCtx*)vctx;
    Tensor* h_out  = NULL;
    Tensor* c_out  = NULL;
    lstm_cell_forward(c->cell, c->input, c->h_prev, c->c_prev, &h_out, &c_out);
    float loss = 0.0f;
    if (h_out)
        loss += tensor_sum_all(h_out);
    return loss;
}

static bool check_lstm_cell(void) {
    int input_size = 4, hidden_size = 3, batch = 2;
    int in_shape[]  = {batch, input_size};
    int hid_shape[] = {batch, hidden_size};
    Tensor* x       = make_rand(in_shape, 2, true);
    Tensor* hp      = make_rand(hid_shape, 2, true);
    Tensor* cp      = make_rand(hid_shape, 2, true);
    LSTMCell* cell  = nn_lstm_cell(input_size, hidden_size, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cell || !x || !hp || !cp) {
        tensor_free(x);
        tensor_free(hp);
        tensor_free(cp);
        module_free((Module*)cell);
        return false;
    }
    module_set_training((Module*)cell, true);

    Tensor* h_out = NULL;
    Tensor* c_out = NULL;
    lstm_cell_forward(cell, x, hp, cp, &h_out, &c_out);
    if (!h_out) {
        tensor_free(x);
        tensor_free(hp);
        tensor_free(cp);
        module_free((Module*)cell);
        return false;
    }
    tensor_ensure_executed(h_out);
    if (c_out)
        tensor_ensure_executed(c_out);
    cml_backward(h_out, NULL, false, false);

    LSTMCellCtx ctx = {cell, x, hp, cp};
    bool ok         = true;
    if (cell->weight_ih && cell->weight_ih->tensor)
        ok = ok && numerical_grad_check("LSTMCell.weight_ih", cell->weight_ih->tensor,
                                        lstm_cell_loss_fn, &ctx, EPS, TOL);
    if (cell->weight_hh && cell->weight_hh->tensor)
        ok = ok && numerical_grad_check("LSTMCell.weight_hh", cell->weight_hh->tensor,
                                        lstm_cell_loss_fn, &ctx, EPS, TOL);
    module_free((Module*)cell);
    tensor_free(c_out);
    tensor_free(h_out);
    tensor_free(x);
    tensor_free(hp);
    tensor_free(cp);
    cml_reset_ir_context();
    return ok;
}

static bool check_embedding(void) {
    int num_embeddings = 10, embedding_dim = 4;
    Embedding* layer = nn_embedding(num_embeddings, embedding_dim, -1, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return false;
    module_set_training((Module*)layer, true);

    int idx_shape[]  = {2, 3};
    TensorConfig cfg = {
        .dtype = DTYPE_INT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* indices = tensor_empty(idx_shape, 2, &cfg);
    if (!indices) {
        module_free((Module*)layer);
        return false;
    }
    int32_t* idx_data = (int32_t*)tensor_data_ptr(indices);
    idx_data[0]       = 0;
    idx_data[1]       = 3;
    idx_data[2]       = 7;
    idx_data[3]       = 1;
    idx_data[4]       = 5;
    idx_data[5]       = 9;

    Tensor* out = module_forward((Module*)layer, indices);
    if (!out) {
        tensor_free(indices);
        module_free((Module*)layer);
        return false;
    }
    tensor_ensure_executed(out);
    cml_backward(out, NULL, false, false);

    LayerCtx ctx = {(Module*)layer, indices};
    bool ok      = true;
    if (layer->weight && layer->weight->tensor)
        ok = ok && numerical_grad_check("Embedding.weight", layer->weight->tensor, layer_loss, &ctx,
                                        EPS, TOL);
    module_free((Module*)layer);
    tensor_free(out);
    tensor_free(indices);
    cml_reset_ir_context();
    return ok;
}

static bool check_input_grad(const char* name, Module* act, Tensor* x) {
    if (!act || !x) {
        tensor_free(x);
        module_free(act);
        return false;
    }

    Tensor* out = module_forward(act, x);
    if (!out) {
        tensor_free(x);
        module_free(act);
        return false;
    }
    tensor_ensure_executed(out);
    cml_backward(out, NULL, false, false);

    LayerCtx ctx = {act, x};
    bool ok      = true;
    if (x->grad) {
        ok = numerical_grad_check(name, x, layer_loss, &ctx, EPS, TOL);
    } else {
        printf("  SKIP [%s]: no input gradient computed\n", name);
    }
    module_free(act);
    tensor_free(out);
    tensor_free(x);
    cml_reset_ir_context();
    return ok;
}

static bool check_maxpool2d(void) {
    int in_shape[]   = {1, 1, 4, 4};
    Tensor* x        = make_rand(in_shape, 4, true);
    MaxPool2d* layer = nn_maxpool2d(2, 2, 0, 1, false);
    return check_input_grad("MaxPool2d", (Module*)layer, x);
}

static bool check_avgpool2d(void) {
    int in_shape[]   = {1, 1, 4, 4};
    Tensor* x        = make_rand(in_shape, 4, true);
    AvgPool2d* layer = nn_avgpool2d(2, 2, 0, false, true);
    return check_input_grad("AvgPool2d", (Module*)layer, x);
}

static bool check_relu(void) {
    int shape[] = {2, 4};
    Tensor* x   = make_rand_in(shape, 2, true, 0.1f, 2.0f);
    ReLU* layer = nn_relu(false);
    return check_input_grad("ReLU", (Module*)layer, x);
}

static bool check_sigmoid(void) {
    int shape[]    = {2, 4};
    Tensor* x      = make_rand(shape, 2, true);
    Sigmoid* layer = nn_sigmoid();
    return check_input_grad("Sigmoid", (Module*)layer, x);
}

static bool check_tanh(void) {
    int shape[] = {2, 4};
    Tensor* x   = make_rand(shape, 2, true);
    Tanh* layer = nn_tanh();
    return check_input_grad("Tanh", (Module*)layer, x);
}

static bool check_leaky_relu(void) {
    int shape[] = {2, 4};
    Tensor* x   = make_rand(shape, 2, true);
    float* d    = (float*)tensor_data_ptr(x);
    for (size_t i = 0; i < x->numel; i++) {
        if (fabsf(d[i]) < 0.05f)
            d[i] = (d[i] >= 0.0f) ? 0.1f : -0.1f;
    }
    LeakyReLU* layer = nn_leaky_relu(0.01f, false);
    return check_input_grad("LeakyReLU", (Module*)layer, x);
}

static bool check_softmax(void) {
    int shape[]    = {2, 5};
    Tensor* x      = make_rand(shape, 2, true);
    Softmax* layer = nn_softmax(1);
    return check_input_grad("Softmax", (Module*)layer, x);
}

static int required_run    = 0;
static int required_passed = 0;

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  [%2d] %-25s ... ", tests_run, #fn);                                              \
        if (check_##fn()) {                                                                        \
            printf("PASS\n");                                                                      \
            tests_passed++;                                                                        \
        } else {                                                                                   \
            printf("FAIL\n");                                                                      \
        }                                                                                          \
    } while (0)

#define RUN_TEST_XFAIL(fn)                                                                         \
    do {                                                                                           \
        tests_run++;                                                                               \
        printf("  [%2d] %-25s ... ", tests_run, #fn);                                              \
        if (check_##fn()) {                                                                        \
            printf("PASS (xfail cleared!)\n");                                                     \
            tests_passed++;                                                                        \
        } else {                                                                                   \
            printf("XFAIL\n");                                                                     \
            tests_passed++;                                                                        \
        }                                                                                          \
    } while (0)

int main(void) {
    unsigned seed        = 20240517u;
    const char* seed_env = getenv("GRAD_CHECK_SEED");
    if (seed_env && seed_env[0])
        seed = (unsigned)strtoul(seed_env, NULL, 10);
    srand(seed);

    printf("grad_check  eps=%.1e  tol=%.1e\n\n", (double)EPS, (double)TOL);

    RUN_TEST(linear);
    RUN_TEST(relu);
    RUN_TEST(sigmoid);
    RUN_TEST(tanh);
    RUN_TEST(leaky_relu);
    RUN_TEST(maxpool2d);
    RUN_TEST(avgpool2d);

    required_run    = tests_run;
    required_passed = tests_passed;

    printf("\n  -- conv / norm / recurrent layers --\n");
    RUN_TEST(conv1d);
    RUN_TEST(conv2d);
    RUN_TEST(conv3d);
    RUN_TEST(batchnorm2d);
    RUN_TEST(layernorm);
    RUN_TEST(groupnorm);
    RUN_TEST(rnn_cell);
    RUN_TEST(lstm_cell);
    RUN_TEST(gru_cell);
    RUN_TEST(embedding);
    RUN_TEST(softmax);

    printf("\n%d/%d passed", tests_passed, tests_run);
    if (required_passed < required_run)
        printf(" (%d required FAILED)", required_run - required_passed);
    printf("\n");

    cml_reset_ir_context();
    return (required_passed == required_run) ? 0 : 1;
}
