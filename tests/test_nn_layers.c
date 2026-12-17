#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>

#include "cml.h"
#include "test_harness.h"

static int test_linear(void) {
    Linear* layer = cml_nn_linear(4, 8, DTYPE_FLOAT32, DEVICE_CPU, true);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    int ok    = (m->num_parameters == 2);
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return ok;
}

static int test_relu(void) {
    ReLU* layer = cml_nn_relu(false);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    int ok    = (m->num_parameters == 0);
    module_free(m);
    return ok;
}

static int test_sigmoid(void) {
    Sigmoid* layer = cml_nn_sigmoid();
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_tanh_layer(void) {
    Tanh* layer = cml_nn_tanh();
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_leaky_relu(void) {
    LeakyReLU* layer = cml_nn_leaky_relu(0.01f, false);
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_dropout(void) {
    Dropout* layer = cml_nn_dropout(0.5f, false);
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_conv2d(void) {
    Conv2d* layer = cml_nn_conv2d(3, 16, 3, 1, 1, 1, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_conv1d(void) {
    Conv1d* layer = cml_nn_conv1d(3, 16, 3, 1, 1, 1, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_conv3d(void) {
    Conv3d* layer = cml_nn_conv3d(3, 16, 3, 1, 1, 1, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_batchnorm2d(void) {
    BatchNorm2d* layer = cml_nn_batchnorm2d(16, 1e-5f, 0.1f, true, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

/**
 * Running statistics are module state: a graph reset between training steps used to free
 * them, and the next forward read the freed tensors.
 * @return (int)
 */
static int test_batchnorm2d_trains_across_resets(void) {
    BatchNorm2d* bn = cml_nn_batchnorm2d(3, 1e-5f, 0.1f, true, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!bn)
        return 0;
    Module* m = (Module*)bn;
    module_set_training(m, true);
    Optimizer* opt = cml_optim_sgd_for_model(m, 0.01f, 0.0f, 0.0f);
    float x[96], y[96];
    for (int i = 0; i < 96; i++) {
        x[i] = sinf((float)i * 0.3f);
        y[i] = cosf((float)i * 0.2f);
    }
    int shape[] = {2, 3, 4, 4};
    float first = 0.0f, last = 0.0f;
    for (int step = 0; step < 3; step++) {
        Tensor* xt   = cml_tensor(x, shape, 4, NULL);
        Tensor* yt   = cml_tensor(y, shape, 4, NULL);
        Tensor* out  = cml_nn_module_forward(m, xt);
        Tensor* loss = cml_nn_mse_loss(out, yt);
        cml_optim_zero_grad(opt);
        cml_backward(loss, NULL, false, false);
        cml_optim_step(opt);
        last = tensor_get_float(loss, 0);
        if (step == 0)
            first = last;
        tensor_free(out);
        tensor_free(yt);
        tensor_free(xt);
        cml_autograd_step_end(loss);
        tensor_free(loss);
    }
    int ok = isfinite(last) && last < first && tensor_get_float(bn->running_mean, 0) != 0.0f;
    optimizer_free(opt);
    module_free(m);
    return ok;
}

static int test_layernorm(void) {
    LayerNorm* layer = cml_nn_layernorm(64, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_groupnorm(void) {
    GroupNorm* layer = cml_nn_groupnorm(4, 16, 1e-5f, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_maxpool2d(void) {
    MaxPool2d* layer = cml_nn_maxpool2d(2, 2, 0, 1, false);
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_avgpool2d(void) {
    AvgPool2d* layer = cml_nn_avgpool2d(2, 2, 0, false, true);
    if (!layer)
        return 0;
    module_free((Module*)layer);
    return 1;
}

static int test_embedding(void) {
    Embedding* layer = cml_nn_embedding(1000, 64, -1, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

/**
 * Like torch.nn.Embedding, the padding_idx row is returned as stored (here a loaded nonzero row)
 * but receives no gradient.
 * @return (int)
 */
static int test_embedding_padding_row(void) {
    Embedding* layer = nn_embedding(4, 3, 0, DTYPE_FLOAT32, DEVICE_CPU);
    float* w         = layer ? (float*)tensor_data_ptr(layer->weight->tensor) : NULL;
    if (!w)
        return 0;
    for (int i = 0; i < 12; i++)
        w[i] = (float)(i + 1);
    module_set_training((Module*)layer, true);
    float idx[3]     = {0.0f, 2.0f, 0.0f};
    int shape[1]     = {3};
    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* ids         = tensor_from_data(idx, shape, 1, &cfg);
    Tensor* out         = ids ? module_forward((Module*)layer, ids) : NULL;
    int ok              = out && tensor_ensure_executed(out) == 0;
    const float want[9] = {1, 2, 3, 7, 8, 9, 1, 2, 3};
    const float* o      = ok ? (const float*)tensor_data_ptr(out) : NULL;
    for (int i = 0; o && i < 9; i++)
        ok = ok && o[i] == want[i];
    if (ok) {
        cml_backward(out, NULL, false, false);
        Tensor* g       = layer->weight->tensor->grad;
        const float* gd = g ? (const float*)tensor_data_ptr(g) : NULL;
        ok              = gd != NULL;
        for (int i = 0; gd && i < 12; i++)
            ok = ok && gd[i] == (i >= 6 && i < 9 ? 1.0f : 0.0f);
    }
    tensor_free(ids);
    module_free((Module*)layer);
    cml_reset_ir_context();
    return ok;
}

static int test_rnn_cell(void) {
    RNNCell* cell = cml_nn_rnn_cell(32, 64, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cell)
        return 0;
    Module* m = (Module*)cell;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_lstm_cell(void) {
    LSTMCell* cell = cml_nn_lstm_cell(32, 64, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cell)
        return 0;
    Module* m = (Module*)cell;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_gru_cell(void) {
    GRUCell* cell = cml_nn_gru_cell(32, 64, true, DTYPE_FLOAT32, DEVICE_CPU);
    if (!cell)
        return 0;
    Module* m = (Module*)cell;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_multihead_attention(void) {
    MultiHeadAttention* mha = cml_nn_multihead_attention(64, 8, 0.1f, DTYPE_FLOAT32, DEVICE_CPU);
    if (!mha)
        return 0;
    Module* m = (Module*)mha;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_transformer_encoder_layer(void) {
    TransformerEncoderLayer* layer =
        cml_nn_transformer_encoder_layer(64, 8, 256, 0.1f, DTYPE_FLOAT32, DEVICE_CPU);
    if (!layer)
        return 0;
    Module* m = (Module*)layer;
    printf("(params=%d) ", m->num_parameters);
    module_free(m);
    return 1;
}

static int test_module_list(void) {
    ModuleList* list = cml_nn_module_list();
    if (!list)
        return 0;
    int ret = module_list_append(list, (Module*)cml_nn_relu(false));
    if (ret != 0)
        return 0;
    ret = module_list_append(list, (Module*)cml_nn_sigmoid());
    if (ret != 0)
        return 0;
    int len = module_list_length(list);
    printf("(len=%d) ", len);
    module_free((Module*)list);
    return (len == 2);
}

static int test_module_dict(void) {
    ModuleDict* dict = cml_nn_module_dict();
    if (!dict)
        return 0;
    int ret = module_dict_add(dict, "relu", (Module*)cml_nn_relu(false));
    if (ret != 0)
        return 0;
    Module* got = module_dict_get(dict, "relu");
    printf("(found=%s) ", got ? "yes" : "no");
    module_free((Module*)dict);
    return (got != NULL);
}

static int test_sequential_forward(void) {
    Sequential* seq = cml_nn_sequential();
    if (!seq)
        return 0;
    sequential_add(seq, (Module*)cml_nn_linear(4, 8, DTYPE_FLOAT32, DEVICE_CPU, true));
    sequential_add(seq, (Module*)cml_nn_relu(false));
    sequential_add(seq, (Module*)cml_nn_linear(8, 2, DTYPE_FLOAT32, DEVICE_CPU, true));

    Tensor* input = cml_ones_2d(1, 4);
    if (!input) {
        module_free((Module*)seq);
        return 0;
    }

    Tensor* output = module_forward((Module*)seq, input);
    if (!output) {
        tensor_free(input);
        module_free((Module*)seq);
        return 0;
    }

    int ok = (output->ndim == 2 && output->shape[0] == 1 && output->shape[1] == 2);
    printf("(out_shape=[%d,%d]) ", output->shape[0], output->shape[1]);

    tensor_free(input);
    tensor_free(output);
    module_free((Module*)seq);
    return ok;
}

int main(void) {
    cml_init();

    printf("\nNeural Network Layers Unit Tests\n\n");

    printf("Core Layers:\n");
    TEST(linear);
    TEST(sequential_forward);

    printf("\nActivations:\n");
    TEST(relu);
    TEST(sigmoid);
    TEST(tanh_layer);
    TEST(leaky_relu);

    printf("\nRegularization:\n");
    TEST(dropout);

    printf("\nConvolution:\n");
    TEST(conv2d);
    TEST(conv1d);
    TEST(conv3d);

    printf("\nNormalization:\n");
    TEST(batchnorm2d);
    TEST(batchnorm2d_trains_across_resets);
    TEST(layernorm);
    TEST(groupnorm);

    printf("\nPooling:\n");
    TEST(maxpool2d);
    TEST(avgpool2d);

    printf("\nEmbedding:\n");
    TEST(embedding);
    TEST(embedding_padding_row);

    printf("\nRNN Cells:\n");
    TEST(rnn_cell);
    TEST(lstm_cell);
    TEST(gru_cell);

    printf("\nTransformer:\n");
    TEST(multihead_attention);
    TEST(transformer_encoder_layer);

    printf("\nContainers:\n");
    TEST(module_list);
    TEST(module_dict);

    printf("\n");
    printf("Results: %d/%d tests passed\n", tests_passed, tests_run);
    printf("\n");

    return (tests_passed == tests_run) ? 0 : 1;
}
