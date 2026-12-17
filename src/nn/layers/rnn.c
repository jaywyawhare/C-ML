#include "nn/layers/rnn.h"
#include "nn/layers/dropout.h"
#include "nn/init.h"
#include "nn.h"
#include "tensor/tensor.h"
#include "autograd/forward_ops.h"
#include "ops/uops.h"
#include "core/logging.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include "alloc/cml_allocator.h"

typedef enum { RECURRENT_TANH, RECURRENT_LSTM, RECURRENT_GRU } RecurrentKind;

typedef struct {
    Parameter* weight_ih;
    Parameter* weight_hh;
    Parameter* bias_ih;
    Parameter* bias_hh;
} CellWeights;

typedef struct {
    RecurrentKind kind;
    int num_layers;
    int num_directions;
    bool batch_first;
    float dropout_p;
    bool training;
    const CellWeights* cells;
} RecurrentSpec;

#define CELL_WEIGHTS(c) ((CellWeights){(c)->weight_ih, (c)->weight_hh, (c)->bias_ih, (c)->bias_hh})

/**
 * Module-interface stub shared by the cells: the generic forward cannot carry recurrent state, so
 * it always returns NULL; call rnn_cell_forward/lstm_cell_forward/gru_cell_forward instead.
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* cell_module_forward(Module* module, Tensor* input) {
    (void)module;
    (void)input;
    return NULL;
}

/**
 * Lazy input projection input @ W_ih^T + b_ih over any leading dims.
 * @param w (const CellWeights*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* cell_input_projection(const CellWeights* w, Tensor* input) {
    return uop_linear(input, w->weight_ih->tensor, w->bias_ih ? w->bias_ih->tensor : NULL);
}

/**
 * Zero state [batch, hidden] matching ih's dtype and device.
 * @param ih (Tensor*)
 * @param hidden_size (int)
 * @return (Tensor*)
 */
static Tensor* cell_zero_state(Tensor* ih, int hidden_size) {
    int shape[]      = {ih->shape[0], hidden_size};
    TensorConfig cfg = {
        .dtype = ih->dtype, .device = ih->device, .has_dtype = true, .has_device = true};
    return tensor_zeros(shape, 2, &cfg);
}

/**
 * One recurrent step from a precomputed input projection ih [batch, gates*H]: updates *h (and *c
 * for LSTM) in place; a NULL state is treated as zeros. Returns -1 if any op fails.
 * @param kind (RecurrentKind)
 * @param w (const CellWeights*)
 * @param ih (Tensor*)
 * @param h (Tensor**)
 * @param c (Tensor**)
 * @return (int)
 */
static int recurrent_step(RecurrentKind kind, const CellWeights* w, Tensor* ih, Tensor** h,
                          Tensor** c) {
    if (!ih)
        return -1;
    int hs = w->weight_hh->tensor->shape[1];
    if (!*h)
        *h = cell_zero_state(ih, hs);
    if (kind == RECURRENT_LSTM && !*c)
        *c = cell_zero_state(ih, hs);
    Tensor* hh = uop_linear(*h, w->weight_hh->tensor, w->bias_hh ? w->bias_hh->tensor : NULL);
    if (!hh)
        return -1;

    if (kind == RECURRENT_TANH) {
        *h = uop_rnn_cell(ih, hh);
    } else if (kind == RECURRENT_GRU) {
        *h = uop_gru_cell(ih, hh, *h);
    } else {
        Tensor* packed = uop_lstm_cell(uop_add(ih, hh), *c);
        if (!packed)
            return -1;
        int batch = ih->shape[0];
        int s_h[] = {0, 0}, e_h[] = {batch, hs};
        int s_c[] = {0, hs}, e_c[] = {batch, 2 * hs};
        *h = uop_shrink(packed, s_h, e_h, 2);
        *c = uop_shrink(packed, s_c, e_c, 2);
        if (!*c)
            return -1;
    }
    return *h ? 0 : -1;
}

/**
 * torch.nn.RNNCell step: h' = tanh(input @ W_ih^T + hidden @ W_hh^T + b_ih + b_hh). A NULL hidden
 * is treated as zeros. Returns NULL on NULL cell/input.
 * @param cell (RNNCell*)
 * @param input (Tensor*)
 * @param hidden (Tensor*)
 * @return (Tensor*)
 */
Tensor* rnn_cell_forward(RNNCell* cell, Tensor* input, Tensor* hidden) {
    if (!cell || !input)
        return NULL;
    CellWeights w = CELL_WEIGHTS(cell);
    if (recurrent_step(RECURRENT_TANH, &w, cell_input_projection(&w, input), &hidden, NULL) != 0)
        return NULL;
    return hidden;
}

/**
 * Register a recurrent cell's weights (uniform in [-scale, scale]) and optional zero biases.
 * @param cell (Module*)
 * @param gates (int)
 * @param input_size (int)
 * @param hidden_size (int)
 * @param scale (float)
 * @param use_bias (bool)
 * @param cfg (TensorConfig*)
 * @param weight_ih (Parameter**)
 * @param weight_hh (Parameter**)
 * @param bias_ih (Parameter**)
 * @param bias_hh (Parameter**)
 * @return (void)
 */
static void add_cell_params(Module* cell, int gates, int input_size, int hidden_size, float scale,
                            bool use_bias, TensorConfig* cfg, Parameter** weight_ih,
                            Parameter** weight_hh, Parameter** bias_ih, Parameter** bias_hh) {
    int wih_shape[] = {gates, input_size};
    Tensor* wih     = tensor_empty(wih_shape, 2, cfg);
    nn_init_uniform(wih, -scale, scale);
    module_add_parameter(cell, wih, "weight_ih", true);
    *weight_ih = module_get_parameter(cell, "weight_ih");

    int whh_shape[] = {gates, hidden_size};
    Tensor* whh     = tensor_empty(whh_shape, 2, cfg);
    nn_init_uniform(whh, -scale, scale);
    module_add_parameter(cell, whh, "weight_hh", true);
    *weight_hh = module_get_parameter(cell, "weight_hh");

    if (!use_bias) {
        *bias_ih = NULL;
        *bias_hh = NULL;
        return;
    }

    int b_shape[] = {gates};
    module_add_parameter(cell, tensor_zeros(b_shape, 1, cfg), "bias_ih", true);
    *bias_ih = module_get_parameter(cell, "bias_ih");
    module_add_parameter(cell, tensor_zeros(b_shape, 1, cfg), "bias_hh", true);
    *bias_hh = module_get_parameter(cell, "bias_hh");
}

/**
 * Construct a torch.nn.RNNCell (single tanh gate). Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (RNNCell*)
 */
RNNCell* nn_rnn_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                     DeviceType device) {
    RNNCell* cell = cml_malloc(sizeof(RNNCell));
    if (!cell)
        return NULL;

    if (module_init((Module*)cell, "RNNCell", cell_module_forward, NULL) != 0) {
        cml_free(cell);
        return NULL;
    }

    cell->input_size  = input_size;
    cell->hidden_size = hidden_size;
    cell->use_bias    = use_bias;

    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    float scale      = 1.0f / sqrtf((float)hidden_size);

    add_cell_params((Module*)cell, hidden_size, input_size, hidden_size, scale, use_bias, &cfg,
                    &cell->weight_ih, &cell->weight_hh, &cell->bias_ih, &cell->bias_hh);

    return cell;
}

/**
 * torch.nn.LSTMCell step: compute the four gates, then c' = f*c_prev + i*g and h' = o*tanh(c'),
 * writing h'/c' to h_out/c_out (NULL on failure). NULL h_prev/c_prev are treated as zeros.
 * @param cell (LSTMCell*)
 * @param input (Tensor*)
 * @param h_prev (Tensor*)
 * @param c_prev (Tensor*)
 * @param h_out (Tensor**)
 * @param c_out (Tensor**)
 * @return (void)
 */
void lstm_cell_forward(LSTMCell* cell, Tensor* input, Tensor* h_prev, Tensor* c_prev,
                       Tensor** h_out, Tensor** c_out) {
    if (!cell || !input || !h_out || !c_out)
        return;
    CellWeights w = CELL_WEIGHTS(cell);
    if (recurrent_step(RECURRENT_LSTM, &w, cell_input_projection(&w, input), &h_prev, &c_prev) !=
        0) {
        *h_out = NULL;
        *c_out = NULL;
        return;
    }
    *h_out = h_prev;
    *c_out = c_prev;
}

/**
 * Construct a torch.nn.LSTMCell (4 stacked gates). Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (LSTMCell*)
 */
LSTMCell* nn_lstm_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                       DeviceType device) {
    LSTMCell* cell = cml_malloc(sizeof(LSTMCell));
    if (!cell)
        return NULL;

    if (module_init((Module*)cell, "LSTMCell", cell_module_forward, NULL) != 0) {
        cml_free(cell);
        return NULL;
    }

    cell->input_size  = input_size;
    cell->hidden_size = hidden_size;
    cell->use_bias    = use_bias;

    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int gs           = 4 * hidden_size;
    float scale      = 1.0f / sqrtf((float)hidden_size);

    add_cell_params((Module*)cell, gs, input_size, hidden_size, scale, use_bias, &cfg,
                    &cell->weight_ih, &cell->weight_hh, &cell->bias_ih, &cell->bias_hh);

    return cell;
}

/**
 * torch.nn.GRUCell step: reset/update/new gates giving h' = (1-z)*n + z*hidden. A NULL hidden is
 * treated as zeros. Returns NULL on NULL cell/input.
 * @param cell (GRUCell*)
 * @param input (Tensor*)
 * @param hidden (Tensor*)
 * @return (Tensor*)
 */
Tensor* gru_cell_forward(GRUCell* cell, Tensor* input, Tensor* hidden) {
    if (!cell || !input)
        return NULL;
    CellWeights w = CELL_WEIGHTS(cell);
    if (recurrent_step(RECURRENT_GRU, &w, cell_input_projection(&w, input), &hidden, NULL) != 0)
        return NULL;
    return hidden;
}

/**
 * Construct a torch.nn.GRUCell (3 stacked gates). Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (GRUCell*)
 */
GRUCell* nn_gru_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                     DeviceType device) {
    GRUCell* cell = cml_malloc(sizeof(GRUCell));
    if (!cell)
        return NULL;

    if (module_init((Module*)cell, "GRUCell", cell_module_forward, NULL) != 0) {
        cml_free(cell);
        return NULL;
    }

    cell->input_size  = input_size;
    cell->hidden_size = hidden_size;
    cell->use_bias    = use_bias;

    TensorConfig cfg = {.dtype = dtype, .device = device, .has_dtype = true, .has_device = true};
    int gs           = 3 * hidden_size;
    float scale      = 1.0f / sqrtf((float)hidden_size);

    add_cell_params((Module*)cell, gs, input_size, hidden_size, scale, use_bias, &cfg,
                    &cell->weight_ih, &cell->weight_hh, &cell->bias_ih, &cell->bias_hh);

    return cell;
}

/**
 * Adopt a cell into its RNN/LSTM/GRU, exposing its parameters as "layers.<layer>.<fwd|rev>.<name>".
 * @param parent (Module*)
 * @param cell (Module*)
 * @param layer (int)
 * @param dir (int)
 * @return (int)
 */
static int adopt_cell(Module* parent, Module* cell, int layer, int dir) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "layers.%d.%s", layer, dir == 0 ? "fwd" : "rev");
    return module_adopt(parent, cell, prefix);
}

/**
 * Lazy slice: [seq, batch, feat] -> [batch, feat] at time step t. NULL on op failure.
 * @param src (Tensor*)
 * @param t (int)
 * @return (Tensor*)
 */
static Tensor* slice_timestep(Tensor* src, int t) {
    int batch      = src->shape[1];
    int feat       = src->shape[2];
    int starts[]   = {t, 0, 0};
    int ends[]     = {t + 1, batch, feat};
    int steps[]    = {1, 1, 1};
    SliceParams sp = {.start = starts, .end = ends, .step = steps, .num_dims = 3};
    Tensor* sliced = uop_slice(src, &sp);
    if (!sliced)
        return NULL;
    int shape2[]     = {batch, feat};
    ReshapeParams rp = {.new_shape = shape2, .new_ndim = 2};
    return uop_reshape(sliced, &rp);
}

/**
 * Lazy transpose of dims 0 and 1 of a 3-D tensor (batch_first <-> seq_first).
 * @param src (Tensor*)
 * @return (Tensor*)
 */
static Tensor* transpose_01(Tensor* src) {
    int perm[]       = {1, 0, 2};
    PermuteParams pp = {.perm = perm, .num_dims = 3};
    return uop_permute(src, &pp);
}

/**
 * Run one direction of one layer: the input projection is one matmul over the whole sequence,
 * then the recurrence walks the steps (reversed when reverse). Returns the stacked [seq, batch, H]
 * outputs and writes the final states, or NULL on failure.
 * @param spec (const RecurrentSpec*)
 * @param w (const CellWeights*)
 * @param x (Tensor*) [seq, batch, feat]
 * @param reverse (bool)
 * @param steps (Tensor**) scratch of seq entries
 * @param h (Tensor**)
 * @param c (Tensor**)
 * @return (Tensor*)
 */
static Tensor* recurrent_direction(const RecurrentSpec* spec, const CellWeights* w, Tensor* x,
                                   bool reverse, Tensor** steps, Tensor** h, Tensor** c) {
    int seq_len    = x->shape[0];
    Tensor* ih_all = cell_input_projection(w, x);
    if (!ih_all)
        return NULL;
    for (int i = 0; i < seq_len; i++) {
        int t = reverse ? seq_len - 1 - i : i;
        if (recurrent_step(spec->kind, w, slice_timestep(ih_all, t), h, c) != 0)
            return NULL;
        steps[t] = *h;
    }
    return uop_stack(steps, seq_len, 0);
}

/**
 * Shared multi-layer, optionally bidirectional recurrence behind rnn/lstm/gru_forward. Writes the
 * sequence output and stacked final states; all outputs stay NULL on failure.
 * @param spec (const RecurrentSpec*)
 * @param input (Tensor*)
 * @param h_0 (Tensor*)
 * @param c_0 (Tensor*)
 * @param output (Tensor**)
 * @param h_n (Tensor**)
 * @param c_n (Tensor**)
 * @return (void)
 */
static void recurrent_forward(const RecurrentSpec* spec, Tensor* input, Tensor* h_0, Tensor* c_0,
                              Tensor** output, Tensor** h_n, Tensor** c_n) {
    *output = NULL;
    *h_n    = NULL;
    if (c_n)
        *c_n = NULL;
    if (input->ndim != 3) {
        LOG_ERROR("recurrent layer expects a 3D input, got %dD", input->ndim);
        return;
    }

    int nd         = spec->num_directions;
    int total_dirs = spec->num_layers * nd;
    Tensor* x      = spec->batch_first ? transpose_01(input) : input;
    if (!x)
        return;
    int seq_len = x->shape[0];

    Tensor** final_h = cml_calloc((size_t)total_dirs, sizeof(Tensor*));
    Tensor** final_c = c_n ? cml_calloc((size_t)total_dirs, sizeof(Tensor*)) : NULL;
    Tensor** steps   = cml_malloc((size_t)(seq_len > 0 ? seq_len : 1) * sizeof(Tensor*));
    if (!final_h || (c_n && !final_c) || !steps)
        goto done;

    Tensor* layer_input = x;
    for (int l = 0; l < spec->num_layers; l++) {
        Tensor* dir_out[2] = {NULL, NULL};
        for (int d = 0; d < nd; d++) {
            int idx   = l * nd + d;
            Tensor* h = h_0 ? slice_timestep(h_0, idx) : NULL;
            Tensor* c = c_0 ? slice_timestep(c_0, idx) : NULL;
            dir_out[d] =
                recurrent_direction(spec, &spec->cells[idx], layer_input, d == 1, steps, &h, &c);
            if (!dir_out[d])
                goto done;
            final_h[idx] = h;
            if (final_c)
                final_c[idx] = c;
        }
        Tensor* layer_output = dir_out[0];
        if (nd == 2) {
            Tensor* both[] = {dir_out[0], dir_out[1]};
            layer_output   = uop_cat(both, 2, 2);
        }
        layer_input = (l < spec->num_layers - 1)
                          ? nn_dropout_apply(layer_output, spec->dropout_p, spec->training)
                          : layer_output;
        if (!layer_input)
            goto done;
    }

    *h_n = uop_stack(final_h, total_dirs, 0);
    if (c_n)
        *c_n = uop_stack(final_c, total_dirs, 0);
    *output = spec->batch_first ? transpose_01(layer_input) : layer_input;

done:
    cml_free(final_h);
    cml_free(final_c);
    cml_free(steps);
}

/**
 * Module-interface forward: run rnn_forward with a zero initial state and return just the
 * sequence output (h_n is discarded, like torch's second return value).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* rnn_module_forward(Module* module, Tensor* input) {
    Tensor* output = NULL;
    Tensor* h_n    = NULL;
    rnn_forward((RNN*)module, input, NULL, &output, &h_n);
    return output;
}

/**
 * Free the RNN module and every per-layer/direction cell it owns.
 * @param module (Module*)
 * @return (void)
 */
static void rnn_free(Module* module) {
    RNN* rnn = (RNN*)module;
    if (rnn->cells) {
        int total = rnn->num_layers * rnn->num_directions;
        for (int i = 0; i < total; i++) {
            if (rnn->cells[i]) {
                module_free((Module*)rnn->cells[i]);
            }
        }
        cml_free(rnn->cells);
    }
    cml_free(rnn);
}

/**
 * Construct a multi-layer (optionally bidirectional) torch.nn.RNN, building one RNNCell per
 * layer/direction and registering their parameters. Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param num_layers (int)
 * @param bidirectional (bool)
 * @param batch_first (bool)
 * @param dropout (float)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (RNN*)
 */
RNN* nn_rnn(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
            float dropout, bool use_bias, DType dtype, DeviceType device) {
    RNN* rnn = cml_malloc(sizeof(RNN));
    if (!rnn)
        return NULL;

    if (module_init((Module*)rnn, "RNN", rnn_module_forward, rnn_free) != 0) {
        cml_free(rnn);
        return NULL;
    }

    rnn->input_size     = input_size;
    rnn->hidden_size    = hidden_size;
    rnn->num_layers     = num_layers;
    rnn->bidirectional  = bidirectional;
    rnn->batch_first    = batch_first;
    rnn->dropout_p      = dropout;
    rnn->use_bias       = use_bias;
    rnn->dtype          = dtype;
    rnn->device         = device;
    rnn->num_directions = bidirectional ? 2 : 1;

    int total  = num_layers * rnn->num_directions;
    rnn->cells = cml_calloc((size_t)total, sizeof(RNNCell*));
    if (!rnn->cells) {
        cml_free(rnn);
        return NULL;
    }

    for (int l = 0; l < num_layers; l++) {
        int cell_input = (l == 0) ? input_size : hidden_size * rnn->num_directions;
        for (int d = 0; d < rnn->num_directions; d++) {
            int idx         = l * rnn->num_directions + d;
            rnn->cells[idx] = nn_rnn_cell(cell_input, hidden_size, use_bias, dtype, device);
            if (!rnn->cells[idx] || adopt_cell((Module*)rnn, (Module*)rnn->cells[idx], l, d) != 0) {
                module_free((Module*)rnn);
                return NULL;
            }
        }
    }
    return rnn;
}

/**
 * Run the RNN over a sequence, writing per-step outputs and final hidden states (NULL on failure).
 * @param rnn (RNN*)
 * @param input (Tensor*)
 * @param h_0 (Tensor*)
 * @param output (Tensor**)
 * @param h_n (Tensor**)
 * @return (void)
 */
void rnn_forward(RNN* rnn, Tensor* input, Tensor* h_0, Tensor** output, Tensor** h_n) {
    if (!rnn || !input || !output || !h_n)
        return;
    int total      = rnn->num_layers * rnn->num_directions;
    CellWeights* w = cml_malloc((size_t)total * sizeof(CellWeights));
    if (!w) {
        *output = NULL;
        *h_n    = NULL;
        return;
    }
    for (int i = 0; i < total; i++)
        w[i] = CELL_WEIGHTS(rnn->cells[i]);
    RecurrentSpec spec = {RECURRENT_TANH,
                          rnn->num_layers,
                          rnn->num_directions,
                          rnn->batch_first,
                          rnn->dropout_p,
                          module_is_training((Module*)rnn),
                          w};
    recurrent_forward(&spec, input, h_0, NULL, output, h_n, NULL);
    cml_free(w);
}

/**
 * Module-interface forward: run lstm_forward with zero initial states and return just the
 * sequence output (h_n, c_n discarded).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* lstm_module_forward(Module* module, Tensor* input) {
    Tensor* output = NULL;
    Tensor* h_n    = NULL;
    Tensor* c_n    = NULL;
    lstm_forward((LSTM*)module, input, NULL, NULL, &output, &h_n, &c_n);
    return output;
}

/**
 * Free the LSTM module and every per-layer/direction cell it owns.
 * @param module (Module*)
 * @return (void)
 */
static void lstm_free(Module* module) {
    LSTM* lstm = (LSTM*)module;
    if (lstm->cells) {
        int total = lstm->num_layers * lstm->num_directions;
        for (int i = 0; i < total; i++) {
            if (lstm->cells[i]) {
                module_free((Module*)lstm->cells[i]);
            }
        }
        cml_free(lstm->cells);
    }
    cml_free(lstm);
}

/**
 * Construct a multi-layer (optionally bidirectional) torch.nn.LSTM, building one LSTMCell per
 * layer/direction and registering their parameters. Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param num_layers (int)
 * @param bidirectional (bool)
 * @param batch_first (bool)
 * @param dropout (float)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (LSTM*)
 */
LSTM* nn_lstm(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
              float dropout, bool use_bias, DType dtype, DeviceType device) {
    LSTM* lstm = cml_malloc(sizeof(LSTM));
    if (!lstm)
        return NULL;

    if (module_init((Module*)lstm, "LSTM", lstm_module_forward, lstm_free) != 0) {
        cml_free(lstm);
        return NULL;
    }

    lstm->input_size     = input_size;
    lstm->hidden_size    = hidden_size;
    lstm->num_layers     = num_layers;
    lstm->bidirectional  = bidirectional;
    lstm->batch_first    = batch_first;
    lstm->dropout_p      = dropout;
    lstm->use_bias       = use_bias;
    lstm->dtype          = dtype;
    lstm->device         = device;
    lstm->num_directions = bidirectional ? 2 : 1;

    int total   = num_layers * lstm->num_directions;
    lstm->cells = cml_calloc((size_t)total, sizeof(LSTMCell*));
    if (!lstm->cells) {
        cml_free(lstm);
        return NULL;
    }

    for (int l = 0; l < num_layers; l++) {
        int cell_input = (l == 0) ? input_size : hidden_size * lstm->num_directions;
        for (int d = 0; d < lstm->num_directions; d++) {
            int idx          = l * lstm->num_directions + d;
            lstm->cells[idx] = nn_lstm_cell(cell_input, hidden_size, use_bias, dtype, device);
            if (!lstm->cells[idx] ||
                adopt_cell((Module*)lstm, (Module*)lstm->cells[idx], l, d) != 0) {
                module_free((Module*)lstm);
                return NULL;
            }
        }
    }
    return lstm;
}

/**
 * Run the LSTM over a sequence, writing per-step outputs and final (h, c) states (NULL on failure).
 * @param lstm (LSTM*)
 * @param input (Tensor*)
 * @param h_0 (Tensor*)
 * @param c_0 (Tensor*)
 * @param output (Tensor**)
 * @param h_n (Tensor**)
 * @param c_n (Tensor**)
 * @return (void)
 */
void lstm_forward(LSTM* lstm, Tensor* input, Tensor* h_0, Tensor* c_0, Tensor** output,
                  Tensor** h_n, Tensor** c_n) {
    if (!lstm || !input || !output || !h_n || !c_n)
        return;
    int total      = lstm->num_layers * lstm->num_directions;
    CellWeights* w = cml_malloc((size_t)total * sizeof(CellWeights));
    if (!w) {
        *output = NULL;
        *h_n    = NULL;
        *c_n    = NULL;
        return;
    }
    for (int i = 0; i < total; i++)
        w[i] = CELL_WEIGHTS(lstm->cells[i]);
    RecurrentSpec spec = {RECURRENT_LSTM,
                          lstm->num_layers,
                          lstm->num_directions,
                          lstm->batch_first,
                          lstm->dropout_p,
                          module_is_training((Module*)lstm),
                          w};
    recurrent_forward(&spec, input, h_0, c_0, output, h_n, c_n);
    cml_free(w);
}

/**
 * Module-interface forward: run gru_forward with a zero initial state and return just the
 * sequence output (h_n discarded).
 * @param module (Module*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
static Tensor* gru_module_forward(Module* module, Tensor* input) {
    Tensor* output = NULL;
    Tensor* h_n    = NULL;
    gru_forward((GRU*)module, input, NULL, &output, &h_n);
    return output;
}

/**
 * Free the GRU module and every per-layer/direction cell it owns.
 * @param module (Module*)
 * @return (void)
 */
static void gru_free(Module* module) {
    GRU* gru = (GRU*)module;
    if (gru->cells) {
        int total = gru->num_layers * gru->num_directions;
        for (int i = 0; i < total; i++) {
            if (gru->cells[i]) {
                module_free((Module*)gru->cells[i]);
            }
        }
        cml_free(gru->cells);
    }
    cml_free(gru);
}

/**
 * Construct a multi-layer (optionally bidirectional) torch.nn.GRU, building one GRUCell per
 * layer/direction and registering their parameters. Returns NULL on failure.
 * @param input_size (int)
 * @param hidden_size (int)
 * @param num_layers (int)
 * @param bidirectional (bool)
 * @param batch_first (bool)
 * @param dropout (float)
 * @param use_bias (bool)
 * @param dtype (DType)
 * @param device (DeviceType)
 * @return (GRU*)
 */
GRU* nn_gru(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
            float dropout, bool use_bias, DType dtype, DeviceType device) {
    GRU* gru = cml_malloc(sizeof(GRU));
    if (!gru)
        return NULL;

    if (module_init((Module*)gru, "GRU", gru_module_forward, gru_free) != 0) {
        cml_free(gru);
        return NULL;
    }

    gru->input_size     = input_size;
    gru->hidden_size    = hidden_size;
    gru->num_layers     = num_layers;
    gru->bidirectional  = bidirectional;
    gru->batch_first    = batch_first;
    gru->dropout_p      = dropout;
    gru->use_bias       = use_bias;
    gru->dtype          = dtype;
    gru->device         = device;
    gru->num_directions = bidirectional ? 2 : 1;

    int total  = num_layers * gru->num_directions;
    gru->cells = cml_calloc((size_t)total, sizeof(GRUCell*));
    if (!gru->cells) {
        cml_free(gru);
        return NULL;
    }

    for (int l = 0; l < num_layers; l++) {
        int cell_input = (l == 0) ? input_size : hidden_size * gru->num_directions;
        for (int d = 0; d < gru->num_directions; d++) {
            int idx         = l * gru->num_directions + d;
            gru->cells[idx] = nn_gru_cell(cell_input, hidden_size, use_bias, dtype, device);
            if (!gru->cells[idx] || adopt_cell((Module*)gru, (Module*)gru->cells[idx], l, d) != 0) {
                module_free((Module*)gru);
                return NULL;
            }
        }
    }
    return gru;
}

/**
 * Run the GRU over a sequence, writing per-step outputs and final hidden states (NULL on failure).
 * @param gru (GRU*)
 * @param input (Tensor*)
 * @param h_0 (Tensor*)
 * @param output (Tensor**)
 * @param h_n (Tensor**)
 * @return (void)
 */
void gru_forward(GRU* gru, Tensor* input, Tensor* h_0, Tensor** output, Tensor** h_n) {
    if (!gru || !input || !output || !h_n)
        return;
    int total      = gru->num_layers * gru->num_directions;
    CellWeights* w = cml_malloc((size_t)total * sizeof(CellWeights));
    if (!w) {
        *output = NULL;
        *h_n    = NULL;
        return;
    }
    for (int i = 0; i < total; i++)
        w[i] = CELL_WEIGHTS(gru->cells[i]);
    RecurrentSpec spec = {RECURRENT_GRU,
                          gru->num_layers,
                          gru->num_directions,
                          gru->batch_first,
                          gru->dropout_p,
                          module_is_training((Module*)gru),
                          w};
    recurrent_forward(&spec, input, h_0, NULL, output, h_n, NULL);
    cml_free(w);
}
