#ifndef CML_NN_LAYERS_RNN_H
#define CML_NN_LAYERS_RNN_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RNNCell {
    Module base;
    int input_size;
    int hidden_size;
    bool use_bias;
    Parameter* weight_ih;
    Parameter* weight_hh;
    Parameter* bias_ih;
    Parameter* bias_hh;
} RNNCell;

RNNCell* nn_rnn_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                     DeviceType device);
Tensor* rnn_cell_forward(RNNCell* cell, Tensor* input, Tensor* hidden);

typedef struct LSTMCell {
    Module base;
    int input_size;
    int hidden_size;
    bool use_bias;
    Parameter* weight_ih;
    Parameter* weight_hh;
    Parameter* bias_ih;
    Parameter* bias_hh;
} LSTMCell;

LSTMCell* nn_lstm_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                       DeviceType device);
void lstm_cell_forward(LSTMCell* cell, Tensor* input, Tensor* h_prev, Tensor* c_prev,
                       Tensor** h_out, Tensor** c_out);

typedef struct GRUCell {
    Module base;
    int input_size;
    int hidden_size;
    bool use_bias;
    Parameter* weight_ih;
    Parameter* weight_hh;
    Parameter* bias_ih;
    Parameter* bias_hh;
} GRUCell;

GRUCell* nn_gru_cell(int input_size, int hidden_size, bool use_bias, DType dtype,
                     DeviceType device);
Tensor* gru_cell_forward(GRUCell* cell, Tensor* input, Tensor* hidden);

typedef struct RNN {
    Module base;
    int input_size;
    int hidden_size;
    int num_layers;
    bool bidirectional;
    bool batch_first;
    float dropout_p;
    bool use_bias;
    DType dtype;
    DeviceType device;
    RNNCell** cells;
    int num_directions;
} RNN;

RNN* nn_rnn(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
            float dropout, bool use_bias, DType dtype, DeviceType device);
void rnn_forward(RNN* rnn, Tensor* input, Tensor* h_0, Tensor** output, Tensor** h_n);

typedef struct LSTM {
    Module base;
    int input_size;
    int hidden_size;
    int num_layers;
    bool bidirectional;
    bool batch_first;
    float dropout_p;
    bool use_bias;
    DType dtype;
    DeviceType device;
    LSTMCell** cells;
    int num_directions;
} LSTM;

LSTM* nn_lstm(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
              float dropout, bool use_bias, DType dtype, DeviceType device);
void lstm_forward(LSTM* lstm, Tensor* input, Tensor* h_0, Tensor* c_0, Tensor** output,
                  Tensor** h_n, Tensor** c_n);

typedef struct GRU {
    Module base;
    int input_size;
    int hidden_size;
    int num_layers;
    bool bidirectional;
    bool batch_first;
    float dropout_p;
    bool use_bias;
    DType dtype;
    DeviceType device;
    GRUCell** cells;
    int num_directions;
} GRU;

GRU* nn_gru(int input_size, int hidden_size, int num_layers, bool bidirectional, bool batch_first,
            float dropout, bool use_bias, DType dtype, DeviceType device);
void gru_forward(GRU* gru, Tensor* input, Tensor* h_0, Tensor** output, Tensor** h_n);

#ifdef __cplusplus
}
#endif

#endif
