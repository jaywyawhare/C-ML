#ifndef CML_NN_LAYERS_SEQUENTIAL_H
#define CML_NN_LAYERS_SEQUENTIAL_H

#include "nn.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Sequential {
    Module base;
    Module** modules;
    int num_modules;
    int capacity;
} Sequential;

Sequential* nn_sequential(void);

int sequential_add(Sequential* seq, Module* module);

Module* sequential_get(Sequential* seq, int index);

int sequential_get_length(Sequential* seq);

Sequential* sequential_add_chain(Sequential* seq, Module* module);

Sequential* nn_sequentialv(int num_layers, ...);

#ifdef __cplusplus
}
#endif

#endif
