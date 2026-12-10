#ifndef CML_NN_LAYERS_EMBEDDING_H
#define CML_NN_LAYERS_EMBEDDING_H

#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Embedding {
    Module base;
    int num_embeddings;
    int embedding_dim;
    int padding_idx;
    Parameter* weight;
} Embedding;

Embedding* nn_embedding(int num_embeddings, int embedding_dim, int padding_idx, DType dtype,
                        DeviceType device);

#ifdef __cplusplus
}
#endif

#endif
