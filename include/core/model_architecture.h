#ifndef CML_MODEL_ARCHITECTURE_H
#define CML_MODEL_ARCHITECTURE_H

#include "nn.h"
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* type;
    int layer_index;
    int in_features;
    int out_features;
    int in_channels;
    int out_channels;
    int kernel_size;
    int stride;
    int padding;
    bool has_bias;
    int num_params;
    char* details;
} LayerInfo;

typedef struct {
    LayerInfo* layers;
    size_t num_layers;
    size_t capacity;
    int total_params;
    int trainable_params;
} ModelArchitecture;

ModelArchitecture* model_architecture_create(void);
int model_architecture_extract(Module* module, ModelArchitecture* arch);
int model_architecture_export_json(const ModelArchitecture* arch, const char* path);
void model_architecture_free(ModelArchitecture* arch);

#ifdef __cplusplus
}
#endif

#endif
