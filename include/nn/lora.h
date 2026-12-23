#ifndef CML_NN_LORA_H
#define CML_NN_LORA_H

#include <stdbool.h>
#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLLoRALinear {
    int in_features;
    int out_features;
    int rank;
    float alpha;
    float scaling;
    Tensor* base_weight;
    Tensor* lora_A;
    Tensor* lora_B;
    Tensor* frozen_base;
    bool merged;
} CMLLoRALinear;

typedef struct CMLLoRAAdapter {
    char name[64];
    int rank;
    float alpha;
    float scaling;
    int num_layers;
    struct CMLLoRALinear** layers;
    bool merged;
} CMLLoRAAdapter;

/**
 * Create a LoRA layer around a weight, with Xavier lora_A and zero lora_B.
 * @param base_weight (Tensor*) - [out_features, in_features]; not owned, must outlive the layer
 * @param rank (int)
 * @param alpha (float)
 * @return (CMLLoRALinear*)
 */
CMLLoRALinear* cml_lora_linear_create(Tensor* base_weight, int rank, float alpha);

/**
 * Frees lora_A, lora_B, frozen_base. Does NOT free base_weight.
 * @param lora (CMLLoRALinear*)
 * @return (void)
 */
void cml_lora_linear_free(CMLLoRALinear* lora);

Tensor* cml_lora_linear_forward(CMLLoRALinear* lora, Tensor* input);

/**
 * Lazy, differentiable LoRA update scaling * ((x @ A^T) @ B^T) for 2D x [batch, in_features].
 */
Tensor* cml_lora_delta(Tensor* input, Tensor* lora_A, Tensor* lora_B, float scaling);

/**
 * Merge the adapter into base_weight in place (W += scaling * B @ A), keeping a copy for unmerge.
 * @param lora (CMLLoRALinear*)
 * @return (int) - 0 on success, -1 on error or when already merged
 */
int cml_lora_linear_merge(CMLLoRALinear* lora);

int cml_lora_linear_unmerge(CMLLoRALinear* lora);

CMLLoRAAdapter* cml_lora_adapter_create(const char* name, int rank, float alpha);

void cml_lora_adapter_free(CMLLoRAAdapter* adapter);

/**
 * The adapter takes ownership of the layer.
 * @param adapter (CMLLoRAAdapter*)
 * @param layer (CMLLoRALinear*)
 * @return (int)
 */
int cml_lora_adapter_add_layer(CMLLoRAAdapter* adapter, CMLLoRALinear* layer);

int cml_lora_adapter_merge_all(CMLLoRAAdapter* adapter);

int cml_lora_adapter_unmerge_all(CMLLoRAAdapter* adapter);

#ifdef __cplusplus
}
#endif

#endif
