#ifndef CML_NN_QLORA_H
#define CML_NN_QLORA_H

#include <stdbool.h>
#include <stddef.h>
#include "tensor/tensor.h"
#include "core/quantization.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLNF4Tensor {
    Tensor* packed_data;
    float* scales;
    int num_scales;
    int block_size;
    size_t original_numel;
    int* original_shape;
    int original_ndim;
} CMLNF4Tensor;

typedef struct CMLQLoRALinear {
    int in_features;
    int out_features;
    int rank;
    float alpha;
    float scaling;

    CMLNF4Tensor* base_weight_nf4;
    Tensor* lora_A;
    Tensor* lora_B;

    bool enable_double_quant;
} CMLQLoRALinear;

CMLNF4Tensor* cml_nf4_tensor_create(Tensor* float_tensor, int block_size);

void cml_nf4_tensor_free(CMLNF4Tensor* nf4);

Tensor* cml_nf4_tensor_dequantize(const CMLNF4Tensor* nf4);

/**
 * Quantizes base_weight to NF4, initializes lora_A (Xavier) and lora_B (zeros).
 * @param base_weight (Tensor*)
 * @param rank (int)
 * @param alpha (float)
 * @param block_size (int)
 * @return (CMLQLoRALinear*)
 */
CMLQLoRALinear* cml_qlora_linear_create(Tensor* base_weight, int rank, float alpha, int block_size);

void cml_qlora_linear_free(CMLQLoRALinear* qlora);

/**
 * output = input @ dequant(W_nf4)^T + scaling * input @ A^T @ B^T
 * Base weight is dequantized to a temporary for the matmul, then freed.
 * @param qlora (CMLQLoRALinear*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_qlora_linear_forward(CMLQLoRALinear* qlora, Tensor* input);

size_t cml_qlora_memory_usage(const CMLQLoRALinear* qlora);

size_t cml_qlora_full_memory_usage(int in_features, int out_features);

#ifdef __cplusplus
}
#endif

#endif
