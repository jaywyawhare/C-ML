#include "nn/qlora.h"
#include "nn/lora.h"
#include "autograd/autograd.h"
#include "ops/uops.h"
#include "core/threefry.h"
#include "core/logging.h"
#include "core/quantization.h"
#include "tensor/tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alloc/cml_allocator.h"

/**
 * Quantize a float tensor to blockwise NF4, retaining per-block scales and the
 * original shape so it can be dequantized later. `block_size` sets the scale granularity.
 * @param float_tensor (Tensor*)
 * @param block_size (int)
 * @return (CMLNF4Tensor*)
 */
CMLNF4Tensor* cml_nf4_tensor_create(Tensor* float_tensor, int block_size) {
    if (!float_tensor) {
        LOG_ERROR("cml_nf4_tensor_create: NULL tensor");
        return NULL;
    }
    if (block_size <= 0) {
        LOG_ERROR("cml_nf4_tensor_create: block_size must be positive, got %d", block_size);
        return NULL;
    }

    tensor_ensure_executed(float_tensor);
    if (!float_tensor->data) {
        LOG_ERROR("cml_nf4_tensor_create: tensor has no data");
        return NULL;
    }

    CMLNF4Tensor* nf4 = (CMLNF4Tensor*)cml_calloc(1, sizeof(CMLNF4Tensor));
    if (!nf4) {
        LOG_ERROR("cml_nf4_tensor_create: failed to allocate CMLNF4Tensor");
        return NULL;
    }

    nf4->block_size     = block_size;
    nf4->original_numel = float_tensor->numel;
    nf4->original_ndim  = float_tensor->ndim;

    nf4->original_shape = (int*)cml_malloc((size_t)float_tensor->ndim * sizeof(int));
    if (!nf4->original_shape) {
        LOG_ERROR("cml_nf4_tensor_create: failed to allocate shape copy");
        cml_free(nf4);
        return NULL;
    }
    memcpy(nf4->original_shape, float_tensor->shape, (size_t)float_tensor->ndim * sizeof(int));

    float* scales  = NULL;
    int num_scales = 0;
    Tensor* packed = cml_quantize_nf4(float_tensor, block_size, &scales, &num_scales);
    if (!packed) {
        LOG_ERROR("cml_nf4_tensor_create: NF4 quantization failed");
        cml_free(nf4->original_shape);
        cml_free(nf4);
        return NULL;
    }

    nf4->packed_data = packed;
    nf4->scales      = scales;
    nf4->num_scales  = num_scales;

    return nf4;
}

/**
 * Free the packed NF4 data, scales and shape copy.
 * @param nf4 (CMLNF4Tensor*)
 * @return (void)
 */
void cml_nf4_tensor_free(CMLNF4Tensor* nf4) {
    if (!nf4)
        return;

    if (nf4->packed_data) {
        tensor_free(nf4->packed_data);
        nf4->packed_data = NULL;
    }
    if (nf4->scales) {
        cml_free(nf4->scales);
        nf4->scales = NULL;
    }
    if (nf4->original_shape) {
        cml_free(nf4->original_shape);
        nf4->original_shape = NULL;
    }
    cml_free(nf4);
}

/**
 * Reconstruct a float32 tensor from NF4, restored to the original shape.
 * @param nf4 (const CMLNF4Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_nf4_tensor_dequantize(const CMLNF4Tensor* nf4) {
    if (!nf4) {
        LOG_ERROR("cml_nf4_tensor_dequantize: NULL NF4 tensor");
        return NULL;
    }
    if (!nf4->packed_data || !nf4->scales) {
        LOG_ERROR("cml_nf4_tensor_dequantize: incomplete NF4 tensor");
        return NULL;
    }

    Tensor* flat = cml_dequantize_nf4(nf4->packed_data, nf4->scales, nf4->num_scales,
                                      nf4->block_size, nf4->original_numel);
    if (!flat) {
        LOG_ERROR("cml_nf4_tensor_dequantize: dequantization failed");
        return NULL;
    }

    if (nf4->original_ndim != 1 || nf4->original_shape[0] != (int)nf4->original_numel) {
        tensor_ensure_executed(flat);
        float* fdata = (float*)tensor_data_ptr(flat);
        if (!fdata) {
            tensor_free(flat);
            return NULL;
        }

        int* shape_copy = (int*)cml_malloc((size_t)nf4->original_ndim * sizeof(int));
        if (!shape_copy) {
            tensor_free(flat);
            return NULL;
        }
        memcpy(shape_copy, nf4->original_shape, (size_t)nf4->original_ndim * sizeof(int));

        TensorConfig config = {
            .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
        Tensor* reshaped = tensor_from_data(fdata, shape_copy, nf4->original_ndim, &config);
        cml_free(shape_copy);
        tensor_free(flat);

        if (!reshaped) {
            LOG_ERROR("cml_nf4_tensor_dequantize: reshape failed");
            return NULL;
        }
        return reshaped;
    }

    return flat;
}

/**
 * QLoRA layer: quantize `base_weight` to NF4 and add a trainable rank-`r` LoRA
 * adapter (A Gaussian-init, B zero) on top of the frozen quantized base.
 * @param base_weight (Tensor*)
 * @param rank (int)
 * @param alpha (float)
 * @param block_size (int)
 * @return (CMLQLoRALinear*)
 */
CMLQLoRALinear* cml_qlora_linear_create(Tensor* base_weight, int rank, float alpha,
                                        int block_size) {
    if (!base_weight) {
        LOG_ERROR("cml_qlora_linear_create: base_weight is NULL");
        return NULL;
    }
    if (base_weight->ndim != 2) {
        LOG_ERROR("cml_qlora_linear_create: base_weight must be 2D [out_features, in_features], "
                  "got ndim=%d",
                  base_weight->ndim);
        return NULL;
    }
    if (rank <= 0) {
        LOG_ERROR("cml_qlora_linear_create: rank must be positive, got %d", rank);
        return NULL;
    }
    if (block_size <= 0) {
        LOG_ERROR("cml_qlora_linear_create: block_size must be positive, got %d", block_size);
        return NULL;
    }

    int out_features = base_weight->shape[0];
    int in_features  = base_weight->shape[1];

    CMLQLoRALinear* qlora = (CMLQLoRALinear*)cml_calloc(1, sizeof(CMLQLoRALinear));
    if (!qlora) {
        LOG_ERROR("cml_qlora_linear_create: failed to allocate CMLQLoRALinear");
        return NULL;
    }

    qlora->in_features         = in_features;
    qlora->out_features        = out_features;
    qlora->rank                = rank;
    qlora->alpha               = alpha;
    qlora->scaling             = alpha / (float)rank;
    qlora->enable_double_quant = false;

    qlora->base_weight_nf4 = cml_nf4_tensor_create(base_weight, block_size);
    if (!qlora->base_weight_nf4) {
        LOG_ERROR("cml_qlora_linear_create: failed to quantize base weight to NF4");
        cml_free(qlora);
        return NULL;
    }

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};

    int shape_A[2]     = {rank, in_features};
    float xavier_scale = sqrtf(2.0f / (float)(rank + in_features));

    qlora->lora_A = tensor_empty(shape_A, 2, &cfg);
    if (!qlora->lora_A) {
        LOG_ERROR("cml_qlora_linear_create: failed to allocate lora_A");
        cml_nf4_tensor_free(qlora->base_weight_nf4);
        cml_free(qlora);
        return NULL;
    }
    tensor_ensure_executed(qlora->lora_A);
    float* data_A = (float*)tensor_data_ptr(qlora->lora_A);
    if (data_A) {
        CMLRNGState* rng = cml_rng_get_global();
        cml_rng_normal(rng, data_A, (size_t)(rank * in_features));
        for (int i = 0; i < rank * in_features; i++)
            data_A[i] *= xavier_scale;
    }

    int shape_B[2] = {out_features, rank};
    qlora->lora_B  = tensor_zeros(shape_B, 2, &cfg);
    if (!qlora->lora_B) {
        LOG_ERROR("cml_qlora_linear_create: failed to allocate lora_B");
        tensor_free(qlora->lora_A);
        cml_nf4_tensor_free(qlora->base_weight_nf4);
        cml_free(qlora);
        return NULL;
    }
    qlora->lora_A->requires_grad = true;
    qlora->lora_B->requires_grad = true;

    return qlora;
}

/**
 * Free the NF4 base weight and the LoRA A/B tensors.
 * @param qlora (CMLQLoRALinear*)
 * @return (void)
 */
void cml_qlora_linear_free(CMLQLoRALinear* qlora) {
    if (!qlora)
        return;

    if (qlora->base_weight_nf4) {
        cml_nf4_tensor_free(qlora->base_weight_nf4);
        qlora->base_weight_nf4 = NULL;
    }
    if (qlora->lora_A) {
        tensor_free(qlora->lora_A);
        qlora->lora_A = NULL;
    }
    if (qlora->lora_B) {
        tensor_free(qlora->lora_B);
        qlora->lora_B = NULL;
    }
    cml_free(qlora);
}

/**
 * Frozen NF4 base product x @ W^T computed eagerly, dequantizing W one row at a time so the full
 * float weight is never materialized. The result carries no gradient.
 * @param nf4 (const CMLNF4Tensor*)
 * @param input (Tensor*) [batch, in_f]
 * @param out_f (int)
 * @return (Tensor*)
 */
static Tensor* qlora_base_rowwise(const CMLNF4Tensor* nf4, Tensor* input, int out_f) {
    int batch = input->shape[0];
    int in_f  = input->shape[1];
    tensor_ensure_executed(input);
    tensor_ensure_executed(nf4->packed_data);
    const float* x_data  = (const float*)tensor_data_ptr(input);
    const uint8_t* pdata = (const uint8_t*)tensor_data_ptr(nf4->packed_data);
    if (!x_data || !pdata) {
        LOG_ERROR("cml_qlora_linear_forward: failed to get data pointers");
        return NULL;
    }

    TensorConfig cfg = {
        .dtype = DTYPE_FLOAT32, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    int out_shape[2] = {batch, out_f};
    Tensor* output   = tensor_zeros(out_shape, 2, &cfg);
    float* wrow      = (float*)cml_malloc((size_t)in_f * sizeof(float));
    if (!output || tensor_ensure_executed(output) != 0 || !wrow) {
        LOG_ERROR("cml_qlora_linear_forward: allocation failed");
        tensor_free(output);
        cml_free(wrow);
        return NULL;
    }
    float* out_data = (float*)tensor_data_ptr(output);

    for (int o = 0; o < out_f; o++) {
        size_t row_base = (size_t)o * (size_t)in_f;
        for (int i = 0; i < in_f; i++) {
            size_t e     = row_base + (size_t)i;
            uint8_t byte = pdata[e >> 1];
            int idx      = (e & 1) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
            int blk      = (int)(e / (size_t)nf4->block_size);
            if (blk >= nf4->num_scales)
                blk = nf4->num_scales - 1;
            wrow[i] = CML_NF4_TABLE[idx] * nf4->scales[blk];
        }
        for (int b = 0; b < batch; b++) {
            const float* xb = x_data + (size_t)b * (size_t)in_f;
            float sum       = 0.0f;
            for (int i = 0; i < in_f; i++)
                sum += xb[i] * wrow[i];
            out_data[(size_t)b * out_f + o] = sum;
        }
    }
    cml_free(wrow);
    return output;
}

/**
 * QLoRA forward: out = x·Wᵀ + scaling·(x·Aᵀ)·Bᵀ. The adapter path is lazy, so lora_A and lora_B
 * get gradients. The frozen base runs row-wise from NF4 unless the input needs a gradient, in
 * which case W is dequantized for this step so the base path backpropagates into x.
 * @param qlora (CMLQLoRALinear*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_qlora_linear_forward(CMLQLoRALinear* qlora, Tensor* input) {
    if (!qlora || !input) {
        LOG_ERROR("cml_qlora_linear_forward: NULL argument");
        return NULL;
    }
    if (input->ndim != 2 || input->dtype != DTYPE_FLOAT32) {
        LOG_ERROR("cml_qlora_linear_forward: input must be float32 2D [batch, in_features]");
        return NULL;
    }
    if (input->shape[1] != qlora->in_features) {
        LOG_ERROR("cml_qlora_linear_forward: input in_features mismatch: got %d, expected %d",
                  input->shape[1], qlora->in_features);
        return NULL;
    }

    const CMLNF4Tensor* nf4 = qlora->base_weight_nf4;
    if (!nf4 || !nf4->packed_data || !nf4->scales) {
        LOG_ERROR("cml_qlora_linear_forward: incomplete NF4 base weight");
        return NULL;
    }

    Tensor* base;
    if (autograd_is_grad_enabled() && tensor_requires_grad(input)) {
        Tensor* w = cml_nf4_tensor_dequantize(nf4);
        if (!w)
            return NULL;
        base = uop_linear(input, w, NULL);
        tensor_free(w);
    } else {
        base = qlora_base_rowwise(nf4, input, qlora->out_features);
    }
    if (!base)
        return NULL;

    Tensor* delta = cml_lora_delta(input, qlora->lora_A, qlora->lora_B, qlora->scaling);
    return delta ? uop_add(base, delta) : NULL;
}

/**
 * Bytes held by the layer: NF4 packed base + scales plus the two LoRA matrices.
 * @param qlora (const CMLQLoRALinear*)
 * @return (size_t)
 */
size_t cml_qlora_memory_usage(const CMLQLoRALinear* qlora) {
    if (!qlora)
        return 0;

    size_t mem = 0;

    if (qlora->base_weight_nf4) {
        mem += (qlora->base_weight_nf4->original_numel + 1) / 2;
        mem += (size_t)qlora->base_weight_nf4->num_scales * sizeof(float);
    }

    mem += (size_t)qlora->rank * (size_t)qlora->in_features * sizeof(float);

    mem += (size_t)qlora->out_features * (size_t)qlora->rank * sizeof(float);

    return mem;
}

/**
 * Bytes a full float32 weight of this shape would use, for comparison against QLoRA.
 * @param in_features (int)
 * @param out_features (int)
 * @return (size_t)
 */
size_t cml_qlora_full_memory_usage(int in_features, int out_features) {
    return (size_t)in_features * (size_t)out_features * sizeof(float);
}
