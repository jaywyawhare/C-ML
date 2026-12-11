#ifndef CML_CORE_QUANTIZATION_H
#define CML_CORE_QUANTIZATION_H

#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QuantParams {
    float scale;
    int32_t zero_point;
} QuantParams;

/**
 * Compute scale/zero-point for the signed int8 grid; use with cml_quantize_int8, not
 * cml_quantize_uint8.
 * @param tensor (Tensor*)
 * @param symmetric (bool)
 * @return (QuantParams)
 */
QuantParams cml_quantize_compute_params(Tensor* tensor, bool symmetric);

/**
 * Scale/zero-point for the UNSIGNED uint8 grid: zero-point in [0, 255]. This is
 * what cml_quantize_uint8 computes internally when passed NULL params.
 * @param tensor (Tensor*)
 * @return (QuantParams)
 */
QuantParams cml_quantize_compute_params_uint8(Tensor* tensor);
Tensor* cml_quantize_int8(Tensor* tensor, const QuantParams* params, QuantParams* out_params);
Tensor* cml_dequantize_int8(Tensor* tensor, const QuantParams* params);
Tensor* cml_quantize_uint8(Tensor* tensor, const QuantParams* params, QuantParams* out_params);
Tensor* cml_dequantize_uint8(Tensor* tensor, const QuantParams* params);

/**
 * Quantize a 2D [K,N] float weight to int8 with affine params for the integer matmul path.
 * @param weight (Tensor*)
 * @param symmetric (bool)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_int8(Tensor* weight, bool symmetric);

/**
 * y[M,N] = scale * ( x[M,K] @ w[K,N] - zero_point * rowsum(x) )
 * where w is int8 and x/y are float32.  Returns 0 on success, -1 on bad args.
 * @param x (const float*)
 * @param w (const int8_t*)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_affine_int8(const float* x, const int8_t* w, float scale, int32_t zero_point,
                            float* y, int M, int K, int N);

/**
 * Quantize a weight to packed symmetric int4 in ->quant_data for the fused 4-bit matmul.
 * @param weight (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_int4(Tensor* weight);

/**
 * Quantize a weight to blockwise NF4 in ->quant_data for the fused 4-bit matmul.
 * @param weight (Tensor*)
 * @param block_size (int)
 * @return (Tensor*)
 */
Tensor* cml_quantize_weight_nf4(Tensor* weight, int block_size);

/**
 * Compute y = scale * (x @ unpack_int4(w_packed) - zero_point * rowsum(x)); 0 on success.
 * @param x (const float*)
 * @param w_packed (const uint8_t*)
 * @param scale (float)
 * @param zero_point (int32_t)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_affine_int4(const float* x, const uint8_t* w_packed, float scale,
                            int32_t zero_point, float* y, int M, int K, int N);

/**
 * Compute y[M,N] = x[M,K] @ dequant_nf4(w_packed)[K,N]; 0 on success, -1 on bad args.
 * @param x (const float*)
 * @param w_packed (const uint8_t*)
 * @param scales (const float*)
 * @param num_scales (int)
 * @param block_size (int)
 * @param y (float*)
 * @param M (int)
 * @param K (int)
 * @param N (int)
 * @return (int)
 */
int cml_qmatmul_nf4(const float* x, const uint8_t* w_packed, const float* scales, int num_scales,
                    int block_size, float* y, int M, int K, int N);

extern const float CML_NF4_TABLE[16];

/**
 * Pack a tensor into NF4 nibble pairs with one absmax scale per block.
 * @param tensor (Tensor*)
 * @param block_size (int)
 * @param out_scales (float**)
 * @param out_num_scales (int*)
 * @return (Tensor*)
 */
Tensor* cml_quantize_nf4(Tensor* tensor, int block_size, float** out_scales, int* out_num_scales);

/**
 * Unpack an NF4 tensor back to float32 using its block scales.
 * @param nf4_tensor (Tensor*)
 * @param scales (const float*)
 * @param num_scales (int)
 * @param block_size (int)
 * @param original_numel (size_t)
 * @return (Tensor*)
 */
Tensor* cml_dequantize_nf4(Tensor* nf4_tensor, const float* scales, int num_scales, int block_size,
                           size_t original_numel);

typedef enum {
    CML_QAT_OBS_MINMAX = 0,
    CML_QAT_OBS_MOVING_AVG_MINMAX,
} CmlQatObserverMode;

typedef struct QatObserver {
    CmlQatObserverMode mode;
    float momentum;
    float running_min;
    float running_max;
    bool initialized;
    size_t num_updates;
} QatObserver;

/**
 * momentum is the EMA weight of each new batch, in (0, 1] (ignored for
 * CML_QAT_OBS_MINMAX). Returns NULL on invalid args or allocation failure.
 * @param mode (CmlQatObserverMode)
 * @param momentum (float)
 * @return (QatObserver*)
 */
QatObserver* cml_qat_observer_create(CmlQatObserverMode mode, float momentum);
void cml_qat_observer_free(QatObserver* obs);
void cml_qat_observer_reset(QatObserver* obs);
/**
 * Running calibration over one tensor. Returns 0 on success, -1 on bad args.
 * @param obs (QatObserver*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int cml_qat_observer_update(QatObserver* obs, Tensor* tensor);
/**
 * Symmetric int8 params for the calibrated range (scale >= 1e-10, zp = 0).
 * Callers must not invoke this before the first successful update().
 * @param obs (const QatObserver*)
 * @return (QuantParams)
 */
QuantParams cml_qat_observer_params(const QatObserver* obs);

/**
 * Fake-quantize @p tensor with a straight-through estimator: exact forward, identity gradient.
 * @param tensor (Tensor*)
 * @param params (const QuantParams*)
 * @return (Tensor*)
 */
Tensor* cml_qat_fake_quant(Tensor* tensor, const QuantParams* params);

/**
 * Convenience wrapper: update the observer with `tensor`, derive symmetric
 * int8 params from it, and fake-quantize. Returns NULL on bad args.
 * @param tensor (Tensor*)
 * @param obs (QatObserver*)
 * @return (Tensor*)
 */
Tensor* cml_qat_fake_quant_observed(Tensor* tensor, QatObserver* obs);

#ifdef __cplusplus
}
#endif

#endif
