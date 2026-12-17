#include "nn/init.h"
#include "core/threefry.h"
#include "core/logging.h"
#include "tensor/dtype_access.h"
#include "alloc/cml_allocator.h"
#include <math.h>

/**
 * Fill `tensor` in-place with `n` samples from the global RNG (uniform or standard normal), then
 * map each sample s to offset + s * span. No-op on bad args.
 * @param tensor (Tensor*)
 * @param normal (bool)
 * @param offset (float)
 * @param span (float)
 * @return (void)
 */
static void init_fill_random(Tensor* tensor, bool normal, float offset, float span) {
    if (!tensor || tensor_ensure_executed(tensor) != 0)
        return;
    void* data = tensor_data_ptr(tensor);
    size_t n   = tensor->numel;
    if (!data || n == 0)
        return;
    CMLRNGState* rng = cml_rng_get_global();
    if (!rng) {
        LOG_ERROR("nn_init: RNG not initialized");
        return;
    }
    float* samples = cml_malloc(n * sizeof(float));
    if (!samples)
        return;
    if (normal)
        cml_rng_normal(rng, samples, n);
    else
        cml_rng_uniform(rng, samples, n);
    for (size_t i = 0; i < n; i++)
        cml_store_f64(data, i, tensor->dtype, offset + samples[i] * span);
    cml_free(samples);
}

/**
 * Fill `tensor` in-place with U(low, high) samples from the global RNG; no-op on bad args.
 * @param tensor (Tensor*)
 * @param low (float)
 * @param high (float)
 * @return (void)
 */
void nn_init_uniform(Tensor* tensor, float low, float high) {
    if (low > high)
        return;
    init_fill_random(tensor, false, low, high - low);
}

/**
 * Fill `tensor` in-place with N(mean, std^2) samples from the global RNG; no-op on bad args.
 * @param tensor (Tensor*)
 * @param mean (float)
 * @param std (float)
 * @return (void)
 */
void nn_init_normal(Tensor* tensor, float mean, float std) {
    if (std < 0.0f)
        return;
    init_fill_random(tensor, true, mean, std);
}

/**
 * Xavier/Glorot uniform init: uniform in +/-sqrt(6/(fan_in+fan_out)).
 * @param tensor (Tensor*)
 * @param fan_in (int)
 * @param fan_out (int)
 * @return (void)
 */
void nn_init_xavier(Tensor* tensor, int fan_in, int fan_out) {
    if (fan_in <= 0 || fan_out <= 0)
        return;
    float scale = sqrtf(6.0f / (float)(fan_in + fan_out));
    nn_init_uniform(tensor, -scale, scale);
}

/**
 * PyTorch's default Linear/Conv weight init, kaiming_uniform(a=sqrt(5)): U(-b, b) with
 * b = 1/sqrt(fan_in * kernel_volume).
 * @param tensor (Tensor*)
 * @param fan_in (int)
 * @param kernel_volume (int)
 * @return (void)
 */
void nn_init_kaiming(Tensor* tensor, int fan_in, int kernel_volume) {
    if (fan_in <= 0 || kernel_volume <= 0)
        return;
    float bound = 1.0f / sqrtf((float)fan_in * (float)kernel_volume);
    nn_init_uniform(tensor, -bound, bound);
}

/**
 * PyTorch's default Linear/Conv bias init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)), where fan_in
 * includes the kernel volume.
 * @param tensor (Tensor*)
 * @param fan_in (int)
 * @return (void)
 */
void nn_init_bias(Tensor* tensor, int fan_in) {
    if (fan_in <= 0)
        return;
    float bound = 1.0f / sqrtf((float)fan_in);
    nn_init_uniform(tensor, -bound, bound);
}
