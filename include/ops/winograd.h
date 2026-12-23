#ifndef CML_OPS_WINOGRAD_H
#define CML_OPS_WINOGRAD_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WINOGRAD_F2x2_3x3 = 0,
    WINOGRAD_F4x4_3x3 = 1,
} WinogradVariant;

typedef struct {
    WinogradVariant variant;
    int tile_size;
    int output_tile;
    int kernel_size;
} WinogradConfig;

bool winograd_applicable(int kernel_h, int kernel_w, int stride_h, int stride_w, int dilation_h,
                         int dilation_w);

/**
 * Whether Winograd beats direct convolution for this 3x3/stride-1 shape.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param height (int)
 * @param width (int)
 * @return (bool)
 */
bool winograd_beneficial(int in_channels, int out_channels, int height, int width);

WinogradConfig winograd_select_variant(int height, int width);

/**
 * Transform convolution weights to the Winograd domain.
 * @param weight (const float*) - [out_channels, in_channels, 3, 3]
 * @param out_channels (int)
 * @param in_channels (int)
 * @param config (const WinogradConfig*)
 * @param transformed (float*) - receives the result
 * @return (int) - 0 on success, -1 on bad arguments
 */
int winograd_transform_weight(const float* weight, int out_channels, int in_channels,
                              const WinogradConfig* config, float* transformed);

/**
 * Winograd 3x3 conv2d on NCHW input with [out, in/groups, 3, 3] weights and optional bias.
 * @param input (const float*)
 * @param weight (const float*)
 * @param bias (const float*)
 * @param output (float*)
 * @param batch (int)
 * @param in_channels (int)
 * @param out_channels (int)
 * @param height (int)
 * @param width (int)
 * @param padding_h (int)
 * @param padding_w (int)
 * @param groups (int)
 * @param config (const WinogradConfig*)
 * @return (int)
 */
int winograd_conv2d(const float* input, const float* weight, const float* bias, float* output,
                    int batch, int in_channels, int out_channels, int height, int width,
                    int padding_h, int padding_w, int groups, const WinogradConfig* config);

#ifdef __cplusplus
}
#endif

#endif
