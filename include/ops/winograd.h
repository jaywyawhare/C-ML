/*
 * Winograd convolution transforms for 3x3 kernel acceleration.
 * F(2x2,3x3) ~2.25x fewer multiplications, F(4x4,3x3) ~4x fewer.
 */

#ifndef CML_OPS_WINOGRAD_H
#define CML_OPS_WINOGRAD_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WINOGRAD_F2x2_3x3 = 0, /* output 2x2, kernel 3x3 -> tile 4x4 */
    WINOGRAD_F4x4_3x3 = 1, /* output 4x4, kernel 3x3 -> tile 6x6 */
} WinogradVariant;

typedef struct {
    WinogradVariant variant;
    int tile_size;   /* tile dimension (4 or 6) */
    int output_tile; /* output tile dimension (2 or 4) */
    int kernel_size; /* 3 */
} WinogradConfig;

bool winograd_applicable(int kernel_h, int kernel_w, int stride_h, int stride_w, int dilation_h,
                         int dilation_w);

/**
 * Cost heuristic: among applicable 3x3/stride-1 convs, is Winograd actually
 * faster than direct for this shape? Winograd trades fewer multiplies for
 * input/weight/output transform overhead, so it only wins once there are enough
 * channels and spatial tiles to amortise the transforms; for tiny convs direct
 * is faster. "Applicable" is necessary but not sufficient -- auto mode gates on
 * this, while the WINO flag still forces the choice either way.
 * @param in_channels (int)
 * @param out_channels (int)
 * @param height (int)
 * @param width (int)
 * @return (bool)
 */
bool winograd_beneficial(int in_channels, int out_channels, int height, int width);

WinogradConfig winograd_select_variant(int height, int width);

/**
 * Transform weight tensor to Winograd domain.
 * weight: [out_channels, in_channels, 3, 3]
 * @param weight (const float*)
 * @param out_channels (int)
 * @param in_channels (int)
 * @param config (const WinogradConfig*)
 * @param transformed (float*)
 * @return (int)
 */
int winograd_transform_weight(const float* weight, int out_channels, int in_channels,
                              const WinogradConfig* config, float* transformed);

/**
 * input:  [batch, in_channels, height, width]
 * weight: [out_channels, in_channels, 3, 3]
 * bias:   [out_channels] or NULL
 * output: [batch, out_channels, out_h, out_w]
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

#endif /* CML_OPS_WINOGRAD_H */
