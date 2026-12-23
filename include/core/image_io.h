#ifndef CML_CORE_IMAGE_IO_H
#define CML_CORE_IMAGE_IO_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Inflate a raw DEFLATE stream (RFC 1951); NULL if malformed or longer than max_out bytes.
 * @param data (const unsigned char*)
 * @param len (size_t)
 * @param max_out (size_t)
 * @param out_len (size_t*)
 * @return (unsigned char*)
 */
unsigned char* cml_inflate(const unsigned char* data, size_t len, size_t max_out, size_t* out_len);

/**
 * Inflate a zlib stream (RFC 1950); NULL if malformed or longer than max_out bytes.
 * @param data (const unsigned char*)
 * @param len (size_t)
 * @param max_out (size_t)
 * @param out_len (size_t*)
 * @return (unsigned char*)
 */
unsigned char* cml_zlib_inflate(const unsigned char* data, size_t len, size_t max_out,
                                size_t* out_len);

/**
 * Load an 8-bit PNG (not interlaced or palette) as floats in [0, 1].
 * @param path (const char*)
 * @param width (int*)
 * @param height (int*)
 * @param channels (int*)
 * @return (float*) - HWC pixels to free with cml_free, NULL on error
 */
float* cml_image_load_png(const char* path, int* width, int* height, int* channels);

/**
 * Load an uncompressed 24-bit or 32-bit BMP as floats in [0, 1].
 * @param path (const char*)
 * @param width (int*)
 * @param height (int*)
 * @param channels (int*) - receives 3 or 4
 * @return (float*) - HWC pixels the caller frees, NULL on error
 */
float* cml_image_load_bmp(const char* path, int* width, int* height, int* channels);

/**
 * Save an HWC float image (in [0,1], >=3 channels) as a 24-bit BMP. Returns 0 on success.
 * @param path (const char*)
 * @param px (const float*)
 * @param width (int)
 * @param height (int)
 * @param channels (int)
 * @return (int)
 */
int cml_image_save_bmp(const char* path, const float* px, int width, int height, int channels);

/**
 * Horizontally mirror an HWC image into a freshly allocated buffer (caller frees).
 * @param px (const float*)
 * @param width (int)
 * @param height (int)
 * @param channels (int)
 * @return (float*)
 */
float* cml_image_flip_horizontal(const float* px, int width, int height, int channels);

/**
 * Center-crop an HWC image to crop_w x crop_h (must fit). Sets out_w/out_h. Caller frees.
 * @param px (const float*)
 * @param width (int)
 * @param height (int)
 * @param channels (int)
 * @param crop_w (int)
 * @param crop_h (int)
 * @param out_w (int*)
 * @param out_h (int*)
 * @return (float*)
 */
float* cml_image_center_crop(const float* px, int width, int height, int channels, int crop_w,
                             int crop_h, int* out_w, int* out_h);

/**
 * Bilinearly resize an HWC image to new_w x new_h into a freshly allocated buffer (caller frees).
 * @param px (const float*)
 * @param width (int)
 * @param height (int)
 * @param channels (int)
 * @param new_w (int)
 * @param new_h (int)
 * @return (float*)
 */
float* cml_image_resize_bilinear(const float* px, int width, int height, int channels, int new_w,
                                 int new_h);

#ifdef __cplusplus
}
#endif

#endif
