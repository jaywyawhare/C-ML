#include "ops/simd_views.h"
#include <string.h>
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Cache-blocked scalar transpose.
 * @param src (const float*)
 * @param dst (float*)
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
void simd_transpose_2d_f32(const float* src, float* dst, int rows, int cols) {
    const int BLOCK = 32;
    for (int i = 0; i < rows; i += BLOCK) {
        for (int j = 0; j < cols; j += BLOCK) {
            int i_end = (i + BLOCK < rows) ? i + BLOCK : rows;
            int j_end = (j + BLOCK < cols) ? j + BLOCK : cols;
            for (int ii = i; ii < i_end; ii++)
                for (int jj = j; jj < j_end; jj++)
                    dst[(size_t)jj * rows + ii] = src[(size_t)ii * cols + jj];
        }
    }
}

/**
 * Transpose a square `n`x`n` matrix in place by swapping off-diagonal pairs.
 * @param data (float*)
 * @param n (int)
 * @return (void)
 */
void simd_transpose_inplace_f32(float* data, int n) {
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            float tmp               = data[(size_t)i * n + j];
            data[(size_t)i * n + j] = data[(size_t)j * n + i];
            data[(size_t)j * n + i] = tmp;
        }
}

/**
 * Transpose each of `batch` contiguous `rows`x`cols` matrices independently.
 * @param src (const float*)
 * @param dst (float*)
 * @param batch (int)
 * @param rows (int)
 * @param cols (int)
 * @return (void)
 */
void simd_transpose_batched_f32(const float* src, float* dst, int batch, int rows, int cols) {
    size_t src_stride = (size_t)rows * cols;
    size_t dst_stride = (size_t)cols * rows;
    for (int b = 0; b < batch; b++)
        simd_transpose_2d_f32(src + b * src_stride, dst + b * dst_stride, rows, cols);
}

/**
 * Gather `n` elements: out[i] = src[indices[i]].
 * @param src (const float*)
 * @param indices (const int32_t*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_gather_f32(const float* src, const int32_t* indices, float* out, size_t n) {
    for (size_t i = 0; i < n; i++)
        out[i] = src[indices[i]];
}

/**
 * Scatter `n` elements: dst[indices[i]] = src[i].
 * @param src (const float*)
 * @param indices (const int32_t*)
 * @param dst (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_scatter_f32(const float* src, const int32_t* indices, float* dst, size_t n) {
    for (size_t i = 0; i < n; i++)
        dst[indices[i]] = src[i];
}

/**
 * Scatter-accumulate `n` elements: dst[indices[i]] += src[i] (duplicate indices sum).
 * @param src (const float*)
 * @param indices (const int32_t*)
 * @param dst (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_scatter_add_f32(const float* src, const int32_t* indices, float* dst, size_t n) {
    for (size_t i = 0; i < n; i++)
        dst[indices[i]] += src[i];
}

/**
 * Copy `n` contiguous floats from `src` to `dst`.
 * @param src (const float*)
 * @param dst (float*)
 * @param n (size_t)
 * @return (void)
 */
void simd_copy_f32(const float* src, float* dst, size_t n) { memcpy(dst, src, n * sizeof(float)); }

/**
 * Copy `n` floats between strided buffers; falls back to a flat copy when both strides are 1.
 * @param src (const float*)
 * @param dst (float*)
 * @param n (size_t)
 * @param src_stride (size_t)
 * @param dst_stride (size_t)
 * @return (void)
 */
void simd_strided_copy_f32(const float* src, float* dst, size_t n, size_t src_stride,
                           size_t dst_stride) {
    if (src_stride == 1 && dst_stride == 1) {
        simd_copy_f32(src, dst, n);
        return;
    }
    for (size_t i = 0; i < n; i++)
        dst[i * dst_stride] = src[i * src_stride];
}

/**
 * Fill `n` floats of `dst` with `value`.
 * @param dst (float*)
 * @param value (float)
 * @param n (size_t)
 * @return (void)
 */
void simd_fill_f32(float* dst, float value, size_t n) {
    for (size_t i = 0; i < n; i++)
        dst[i] = value;
}

/**
 * Tile `src_n` elements to fill `dst_n`; a single source element is broadcast via fill,
 * otherwise the block is doubled repeatedly until `dst` is full.
 * @param src (const float*)
 * @param src_n (size_t)
 * @param dst (float*)
 * @param dst_n (size_t)
 * @return (void)
 */
void simd_broadcast_copy_f32(const float* src, size_t src_n, float* dst, size_t dst_n) {
    if (src_n == 0 || dst_n == 0)
        return;
    if (src_n == 1) {
        simd_fill_f32(dst, src[0], dst_n);
        return;
    }
    simd_copy_f32(src, dst, src_n);
    size_t copied = src_n;
    while (copied < dst_n) {
        size_t to_copy = copied;
        if (copied + to_copy > dst_n)
            to_copy = dst_n - copied;
        memcpy(dst + copied, dst, to_copy * sizeof(float));
        copied += to_copy;
    }
}

/**
 * Permute axes of an n-D tensor into a contiguous `dst` following `perm`, reading `src`
 * through its `strides`. Falls back to a flat copy if scratch allocation fails.
 * @param src (const float*)
 * @param dst (float*)
 * @param shape (const int*)
 * @param strides (const size_t*)
 * @param perm (const int*)
 * @param ndim (int)
 * @param numel (size_t)
 * @return (void)
 */
void simd_permute_nd_f32(const float* src, float* dst, const int* shape, const size_t* strides,
                         const int* perm, int ndim, size_t numel) {
    if (ndim <= 0) {
        if (numel > 0)
            dst[0] = src[0];
        return;
    }
    int* dst_shape      = (int*)cml_malloc((size_t)ndim * sizeof(int));
    size_t* dst_strides = (size_t*)cml_malloc((size_t)ndim * sizeof(size_t));
    int* coords         = (int*)cml_calloc((size_t)ndim, sizeof(int));
    if (!dst_shape || !dst_strides || !coords) {
        cml_free(dst_shape);
        cml_free(dst_strides);
        cml_free(coords);
        for (size_t idx = 0; idx < numel; idx++) {
            size_t rem = idx, src_offset = 0;
            for (int d = ndim - 1; d >= 0; d--) {
                size_t extent = (size_t)shape[perm[d]];
                src_offset += (rem % extent) * strides[perm[d]];
                rem /= extent;
            }
            dst[idx] = src[src_offset];
        }
        return;
    }

    for (int i = 0; i < ndim; i++)
        dst_shape[i] = shape[perm[i]];

    dst_strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        dst_strides[i] = dst_strides[i + 1] * dst_shape[i + 1];

    for (size_t idx = 0; idx < numel; idx++) {
        size_t src_offset = 0;
        for (int d = 0; d < ndim; d++)
            src_offset += (size_t)coords[d] * strides[d];

        size_t dst_offset = 0;
        for (int d = 0; d < ndim; d++)
            dst_offset += (size_t)coords[perm[d]] * dst_strides[d];

        dst[dst_offset] = src[src_offset];

        for (int d = ndim - 1; d >= 0; d--) {
            coords[d]++;
            if (coords[d] < shape[d])
                break;
            coords[d] = 0;
        }
    }

    cml_free(coords);
    cml_free(dst_shape);
    cml_free(dst_strides);
}
