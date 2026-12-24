#ifndef CML_TENSOR_DTYPE_ACCESS_H
#define CML_TENSOR_DTYPE_ACCESS_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tensor/tensor.h"
#include "tensor/dtype_convert.h"

/**
 * True when `d` is an integer or boolean dtype.
 * @param d (DType)
 * @return (bool)
 */
static inline bool cml_dtype_is_int(DType d) {
    return d == DTYPE_INT8 || d == DTYPE_INT16 || d == DTYPE_INT32 || d == DTYPE_INT64 ||
           d == DTYPE_UINT8 || d == DTYPE_UINT16 || d == DTYPE_UINT32 || d == DTYPE_UINT64 ||
           d == DTYPE_BOOL;
}

/**
 * True when `d` is any supported floating-point dtype (incl. fp16/bf16/fp8).
 * @param d (DType)
 * @return (bool)
 */
static inline bool cml_dtype_is_float(DType d) {
    return d == DTYPE_FLOAT32 || d == DTYPE_FLOAT64 || d == DTYPE_FLOAT16 || d == DTYPE_BFLOAT16 ||
           d == DTYPE_FLOAT8_E4M3 || d == DTYPE_FLOAT8_E5M2 || d == DTYPE_FLOAT8_E4M3_FNUZ ||
           d == DTYPE_FLOAT8_E5M2_FNUZ;
}

/**
 * True when `d` is a complex dtype (interleaved [re, im] storage).
 * @param d (DType)
 * @return (bool)
 */
static inline bool cml_dtype_is_complex(DType d) {
    return d == DTYPE_COMPLEX64 || d == DTYPE_COMPLEX128;
}

/**
 * True for every dtype except the FP8 variants (f32/f64/f16/bf16 and ints).
 * @param d (DType)
 * @return (bool)
 */
static inline bool cml_dtype_direct(DType d) {
    return d == DTYPE_FLOAT32 || d == DTYPE_FLOAT64 || d == DTYPE_FLOAT16 || d == DTYPE_BFLOAT16 ||
           cml_dtype_is_int(d);
}

static inline double cml_load_f64(const void* p, size_t i, DType d);

/**
 * Load an element as int64: integers exactly, floats truncated toward zero, other dtypes as 0.
 * @param p (const void*)
 * @param i (size_t) - element index
 * @param d (DType) - dtype of p
 * @return (int64_t)
 */
static inline int64_t cml_load_i64(const void* p, size_t i, DType d) {
    switch (d) {
    case DTYPE_INT8:
        return ((const int8_t*)p)[i];
    case DTYPE_INT16:
        return ((const int16_t*)p)[i];
    case DTYPE_INT32:
        return ((const int32_t*)p)[i];
    case DTYPE_INT64:
        return ((const int64_t*)p)[i];
    case DTYPE_UINT8:
    case DTYPE_BOOL:
        return ((const uint8_t*)p)[i];
    case DTYPE_UINT16:
        return ((const uint16_t*)p)[i];
    case DTYPE_UINT32:
        return ((const uint32_t*)p)[i];
    case DTYPE_UINT64:
        return (int64_t)((const uint64_t*)p)[i];
    default:
        if (cml_dtype_is_float(d)) {
            double v = cml_load_f64(p, i, d);
            return v >= -9.2e18 && v <= 9.2e18 ? (int64_t)v : 0;
        }
        return 0;
    }
}

/**
 * Store an int64 into an integer or bool element, truncating to its width; ignores other dtypes.
 * @param p (void*)
 * @param i (size_t) - element index
 * @param d (DType) - dtype of p; bool stores v != 0
 * @param v (int64_t)
 * @return (void)
 */
static inline void cml_store_i64(void* p, size_t i, DType d, int64_t v) {
    switch (d) {
    case DTYPE_INT8:
        ((int8_t*)p)[i] = (int8_t)v;
        break;
    case DTYPE_INT16:
        ((int16_t*)p)[i] = (int16_t)v;
        break;
    case DTYPE_INT32:
        ((int32_t*)p)[i] = (int32_t)v;
        break;
    case DTYPE_INT64:
        ((int64_t*)p)[i] = v;
        break;
    case DTYPE_UINT8:
        ((uint8_t*)p)[i] = (uint8_t)v;
        break;
    case DTYPE_BOOL:
        ((uint8_t*)p)[i] = v ? 1 : 0;
        break;
    case DTYPE_UINT16:
        ((uint16_t*)p)[i] = (uint16_t)v;
        break;
    case DTYPE_UINT32:
        ((uint32_t*)p)[i] = (uint32_t)v;
        break;
    case DTYPE_UINT64:
        ((uint64_t*)p)[i] = (uint64_t)v;
        break;
    default:
        break;
    }
}

/**
 * Load an element as a double.
 * @param p (const void*)
 * @param i (size_t) - element index
 * @param d (DType) - dtype of p; complex loads the real part
 * @return (double)
 */
static inline double cml_load_f64(const void* p, size_t i, DType d) {
    switch (d) {
    case DTYPE_FLOAT32:
        return (double)((const float*)p)[i];
    case DTYPE_FLOAT64:
        return ((const double*)p)[i];
    case DTYPE_FLOAT16:
        return (double)fp16_to_float(((const uint16_t*)p)[i]);
    case DTYPE_BFLOAT16:
        return (double)bf16_to_float(((const uint16_t*)p)[i]);
    case DTYPE_FLOAT8_E4M3:
        return (double)fp8_e4m3_to_float(((const uint8_t*)p)[i]);
    case DTYPE_FLOAT8_E5M2:
        return (double)fp8_e5m2_to_float(((const uint8_t*)p)[i]);
    case DTYPE_FLOAT8_E4M3_FNUZ:
        return (double)fp8e4m3fnuz_to_float(((const uint8_t*)p)[i]);
    case DTYPE_FLOAT8_E5M2_FNUZ:
        return (double)fp8e5m2fnuz_to_float(((const uint8_t*)p)[i]);
    case DTYPE_COMPLEX64:
        return (double)((const float*)p)[2 * i];
    case DTYPE_COMPLEX128:
        return ((const double*)p)[2 * i];
    case DTYPE_UINT32:
        return (double)((const uint32_t*)p)[i];
    default:
        return (double)cml_load_i64(p, i, d);
    }
}

/**
 * Store a double as an element, converting to its dtype; complex gets a zero imaginary part.
 * @param p (void*)
 * @param i (size_t) - element index
 * @param d (DType) - dtype of p; bool stores v != 0, integers truncate
 * @param v (double)
 * @return (void)
 */
static inline void cml_store_f64(void* p, size_t i, DType d, double v) {
    switch (d) {
    case DTYPE_BOOL:
        ((uint8_t*)p)[i] = v != 0.0;
        break;
    case DTYPE_FLOAT32:
        ((float*)p)[i] = (float)v;
        break;
    case DTYPE_FLOAT64:
        ((double*)p)[i] = v;
        break;
    case DTYPE_FLOAT16:
        ((uint16_t*)p)[i] = float_to_fp16((float)v);
        break;
    case DTYPE_BFLOAT16:
        ((uint16_t*)p)[i] = float_to_bf16((float)v);
        break;
    case DTYPE_FLOAT8_E4M3:
        ((uint8_t*)p)[i] = float_to_fp8_e4m3((float)v);
        break;
    case DTYPE_FLOAT8_E5M2:
        ((uint8_t*)p)[i] = float_to_fp8_e5m2((float)v);
        break;
    case DTYPE_FLOAT8_E4M3_FNUZ:
        ((uint8_t*)p)[i] = float_to_fp8e4m3fnuz((float)v);
        break;
    case DTYPE_FLOAT8_E5M2_FNUZ:
        ((uint8_t*)p)[i] = float_to_fp8e5m2fnuz((float)v);
        break;
    case DTYPE_COMPLEX64:
        ((float*)p)[2 * i]     = (float)v;
        ((float*)p)[2 * i + 1] = 0.0f;
        break;
    case DTYPE_COMPLEX128:
        ((double*)p)[2 * i]     = v;
        ((double*)p)[2 * i + 1] = 0.0;
        break;
    default: {
        if (d == DTYPE_UINT64 && v >= 9223372036854775808.0) {
            ((uint64_t*)p)[i] = v >= 18446744073709551616.0 ? UINT64_MAX : (uint64_t)v;
            break;
        }
        int64_t iv = isnan(v)                     ? 0
                     : v >= 9223372036854775808.0 ? INT64_MAX
                     : v < -9223372036854775808.0 ? INT64_MIN
                                                  : (int64_t)v;
        cml_store_i64(p, i, d, iv);
        break;
    }
    }
}

#endif
