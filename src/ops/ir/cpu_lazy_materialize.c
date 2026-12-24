#include "ops/ir/cpu_lazy_materialize.h"
#include "core/threefry.h"
#include "alloc/cml_allocator.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "tensor/dtype_access.h"
#include "backend/threadpool.h"

typedef struct {
    char* out;
    double value[2];
    size_t esz;
} FillJob;

/**
 * Repeat the encoded fill value over elements [start, end).
 * @param data (void*) - FillJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void fill_task(void* data, size_t start, size_t end) {
    const FillJob* j = data;
#define FILL_CASE(esz, CTYPE)                                                                      \
    case esz: {                                                                                    \
        CTYPE v, *out = (CTYPE*)j->out;                                                            \
        memcpy(&v, j->value, esz);                                                                 \
        for (size_t i = start; i < end; i++)                                                       \
            out[i] = v;                                                                            \
        break;                                                                                     \
    }
    switch (j->esz) {
        FILL_CASE(1, uint8_t)
        FILL_CASE(2, uint16_t)
        FILL_CASE(4, uint32_t)
        FILL_CASE(8, uint64_t)
    default:
        for (size_t i = start; i < end; i++)
            memcpy(j->out + i * j->esz, j->value, j->esz);
    }
#undef FILL_CASE
}

/**
 * Materialize a FILL: write `value` to every element of `out` in its dtype.
 * @param out (Tensor*)
 * @param value (float)
 * @return (int)
 */
int cml_cpu_lazy_fill(Tensor* out, float value) {
    if (!out || !out->data || out->numel == 0)
        return -1;
    FillJob job = {.out = out->data, .esz = cml_dtype_size(out->dtype)};
    cml_store_f64(job.value, 0, out->dtype, value);
    cpu_parallel(fill_task, &job, out->numel, out->numel);
    return 0;
}

/**
 * Materialize a CONST: copy up to numel*esz bytes of raw data, zero-padding the rest.
 * @param out (Tensor*)
 * @param data (const void*)
 * @param data_size (size_t)
 * @return (int)
 */
int cml_cpu_lazy_const(Tensor* out, const void* data, size_t data_size) {
    if (!out || !out->data || !data)
        return -1;
    size_t esz = cml_dtype_size(out->dtype);
    if (esz == 0)
        return -1;
    size_t max_b = out->numel * esz;
    size_t n     = data_size < max_b ? data_size : max_b;
    memcpy(out->data, data, n);
    if (n < max_b)
        memset((uint8_t*)out->data + n, 0, max_b - n);
    return 0;
}

/**
 * Fill out from a float generator, writing float32 outputs in place and converting otherwise.
 * @param out (Tensor*)
 * @param rng (CMLRNGState)
 * @param gen (void (*)(CMLRNGState*, float*, size_t))
 * @return (int)
 */
static int lazy_rand_floats(Tensor* out, CMLRNGState rng,
                            void (*gen)(CMLRNGState*, float*, size_t)) {
    if (!out || !out->data)
        return -1;
    if (out->dtype == DTYPE_FLOAT32) {
        gen(&rng, (float*)out->data, out->numel);
        return 0;
    }
    float* tmp = (float*)cml_malloc(out->numel * sizeof(float));
    if (!tmp)
        return -1;
    gen(&rng, tmp, out->numel);
    for (size_t i = 0; i < out->numel; i++)
        cml_store_f64(out->data, i, out->dtype, tmp[i]);
    cml_free(tmp);
    return 0;
}

/**
 * Fill out with U(0,1) samples drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_uniform(Tensor* out, CMLRNGState rng) {
    return lazy_rand_floats(out, rng, cml_rng_uniform);
}

/**
 * Fill out with N(0,1) samples drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_normal(Tensor* out, CMLRNGState rng) {
    return lazy_rand_floats(out, rng, cml_rng_normal);
}

typedef struct {
    Tensor* out;
    double start;
    double step;
} ArangeJob;

/**
 * Write arithmetic sequence elements [start, end).
 * @param data (void*) - ArangeJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void arange_task(void* data, size_t start, size_t end) {
    const ArangeJob* j = data;
    void* out          = j->out->data;
    DType dtype        = j->out->dtype;
    for (size_t i = start; i < end; i++)
        cml_store_f64(out, i, dtype, j->start + (double)i * j->step);
}

/**
 * Fill `out` with an arithmetic sequence starting at `start` with stride `step`.
 * @param out (Tensor*)
 * @param start (float)
 * @param step (float)
 * @return (int)
 */
int cml_cpu_lazy_arange(Tensor* out, float start, float step) {
    if (!out || !out->data)
        return -1;
    ArangeJob job = {out, start, step};
    cpu_parallel(arange_task, &job, out->numel, out->numel);
    return 0;
}

/**
 * Fill `out` as an n x n identity matrix (ones on the diagonal, zeros elsewhere).
 * @param out (Tensor*)
 * @param n (int)
 * @return (int)
 */
int cml_cpu_lazy_eye(Tensor* out, int n) {
    if (!out || !out->data || n <= 0)
        return -1;
    size_t esz = cml_dtype_size(out->dtype);
    if ((size_t)n * (size_t)n > out->numel)
        return -1;
    memset(out->data, 0, out->numel * esz);
    for (size_t i = 0; i < (size_t)n; i++)
        cml_store_f64(out->data, i * (size_t)n + i, out->dtype, 1.0f);
    return 0;
}

typedef struct {
    Tensor* out;
    const uint32_t* words;
    uint32_t range;
    int low;
} RandIntJob;

/**
 * Reduce random words [start, end) into the job's integer range.
 * @param data (void*) - RandIntJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void rand_int_task(void* data, size_t start, size_t end) {
    const RandIntJob* j = data;
    void* out           = j->out->data;
    DType dtype         = j->out->dtype;
    for (size_t i = start; i < end; i++)
        cml_store_f64(out, i, dtype, (double)((int64_t)j->low + (int64_t)(j->words[i] % j->range)));
}

/**
 * Fill out with integers in [low, high) drawn from the RNG state captured at op creation.
 * @param out (Tensor*)
 * @param low (int)
 * @param high (int)
 * @param rng (CMLRNGState)
 * @return (int)
 */
int cml_cpu_lazy_rand_int(Tensor* out, int low, int high, CMLRNGState rng) {
    if (!out || !out->data || high <= low)
        return -1;
    uint32_t range = (uint32_t)((int64_t)high - (int64_t)low);
    uint32_t* tmp  = (uint32_t*)cml_malloc(out->numel * sizeof(uint32_t));
    if (!tmp)
        return -1;
    cml_rng_uint32(&rng, tmp, out->numel);
    RandIntJob job = {out, tmp, range, low};
    cpu_parallel(rand_int_task, &job, out->numel, out->numel);
    cml_free(tmp);
    return 0;
}
