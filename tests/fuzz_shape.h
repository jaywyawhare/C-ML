#ifndef CML_TEST_FUZZ_SHAPE_H
#define CML_TEST_FUZZ_SHAPE_H

#include "test_harness.h"

#define MAXD 4

static int checks = 0, failures = 0;

/**
 * Print dims as "a,b,c" between two strings.
 * @param before (const char*)
 * @param shape (const int*)
 * @param ndim (int)
 * @param after (const char*)
 * @return (void)
 */
static inline void print_dims(const char* before, const int* shape, int ndim, const char* after) {
    printf("%s", before);
    for (int i = 0; i < ndim; i++)
        printf("%d%s", shape[i], i + 1 < ndim ? "," : "");
    printf("%s", after);
}

/**
 * Whether t has exactly this shape.
 * @param t (const Tensor*)
 * @param want (const int*)
 * @param want_nd (int)
 * @return (int)
 */
static inline int shape_is(const Tensor* t, const int* want, int want_nd) {
    if (t->ndim != want_nd)
        return 0;
    for (int i = 0; i < want_nd; i++)
        if (t->shape[i] != want[i])
            return 0;
    return 1;
}

/**
 * Random rank in [1, max_nd] with every dim in [1, max_dim].
 * @param shape (int*) - receives the dims
 * @param max_nd (int)
 * @param max_dim (int)
 * @return (int) rank
 */
static inline int random_shape(int* shape, int max_nd, int max_dim) {
    int nd = rng_int(1, max_nd);
    for (int i = 0; i < nd; i++)
        shape[i] = rng_int(1, max_dim);
    return nd;
}

/**
 * Element counts before and after dim.
 * @param shape (const int*)
 * @param nd (int)
 * @param dim (int)
 * @param outer (size_t*)
 * @param inner (size_t*)
 * @return (void)
 */
static inline void lane_extents(const int* shape, int nd, int dim, size_t* outer, size_t* inner) {
    *outer = *inner = 1;
    for (int i = 0; i < dim; i++)
        *outer *= (size_t)shape[i];
    for (int i = dim + 1; i < nd; i++)
        *inner *= (size_t)shape[i];
}

/**
 * Tensor of seeded multiples of 0.5 in [-5.5, 5.5].
 * @param shape (const int*)
 * @param ndim (int)
 * @param seed (int)
 * @return (Tensor*) or NULL
 */
static inline Tensor* halves_tensor(const int* shape, int ndim, int seed) {
    Tensor* t = tensor_zeros((int*)shape, ndim, &cpu_f32);
    if (!t)
        return NULL;
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i, (float)(((int)(i * 7 + (size_t)seed * 3) % 23) - 11) * 0.5f);
    return t;
}

/**
 * Tensor of seeded integers in [lo, hi].
 * @param shape (const int*)
 * @param ndim (int)
 * @param seed (int)
 * @param lo (int)
 * @param hi (int)
 * @return (Tensor*) or NULL
 */
static inline Tensor* ints_tensor(const int* shape, int ndim, int seed, int lo, int hi) {
    Tensor* t = tensor_zeros((int*)shape, ndim, &cpu_f32);
    if (!t)
        return NULL;
    for (size_t i = 0; i < t->numel; i++)
        tensor_set_float(t, i,
                         (float)(lo + (int)((i * 3 + (size_t)seed * 7) % (size_t)(hi - lo + 1))));
    return t;
}

/**
 * Row-major strides, with 0 for a stretched dim so indexing repeats it.
 * @param shape (const int*)
 * @param ndim (int)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @param strides (size_t*)
 * @return (void)
 */
static inline void bcast_strides(const int* shape, int ndim, const int* out_shape, int out_ndim,
                                 size_t* strides) {
    size_t acc = 1;
    size_t own[MAXD];
    for (int i = ndim - 1; i >= 0; i--) {
        own[i] = acc;
        acc *= (size_t)shape[i];
    }
    for (int i = 0; i < out_ndim; i++)
        strides[i] = 0;
    for (int k = 1; k <= ndim; k++) {
        int si = ndim - k, oi = out_ndim - k;
        strides[oi] = (shape[si] == 1 && out_shape[oi] != 1) ? 0 : own[si];
    }
}

/**
 * Index into an operand with these strides for a flat output index.
 * @param strides (const size_t*)
 * @param out_shape (const int*)
 * @param out_ndim (int)
 * @param flat (size_t)
 * @return (size_t)
 */
static inline size_t ref_index(const size_t* strides, const int* out_shape, int out_ndim,
                               size_t flat) {
    size_t idx = 0;
    for (int i = out_ndim - 1; i >= 0; i--) {
        size_t coord = flat % (size_t)out_shape[i];
        flat /= (size_t)out_shape[i];
        idx += coord * strides[i];
    }
    return idx;
}

#endif
