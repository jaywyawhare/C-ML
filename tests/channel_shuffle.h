#ifndef CML_TEST_CHANNEL_SHUFFLE_H
#define CML_TEST_CHANNEL_SHUFFLE_H

#include "cml.h"
#include "tensor/tensor.h"

extern long cml_st_fuse_hits;

static inline float relu(float x) { return x > 0 ? x : 0; }

/**
 * Channel that lands at position j after shuffling C channels in g groups.
 * @param j (int)
 * @param C (int)
 * @param g (int)
 * @return (int)
 */
static inline int shuffle_src(int j, int C, int g) { return (j % g) * (C / g) + j / g; }

/**
 * relu(channel_shuffle(x)) + bias on an N x C input.
 * @param x (Tensor*)
 * @param N (int)
 * @param C (int)
 * @param g (int) - number of groups
 * @param bias (Tensor*)
 * @return (Tensor*)
 */
static inline Tensor* shuffle_block(Tensor* x, int N, int C, int g, Tensor* bias) {
    int s1[3]  = {N, g, C / g};
    Tensor* r1 = cml_reshape(x, s1, 3);
    Tensor* t  = cml_transpose(r1, 1, 2);
    int s2[2]  = {N, C};
    Tensor* r2 = cml_reshape(t, s2, 2);
    Tensor* a  = cml_relu(r2);
    Tensor* y  = cml_add(a, bias);
    tensor_free(r1);
    tensor_free(t);
    tensor_free(r2);
    tensor_free(a);
    return y;
}

#endif
