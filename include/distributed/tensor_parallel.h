#ifndef CML_DISTRIBUTED_TENSOR_PARALLEL_H
#define CML_DISTRIBUTED_TENSOR_PARALLEL_H

#include "tensor/tensor.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLColumnParallelLinear {
    Tensor* weight;
    Tensor* bias;
    int in_features;
    int out_features;
    int tp_size;
    int tp_rank;
} CMLColumnParallelLinear;

typedef struct CMLRowParallelLinear {
    Tensor* weight;
    Tensor* bias;
    int in_features;
    int out_features;
    int tp_size;
    int tp_rank;
} CMLRowParallelLinear;

typedef struct CMLTensorParallelConfig {
    int tp_size;
    int tp_rank;
} CMLTensorParallelConfig;

CMLColumnParallelLinear* cml_column_parallel_create(Tensor* full_weight, Tensor* full_bias,
                                                    int tp_size, int tp_rank);

void cml_column_parallel_free(CMLColumnParallelLinear* cp);

Tensor* cml_column_parallel_forward(CMLColumnParallelLinear* cp, Tensor* input);

CMLRowParallelLinear* cml_row_parallel_create(Tensor* full_weight, Tensor* full_bias, int tp_size,
                                              int tp_rank);

void cml_row_parallel_free(CMLRowParallelLinear* rp);

/**
 * Caller must all-reduce sum outputs across ranks for the final result.
 * @param rp (CMLRowParallelLinear*)
 * @param input (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_row_parallel_forward(CMLRowParallelLinear* rp, Tensor* input);

/**
 * All tensors in partials must have the same shape and dtype. Sums a set of
 * in-process partials (single-process simulation of tensor parallelism).
 * @param partials (Tensor**)
 * @param num_parts (int)
 * @return (Tensor*)
 */
Tensor* cml_tp_all_reduce_sum(Tensor** partials, int num_parts);

/**
 * Concatenate each rank's column-parallel partial output along dim into the full result.
 * @param partials (Tensor**)
 * @param num_parts (int)
 * @param dim (int)
 * @return (Tensor*)
 */
Tensor* cml_tp_all_gather(Tensor** partials, int num_parts, int dim);

/**
 * All-reduce sum a row-parallel partial in place over the default process group; return 0 on
 * success.
 * @param partial (Tensor*)
 * @return (int)
 */
int cml_row_parallel_all_reduce(Tensor* partial);

/**
 * Returns a freshly allocated copy of the shard data.
 * @param weight (Tensor*)
 * @param dim (int)
 * @param tp_size (int)
 * @param tp_rank (int)
 * @return (Tensor*)
 */
Tensor* cml_tp_shard_weight(Tensor* weight, int dim, int tp_size, int tp_rank);

#ifdef __cplusplus
}
#endif

#endif
