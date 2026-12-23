#ifndef CML_DATA_PARALLEL_H
#define CML_DATA_PARALLEL_H

#include "distributed/distributed.h"
#include "nn.h"
#include "optim.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t bucket_size_bytes;
    bool broadcast_buffers;
    bool find_unused_parameters;
    int gradient_as_bucket_view;
} DDPConfig;

typedef struct CMLDataParallel {
    Module* module;
    DistProcessGroup* group;
    DDPConfig config;

    float** buckets;
    int num_buckets;
    size_t* bucket_sizes;

    Parameter** all_params;
    int num_params;
    int* param_to_bucket;

    bool* grad_is_view;

    bool initialized;
} CMLDataParallel;

DDPConfig cml_ddp_default_config(void);

/**
 * Broadcasts parameters from rank 0, sets up gradient buckets.
 * @param module (Module*)
 * @param config (const DDPConfig*)
 * @return (CMLDataParallel*)
 */
CMLDataParallel* cml_ddp_create(Module* module, const DDPConfig* config);

Tensor* cml_ddp_forward(CMLDataParallel* ddp, Tensor* input);

/**
 * Return this rank's dim-0 slice of the batch as a new caller-owned tensor.
 * @param ddp (CMLDataParallel*)
 * @param full_batch (Tensor*)
 * @return (Tensor*)
 */
Tensor* cml_ddp_shard_input(CMLDataParallel* ddp, Tensor* full_batch);

/**
 * Average gradients across ranks in buckets; call between tensor_backward and optimizer_step.
 * @param ddp (CMLDataParallel*)
 * @return (int) - 0 on success, -1 on error
 */
int cml_ddp_sync_gradients(CMLDataParallel* ddp);

/**
 * Does NOT free the underlying module.
 * @param ddp (CMLDataParallel*)
 * @return (void)
 */
void cml_ddp_free(CMLDataParallel* ddp);

#ifdef __cplusplus
}
#endif

#endif
