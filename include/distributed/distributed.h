#ifndef CML_DISTRIBUTED_H
#define CML_DISTRIBUTED_H

#include "tensor/tensor.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DIST_BACKEND_NCCL = 0,
    DIST_BACKEND_MPI,
    DIST_BACKEND_GLOO,
    DIST_BACKEND_COUNT
} DistBackendType;

typedef enum {
    DIST_REDUCE_SUM = 0,
    DIST_REDUCE_PRODUCT,
    DIST_REDUCE_MAX,
    DIST_REDUCE_MIN,
    DIST_REDUCE_AVG
} DistReduceOp;

typedef struct DistWork {
    void* internal;
    bool completed;
    int error_code;
} DistWork;

typedef struct DistCommOps {
    int (*allreduce)(Tensor* tensor, DistReduceOp op, void* ctx);
    int (*broadcast)(Tensor* tensor, int src_rank, void* ctx);
    int (*allgather)(Tensor** output, Tensor* input, void* ctx);
    int (*reduce_scatter)(Tensor* output, Tensor* input, DistReduceOp op, void* ctx);
    int (*barrier)(void* ctx);
    int (*send)(Tensor* tensor, int dst_rank, int tag, void* ctx);
    int (*recv)(Tensor* tensor, int src_rank, int tag, void* ctx);

    DistWork* (*allreduce_async)(Tensor* tensor, DistReduceOp op, void* ctx);
    int (*wait)(DistWork* work);

    int (*init)(void* ctx, int world_size, int rank);
    void (*destroy)(void* ctx);

    void* backend_ctx;
} DistCommOps;

typedef struct DistProcessGroup {
    int rank;
    int world_size;
    DistBackendType backend;
    DistCommOps* ops;
    void* backend_ctx;
    bool initialized;
} DistProcessGroup;

int cml_dist_init(DistBackendType backend, int world_size, int rank);

DistProcessGroup* cml_dist_get_default_group(void);

/**
 * True when @p t is NULL or float32; otherwise logs that @p who only supports float32.
 * @param t (const Tensor*)
 * @param who (const char*)
 * @return (bool)
 */
bool cml_dist_check_f32(const Tensor* t, const char* who);

int cml_dist_get_rank(void);

int cml_dist_get_world_size(void);

bool cml_dist_is_initialized(void);

void cml_dist_destroy(void);

int cml_dist_allreduce(Tensor* tensor, DistReduceOp op);

int cml_dist_broadcast(Tensor* tensor, int src_rank);

int cml_dist_allgather(Tensor** output, Tensor* input);

int cml_dist_barrier(void);

/**
 * Send a tensor to another rank; the receiver must expect the same element count.
 * @param tensor (Tensor*)
 * @param dst_rank (int)
 * @param tag (int) - pairs this send with its recv
 * @return (int) - 0 on success, -1 when there is no process group or send support
 */
int cml_dist_send(Tensor* tensor, int dst_rank, int tag);

int cml_dist_recv(Tensor* tensor, int src_rank, int tag);

DistWork* cml_dist_allreduce_async(Tensor* tensor, DistReduceOp op);

int cml_dist_wait(DistWork* work);

void cml_dist_work_free(DistWork* work);

#ifdef __cplusplus
}
#endif

#endif
