#ifndef CML_DISTRIBUTED_RING_ALLREDUCE_H
#define CML_DISTRIBUTED_RING_ALLREDUCE_H

#include "distributed/distributed.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int cml_ring_allreduce(float* data, size_t count, int world_size, int rank, DistReduceOp op,
                       DistCommOps* ops, void* ctx);

/**
 * Send send_t to the right neighbour while receiving recv_t from the left, matched by tag.
 * @param ops (DistCommOps*)
 * @param send_t (Tensor*)
 * @param right (int)
 * @param recv_t (Tensor*)
 * @param left (int)
 * @param tag (int)
 * @param ctx (void*)
 * @return (int)
 */
int cml_ring_sendrecv(DistCommOps* ops, Tensor* send_t, int right, Tensor* recv_t, int left,
                      int tag, void* ctx);

#ifdef __cplusplus
}
#endif

#endif
