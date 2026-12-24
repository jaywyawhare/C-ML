#ifndef CML_DISTRIBUTED_RING_ALLREDUCE_H
#define CML_DISTRIBUTED_RING_ALLREDUCE_H

#include "distributed/distributed.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLRingExchange CMLRingExchange;

/**
 * Element count of chunk c when count elements are cut into chunk-sized pieces.
 * @param c (int)
 * @param chunk (size_t)
 * @param count (size_t)
 * @return (size_t)
 */
size_t cml_ring_chunk_len(int c, size_t chunk, size_t count);

/**
 * In-place ring all-reduce of count float32 values; 0 on success, -1 on error.
 * @param data (float*)
 * @param count (size_t)
 * @param world_size (int)
 * @param rank (int)
 * @param op (DistReduceOp)
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (int)
 */
int cml_ring_allreduce(float* data, size_t count, int world_size, int rank, DistReduceOp op,
                       DistCommOps* ops, void* ctx);

/**
 * Ring reduce-scatter: this rank's reduced slice ends up at data[rank*chunk, (rank+1)*chunk).
 * @param data (float*) - world_size*chunk values, overwritten
 * @param chunk (size_t) - values per rank
 * @param world_size (int)
 * @param rank (int)
 * @param op (DistReduceOp)
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (int) - 0 on success, -1 on error
 */
int cml_ring_reduce_scatter(float* data, size_t chunk, int world_size, int rank, DistReduceOp op,
                            DistCommOps* ops, void* ctx);

/**
 * Open a ring exchange whose single sender thread serves every step of a collective.
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (CMLRingExchange*)
 */
CMLRingExchange* cml_ring_exchange_open(DistCommOps* ops, void* ctx);

/**
 * Send send_t to the right neighbour while receiving recv_t from the left, matched by tag.
 * @param ex (CMLRingExchange*)
 * @param send_t (Tensor*)
 * @param right (int)
 * @param recv_t (Tensor*)
 * @param left (int)
 * @param tag (int)
 * @return (int)
 */
int cml_ring_exchange(CMLRingExchange* ex, Tensor* send_t, int right, Tensor* recv_t, int left,
                      int tag);

/**
 * Stop the exchange's sender thread and free it.
 * @param ex (CMLRingExchange*)
 * @return (void)
 */
void cml_ring_exchange_close(CMLRingExchange* ex);

#ifdef __cplusplus
}
#endif

#endif
