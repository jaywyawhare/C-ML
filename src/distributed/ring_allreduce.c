#include "distributed/ring_allreduce.h"
#include "tensor/tensor.h"
#include <limits.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "alloc/cml_allocator.h"

enum { RING_IDLE, RING_PENDING, RING_DONE, RING_QUIT };

struct CMLRingExchange {
    DistCommOps* ops;
    void* ctx;
    bool threaded;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int state;
    Tensor* send_t;
    int peer;
    int tag;
    int rc;
};

/** @brief Persistent sender loop: waits for a posted send, runs it, and reports its result.
 * @param arg (void*)
 * @return (void*)
 */
static void* ring_sender_main(void* arg) {
    CMLRingExchange* ex = (CMLRingExchange*)arg;
    pthread_mutex_lock(&ex->mu);
    for (;;) {
        while (ex->state != RING_PENDING && ex->state != RING_QUIT)
            pthread_cond_wait(&ex->cv, &ex->mu);
        if (ex->state == RING_QUIT)
            break;
        Tensor* t = ex->send_t;
        int peer = ex->peer, tag = ex->tag;
        pthread_mutex_unlock(&ex->mu);
        int rc = ex->ops->send(t, peer, tag, ex->ctx);
        pthread_mutex_lock(&ex->mu);
        ex->rc    = rc;
        ex->state = RING_DONE;
        pthread_cond_broadcast(&ex->cv);
    }
    pthread_mutex_unlock(&ex->mu);
    return NULL;
}

/** @brief Open a ring exchange whose one sender thread serves every step of a collective.
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (CMLRingExchange*)
 */
CMLRingExchange* cml_ring_exchange_open(DistCommOps* ops, void* ctx) {
    if (!ops || !ops->send || !ops->recv)
        return NULL;
    CMLRingExchange* ex = (CMLRingExchange*)cml_calloc(1, sizeof(CMLRingExchange));
    if (!ex)
        return NULL;
    ex->ops   = ops;
    ex->ctx   = ctx;
    ex->state = RING_IDLE;
    if (pthread_mutex_init(&ex->mu, NULL) != 0)
        return ex;
    if (pthread_cond_init(&ex->cv, NULL) != 0) {
        pthread_mutex_destroy(&ex->mu);
        return ex;
    }
    if (pthread_create(&ex->th, NULL, ring_sender_main, ex) != 0) {
        pthread_cond_destroy(&ex->cv);
        pthread_mutex_destroy(&ex->mu);
        return ex;
    }
    ex->threaded = true;
    return ex;
}

/** @brief Stop the sender thread and free the exchange.
 * @param ex (CMLRingExchange*)
 * @return (void)
 */
void cml_ring_exchange_close(CMLRingExchange* ex) {
    if (!ex)
        return;
    if (ex->threaded) {
        pthread_mutex_lock(&ex->mu);
        ex->state = RING_QUIT;
        pthread_cond_broadcast(&ex->cv);
        pthread_mutex_unlock(&ex->mu);
        pthread_join(ex->th, NULL);
        pthread_cond_destroy(&ex->cv);
        pthread_mutex_destroy(&ex->mu);
    }
    cml_free(ex);
}

/** @brief Send send_t right while receiving recv_t from the left (serially if no thread).
 * @param ex (CMLRingExchange*)
 * @param send_t (Tensor*)
 * @param right (int)
 * @param recv_t (Tensor*)
 * @param left (int)
 * @param tag (int)
 * @return (int)
 */
int cml_ring_exchange(CMLRingExchange* ex, Tensor* send_t, int right, Tensor* recv_t, int left,
                      int tag) {
    if (!ex)
        return -1;
    if (!ex->threaded) {
        if (ex->ops->send(send_t, right, tag, ex->ctx) != 0)
            return -1;
        return ex->ops->recv(recv_t, left, tag, ex->ctx) != 0 ? -1 : 0;
    }
    pthread_mutex_lock(&ex->mu);
    ex->send_t = send_t;
    ex->peer   = right;
    ex->tag    = tag;
    ex->state  = RING_PENDING;
    pthread_cond_broadcast(&ex->cv);
    pthread_mutex_unlock(&ex->mu);

    int rc = ex->ops->recv(recv_t, left, tag, ex->ctx);

    pthread_mutex_lock(&ex->mu);
    while (ex->state != RING_DONE)
        pthread_cond_wait(&ex->cv, &ex->mu);
    int send_rc = ex->rc;
    ex->state   = RING_IDLE;
    pthread_mutex_unlock(&ex->mu);
    return (rc != 0 || send_rc != 0) ? -1 : 0;
}

/** @brief Fold src into dst element-wise (sum and avg accumulate; avg is scaled once later).
 * @param dst (float*)
 * @param src (const float*)
 * @param n (size_t)
 * @param op (DistReduceOp)
 * @return (void)
 */
static void apply_reduce_op(float* dst, const float* src, size_t n, DistReduceOp op) {
    switch (op) {
    case DIST_REDUCE_SUM:
    case DIST_REDUCE_AVG:
        for (size_t i = 0; i < n; i++)
            dst[i] += src[i];
        break;
    case DIST_REDUCE_PRODUCT:
        for (size_t i = 0; i < n; i++)
            dst[i] *= src[i];
        break;
    case DIST_REDUCE_MAX:
        for (size_t i = 0; i < n; i++)
            dst[i] = src[i] > dst[i] ? src[i] : dst[i];
        break;
    case DIST_REDUCE_MIN:
        for (size_t i = 0; i < n; i++)
            dst[i] = src[i] < dst[i] ? src[i] : dst[i];
        break;
    }
}

/** @brief Point a stack tensor header at count floats starting at data.
 * @param t (Tensor*)
 * @param shape (int*)
 * @param data (float*)
 * @param count (size_t)
 * @return (void)
 */
static void ring_view(Tensor* t, int* shape, float* data, size_t count) {
    memset(t, 0, sizeof(*t));
    shape[0] = (int)count;
    t->data  = data;
    t->numel = count;
    t->ndim  = 1;
    t->shape = shape;
    t->dtype = DTYPE_FLOAT32;
}

/** @brief Element count of chunk c when count floats are cut into chunk-sized pieces.
 * @param c (int)
 * @param chunk (size_t)
 * @param count (size_t)
 * @return (size_t)
 */
static size_t chunk_len(int c, size_t chunk, size_t count) {
    size_t off = (size_t)c * chunk;
    return off >= count ? 0 : (count - off < chunk ? count - off : chunk);
}

/** @brief Ring reduce-scatter phase: afterwards this rank holds the fully reduced chunk
 * (rank + 1 + shift) mod world_size.
 * @param ex (CMLRingExchange*)
 * @param data (float*)
 * @param count (size_t)
 * @param chunk (size_t)
 * @param world_size (int)
 * @param rank (int)
 * @param shift (int)
 * @param op (DistReduceOp)
 * @param recv_buf (float*)
 * @return (int)
 */
static int ring_reduce_phase(CMLRingExchange* ex, float* data, size_t count, size_t chunk,
                             int world_size, int rank, int shift, DistReduceOp op,
                             float* recv_buf) {
    int left  = (rank - 1 + world_size) % world_size;
    int right = (rank + 1) % world_size;
    int send_shape[1], recv_shape[1];
    for (int step = 0; step < world_size - 1; step++) {
        int sc    = ((rank - step + shift) % world_size + world_size) % world_size;
        int rc    = ((rank - step - 1 + shift) % world_size + world_size) % world_size;
        size_t sn = chunk_len(sc, chunk, count), rn = chunk_len(rc, chunk, count);
        Tensor st, rt;
        ring_view(&st, send_shape, data + (size_t)sc * chunk, sn);
        ring_view(&rt, recv_shape, recv_buf, rn);
        if (cml_ring_exchange(ex, &st, right, &rt, left, step) != 0)
            return -1;
        apply_reduce_op(data + (size_t)rc * chunk, recv_buf, rn, op);
    }
    return 0;
}

/** @brief Validate collective arguments and open an exchange; NULL when they are invalid.
 * @param data (const float*)
 * @param chunk (size_t)
 * @param world_size (int)
 * @param rank (int)
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (CMLRingExchange*)
 */
static CMLRingExchange* ring_open_checked(const float* data, size_t chunk, int world_size, int rank,
                                          DistCommOps* ops, void* ctx) {
    if (!data || !ops || world_size < 2 || rank < 0 || rank >= world_size || chunk > INT_MAX)
        return NULL;
    return cml_ring_exchange_open(ops, ctx);
}

/** @brief In-place ring all-reduce of count float32 values (reduce-scatter then all-gather).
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
                       DistCommOps* ops, void* ctx) {
    if (data && world_size == 1 && rank == 0)
        return 0;
    size_t chunk = world_size > 0 ? (count + (size_t)world_size - 1) / (size_t)world_size : 0;
    CMLRingExchange* ex = ring_open_checked(data, chunk, world_size, rank, ops, ctx);
    if (!ex)
        return -1;
    float* recv_buf = (float*)cml_malloc((chunk ? chunk : 1) * sizeof(float));
    int rc = recv_buf ? ring_reduce_phase(ex, data, count, chunk, world_size, rank, 0, op, recv_buf)
                      : -1;

    int left  = (rank - 1 + world_size) % world_size;
    int right = (rank + 1) % world_size;
    int send_shape[1], recv_shape[1];
    for (int step = 0; rc == 0 && step < world_size - 1; step++) {
        int sc       = (rank - step + 1 + world_size) % world_size;
        int rc_chunk = (rank - step + world_size) % world_size;
        Tensor st, rt;
        ring_view(&st, send_shape, data + (size_t)sc * chunk, chunk_len(sc, chunk, count));
        ring_view(&rt, recv_shape, data + (size_t)rc_chunk * chunk,
                  chunk_len(rc_chunk, chunk, count));
        rc = cml_ring_exchange(ex, &st, right, &rt, left, world_size + step);
    }
    cml_ring_exchange_close(ex);
    cml_free(recv_buf);
    if (rc != 0)
        return -1;

    if (op == DIST_REDUCE_AVG) {
        float scale = 1.0f / (float)world_size;
        for (size_t i = 0; i < count; i++)
            data[i] *= scale;
    }
    return 0;
}

/** @brief Ring reduce-scatter of world_size*chunk float32 values; on success data[rank*chunk,
 * (rank+1)*chunk) holds this rank's reduced slice (other slices hold partial sums).
 * @param data (float*)
 * @param chunk (size_t)
 * @param world_size (int)
 * @param rank (int)
 * @param op (DistReduceOp)
 * @param ops (DistCommOps*)
 * @param ctx (void*)
 * @return (int)
 */
int cml_ring_reduce_scatter(float* data, size_t chunk, int world_size, int rank, DistReduceOp op,
                            DistCommOps* ops, void* ctx) {
    if (data && world_size == 1 && rank == 0)
        return 0;
    CMLRingExchange* ex = ring_open_checked(data, chunk, world_size, rank, ops, ctx);
    if (!ex)
        return -1;
    float* recv_buf = (float*)cml_malloc((chunk ? chunk : 1) * sizeof(float));
    int rc = recv_buf ? ring_reduce_phase(ex, data, chunk * (size_t)world_size, chunk, world_size,
                                          rank, -1, op, recv_buf)
                      : -1;
    cml_ring_exchange_close(ex);
    cml_free(recv_buf);
    if (rc != 0)
        return -1;
    if (op == DIST_REDUCE_AVG) {
        float* mine = data + (size_t)rank * chunk;
        float scale = 1.0f / (float)world_size;
        for (size_t i = 0; i < chunk; i++)
            mine[i] *= scale;
    }
    return 0;
}
