#include "distributed/distributed.h"
#include "distributed/comm_backend.h"
#include "core/logging.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include "alloc/cml_allocator.h"

static DistProcessGroup* g_default_group = NULL;
static pthread_mutex_t g_dist_mutex      = PTHREAD_MUTEX_INITIALIZER;

/**
 * Initialize the default process group and backend, falling back to Gloo; return -1 on failure.
 * @param backend (DistBackendType)
 * @param world_size (int)
 * @param rank (int)
 * @return (int)
 */
int cml_dist_init(DistBackendType backend, int world_size, int rank) {
    pthread_mutex_lock(&g_dist_mutex);

    if (g_default_group && g_default_group->initialized) {
        LOG_WARNING("Distributed already initialized");
        pthread_mutex_unlock(&g_dist_mutex);
        return 0;
    }

    if (world_size < 0) {
        const char* ws_env = getenv("WORLD_SIZE");
        world_size         = ws_env ? atoi(ws_env) : 1;
    }

    if (rank < 0) {
        const char* rank_env = getenv("RANK");
        if (!rank_env)
            rank_env = getenv("LOCAL_RANK");
        rank = rank_env ? atoi(rank_env) : 0;
    }

    if (world_size < 1) {
        LOG_ERROR("Distributed init: invalid world_size=%d (must be >= 1)", world_size);
        pthread_mutex_unlock(&g_dist_mutex);
        return -1;
    }
    if (rank < 0 || rank >= world_size) {
        LOG_ERROR("Distributed init: invalid rank=%d for world_size=%d", rank, world_size);
        pthread_mutex_unlock(&g_dist_mutex);
        return -1;
    }

    g_default_group = cml_calloc(1, sizeof(DistProcessGroup));
    if (!g_default_group) {
        pthread_mutex_unlock(&g_dist_mutex);
        return -1;
    }

    g_default_group->rank       = rank;
    g_default_group->world_size = world_size;
    g_default_group->backend    = backend;

    DistCommOps* ops = NULL;
    switch (backend) {
    case DIST_BACKEND_NCCL:
        ops = cml_dist_create_nccl_backend();
        if (!ops) {
            LOG_WARNING("NCCL unavailable, falling back to Gloo");
            ops                      = cml_dist_create_gloo_backend();
            g_default_group->backend = DIST_BACKEND_GLOO;
        }
        break;
    case DIST_BACKEND_MPI:
        ops = cml_dist_create_mpi_backend();
        if (!ops) {
            LOG_WARNING("MPI unavailable, falling back to Gloo");
            ops                      = cml_dist_create_gloo_backend();
            g_default_group->backend = DIST_BACKEND_GLOO;
        }
        break;
    case DIST_BACKEND_GLOO:
    default:
        ops = cml_dist_create_gloo_backend();
        break;
    }

    if (!ops) {
        LOG_ERROR("Failed to create any communication backend");
        cml_free(g_default_group);
        g_default_group = NULL;
        pthread_mutex_unlock(&g_dist_mutex);
        return -1;
    }

    g_default_group->ops = ops;

    g_default_group->backend_ctx = ops->backend_ctx;

    if (ops->init) {
        int result = ops->init(ops->backend_ctx, world_size, rank);
        if (result != 0) {
            LOG_ERROR("Backend initialization failed");
            cml_dist_free_backend(ops, g_default_group->backend_ctx);
            cml_free(g_default_group);
            g_default_group = NULL;
            pthread_mutex_unlock(&g_dist_mutex);
            return -1;
        }
    }

    g_default_group->initialized = true;

    LOG_INFO("Distributed initialized: rank %d/%d, backend %s", rank, world_size,
             backend == DIST_BACKEND_NCCL  ? "NCCL"
             : backend == DIST_BACKEND_MPI ? "MPI"
                                           : "Gloo");

    pthread_mutex_unlock(&g_dist_mutex);
    return 0;
}

/**
 * The default process group, or NULL if cml_dist_init has not run.
 * @return (DistProcessGroup*)
 */
DistProcessGroup* cml_dist_get_default_group(void) { return g_default_group; }

/**
 * This process's rank, or 0 when distributed is uninitialized.
 * @return (int)
 */
int cml_dist_get_rank(void) { return g_default_group ? g_default_group->rank : 0; }

/**
 * The group's world size, or 1 when distributed is uninitialized.
 * @return (int)
 */
int cml_dist_get_world_size(void) { return g_default_group ? g_default_group->world_size : 1; }

/**
 * True once a default group exists and its backend has been initialized.
 * @return (bool)
 */
bool cml_dist_is_initialized(void) { return g_default_group && g_default_group->initialized; }

/**
 * Destroy the backend and the default process group; does nothing if not initialized.
 * @return (void)
 */
void cml_dist_destroy(void) {
    pthread_mutex_lock(&g_dist_mutex);

    if (!g_default_group) {
        pthread_mutex_unlock(&g_dist_mutex);
        return;
    }

    if (g_default_group->ops)
        cml_dist_free_backend(g_default_group->ops, g_default_group->backend_ctx);

    cml_free(g_default_group);
    g_default_group = NULL;

    pthread_mutex_unlock(&g_dist_mutex);
    LOG_INFO("Distributed destroyed");
}

/**
 * Reduce a tensor in place across all ranks; 0 on success, -1 if uninitialized or unsupported.
 * @param tensor (Tensor*)
 * @param op (DistReduceOp)
 * @return (int)
 */
int cml_dist_allreduce(Tensor* tensor, DistReduceOp op) {
    if (!g_default_group || !g_default_group->initialized) {
        LOG_ERROR("Distributed not initialized");
        return -1;
    }
    if (!g_default_group->ops->allreduce || tensor_before_write(tensor) != 0)
        return -1;
    return g_default_group->ops->allreduce(tensor, op, g_default_group->backend_ctx);
}

/**
 * Broadcast a tensor in place from src_rank; -1 if uninitialized or unsupported.
 * @param tensor (Tensor*)
 * @param src_rank (int)
 * @return (int)
 */
int cml_dist_broadcast(Tensor* tensor, int src_rank) {
    if (!g_default_group || !g_default_group->initialized)
        return -1;
    if (!g_default_group->ops->broadcast || tensor_before_write(tensor) != 0)
        return -1;
    return g_default_group->ops->broadcast(tensor, src_rank, g_default_group->backend_ctx);
}

/**
 * Gather every rank's input on all ranks; -1 if uninitialized or unsupported.
 * @param output (Tensor**) - one tensor per rank
 * @param input (Tensor*)
 * @return (int)
 */
int cml_dist_allgather(Tensor** output, Tensor* input) {
    if (!g_default_group || !g_default_group->initialized)
        return -1;
    if (!g_default_group->ops->allgather)
        return -1;

    return g_default_group->ops->allgather(output, input, g_default_group->backend_ctx);
}

/**
 * Wait until all ranks arrive; 0 if the backend has no barrier, -1 if uninitialized.
 * @return (int)
 */
int cml_dist_barrier(void) {
    if (!g_default_group || !g_default_group->initialized)
        return -1;
    if (!g_default_group->ops->barrier)
        return 0;

    return g_default_group->ops->barrier(g_default_group->backend_ctx);
}

/**
 * Send a tensor to dst_rank; -1 if uninitialized or unsupported.
 * @param tensor (Tensor*)
 * @param dst_rank (int)
 * @param tag (int)
 * @return (int)
 */
int cml_dist_send(Tensor* tensor, int dst_rank, int tag) {
    if (!g_default_group || !g_default_group->initialized)
        return -1;
    if (!g_default_group->ops->send)
        return -1;
    return g_default_group->ops->send(tensor, dst_rank, tag, g_default_group->backend_ctx);
}

/**
 * Receive a tensor from src_rank; -1 if uninitialized or unsupported.
 * @param tensor (Tensor*)
 * @param src_rank (int)
 * @param tag (int)
 * @return (int)
 */
int cml_dist_recv(Tensor* tensor, int src_rank, int tag) {
    if (!g_default_group || !g_default_group->initialized)
        return -1;
    if (!g_default_group->ops->recv || tensor_before_write(tensor) != 0)
        return -1;
    return g_default_group->ops->recv(tensor, src_rank, tag, g_default_group->backend_ctx);
}

/**
 * Start a non-blocking all-reduce and return its work handle, or NULL on failure.
 * @param tensor (Tensor*)
 * @param op (DistReduceOp)
 * @return (DistWork*)
 */
DistWork* cml_dist_allreduce_async(Tensor* tensor, DistReduceOp op) {
    if (!g_default_group || !g_default_group->initialized)
        return NULL;
    if (!g_default_group->ops->allreduce_async) {
        int rc         = cml_dist_allreduce(tensor, op);
        DistWork* work = cml_calloc(1, sizeof(DistWork));
        if (work) {
            work->completed  = true;
            work->error_code = rc;
        }
        return work;
    }

    return g_default_group->ops->allreduce_async(tensor, op, g_default_group->backend_ctx);
}

/**
 * Wait for an async operation to finish and return its error code; -1 if work is NULL.
 * @param work (DistWork*)
 * @return (int)
 */
int cml_dist_wait(DistWork* work) {
    if (!work)
        return -1;
    if (work->completed)
        return work->error_code;

    if (g_default_group && g_default_group->ops->wait)
        return g_default_group->ops->wait(work);

    return -1;
}

/**
 * Release a DistWork handle and its backend-internal state.
 * @param work (DistWork*)
 * @return (void)
 */
void cml_dist_work_free(DistWork* work) {
    if (!work)
        return;
    cml_free(work->internal);
    cml_free(work);
}

/**
 * True when @p t is NULL or float32; otherwise logs that @p who only supports float32.
 * @param t (const Tensor*)
 * @param who (const char*)
 * @return (bool)
 */
bool cml_dist_check_f32(const Tensor* t, const char* who) {
    if (!t || t->dtype == DTYPE_FLOAT32)
        return true;
    LOG_ERROR("%s: dtype %d is not supported (float32 only)", who, (int)t->dtype);
    return false;
}
