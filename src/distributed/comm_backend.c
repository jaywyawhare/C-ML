#include "distributed/comm_backend.h"
#include "distributed/distributed.h"
#include "core/logging.h"
#include <stdlib.h>
#include "alloc/cml_allocator.h"

/**
 * Destroy a communication backend and free its ops table; NULL ops is ignored.
 * @param ops (DistCommOps*)
 * @param backend_ctx (void*)
 * @return (void)
 */
void cml_dist_free_backend(DistCommOps* ops, void* backend_ctx) {
    if (!ops)
        return;

    if (ops->destroy)
        ops->destroy(backend_ctx);

    cml_free(ops);
}

/**
 * Human-readable name for a backend type; "Unknown" for unrecognized values.
 * @param type (DistBackendType)
 * @return (const char*)
 */
const char* cml_dist_backend_name(DistBackendType type) {
    switch (type) {
    case DIST_BACKEND_NCCL:
        return "NCCL";
    case DIST_BACKEND_MPI:
        return "MPI";
    case DIST_BACKEND_GLOO:
        return "Gloo";
    default:
        return "Unknown";
    }
}
