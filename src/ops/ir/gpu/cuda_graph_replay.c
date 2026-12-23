#include "ops/ir/gpu/cuda_graph_replay.h"
#include "core/logging.h"

#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <dlfcn.h>
#define GET_SYM(name) dlsym(lib, #name)
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "alloc/cml_allocator.h"
#define GET_SYM(name) (void*)GetProcAddress((HMODULE)lib, #name)
#else
#define GET_SYM(name) NULL
#endif

#define CUDA_SUCCESS 0
#define CU_STREAM_CAPTURE_MODE_GLOBAL 0

/**
 * Look up the CUDA graph capture functions; -1 if any is missing (needs CUDA 10 or later).
 * @param gb (CMLCUDAGraphBackend*)
 * @return (int)
 */
static int load_graph_symbols(CMLCUDAGraphBackend* gb) {
    if (gb->symbols_loaded)
        return 0;

    void* lib = gb->backend->cuda_lib;
    if (!lib)
        return -1;

    gb->cuStreamBeginCapture = GET_SYM(cuStreamBeginCapture);
    gb->cuStreamEndCapture   = GET_SYM(cuStreamEndCapture);
    gb->cuGraphInstantiate   = GET_SYM(cuGraphInstantiate);
    gb->cuGraphLaunch        = GET_SYM(cuGraphLaunch);
    gb->cuGraphExecDestroy   = GET_SYM(cuGraphExecDestroy);
    gb->cuGraphDestroy       = GET_SYM(cuGraphDestroy);

#undef GET_SYM

    if (!gb->cuStreamBeginCapture || !gb->cuStreamEndCapture || !gb->cuGraphInstantiate ||
        !gb->cuGraphLaunch || !gb->cuGraphExecDestroy || !gb->cuGraphDestroy) {
        LOG_DEBUG("CUDA graph APIs not available (requires CUDA 10+)");
        return -1;
    }

    gb->symbols_loaded = true;
    return 0;
}

/**
 * Create a graph replay wrapper over a CUDA backend; usable even when capture is unavailable.
 * @param backend (CMLCUDABackend*)
 * @return (CMLCUDAGraphBackend*)
 */
CMLCUDAGraphBackend* cml_cuda_graph_backend_create(CMLCUDABackend* backend) {
    if (!backend || !backend->initialized)
        return NULL;

    CMLCUDAGraphBackend* gb = cml_calloc(1, sizeof(CMLCUDAGraphBackend));
    if (!gb)
        return NULL;

    gb->backend = backend;

    if (load_graph_symbols(gb) != 0) {
        LOG_DEBUG("CUDA graph replay not available, falling back to direct launch");
    }

    return gb;
}

/**
 * Free the graph-replay wrapper. Does not own the underlying CUDA backend.
 * @param gb (CMLCUDAGraphBackend*)
 * @return (void)
 */
void cml_cuda_graph_backend_free(CMLCUDAGraphBackend* gb) {
    if (!gb)
        return;
    cml_free(gb);
}

/**
 * Start recording launches on the backend stream into a graph instead of running them.
 * @param gb (CMLCUDAGraphBackend*)
 * @return (int)
 */
int cml_cuda_graph_begin_capture(CMLCUDAGraphBackend* gb) {
    if (!gb || !gb->symbols_loaded)
        return -1;
    if (gb->capture_active)
        return -1;

    CUstream stream = gb->backend->stream;
    if (!stream) {
        LOG_ERROR("CUDA graph capture requires a non-default stream");
        return -1;
    }

    CUresult err = gb->cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuStreamBeginCapture failed with error %d", err);
        return -1;
    }

    gb->capture_active = true;
    return 0;
}

/**
 * Stop recording and store the executable graph in `out`, ready for replay.
 * @param gb (CMLCUDAGraphBackend*)
 * @param out (CMLCapturedGraph*)
 * @return (int)
 */
int cml_cuda_graph_end_capture(CMLCUDAGraphBackend* gb, CMLCapturedGraph* out) {
    if (!gb || !gb->symbols_loaded || !gb->capture_active || !out)
        return -1;

    CUstream stream = gb->backend->stream;
    CUgraph graph   = NULL;

    CUresult err       = gb->cuStreamEndCapture(stream, &graph);
    gb->capture_active = false;

    if (err != CUDA_SUCCESS || !graph) {
        LOG_ERROR("cuStreamEndCapture failed with error %d", err);
        return -1;
    }

    CUgraphExec exec = NULL;
    err              = gb->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
    if (err != CUDA_SUCCESS || !exec) {
        LOG_ERROR("cuGraphInstantiate failed with error %d", err);
        gb->cuGraphDestroy(graph);
        return -1;
    }

    out->backend_graph            = graph;
    out->backend_instance         = exec;
    out->backend_destroy_instance = (int (*)(void*))gb->cuGraphExecDestroy;
    out->backend_destroy_graph    = (int (*)(void*))gb->cuGraphDestroy;
    out->state                    = CML_CAPTURE_READY;
    out->replay_count             = 0;
    out->total_replay_time_ms     = 0;

    return 0;
}

/**
 * Launch a captured graph in one submission and count the replay.
 * @param gb (CMLCUDAGraphBackend*)
 * @param graph (CMLCapturedGraph*)
 * @return (int)
 */
int cml_cuda_graph_replay(CMLCUDAGraphBackend* gb, CMLCapturedGraph* graph) {
    if (!gb || !gb->symbols_loaded || !graph)
        return -1;
    if (graph->state != CML_CAPTURE_READY || !graph->backend_instance)
        return -1;

    CUstream stream = gb->backend->stream;
    CUresult err    = gb->cuGraphLaunch(graph->backend_instance, stream);
    if (err != CUDA_SUCCESS) {
        LOG_ERROR("cuGraphLaunch failed with error %d", err);
        return -1;
    }

    graph->replay_count++;
    return 0;
}

/**
 * Release the GPU resources of a captured graph.
 * @param graph (CMLCapturedGraph*)
 * @return (void)
 */
void cml_cuda_graph_free(CMLCapturedGraph* graph) {
    if (!graph)
        return;

    if (graph->backend_instance && graph->backend_destroy_instance) {
        graph->backend_destroy_instance(graph->backend_instance);
        graph->backend_instance = NULL;
    }
    if (graph->backend_graph && graph->backend_destroy_graph) {
        graph->backend_destroy_graph(graph->backend_graph);
        graph->backend_graph = NULL;
    }
}
