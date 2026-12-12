#include "ops/ir/hcq.h"
#include "ops/ir/gpu/rocm_backend.h"
#include "core/logging.h"
#include "alloc/cml_allocator.h"

#ifdef __linux__

typedef struct {
    CMLROCmBackend* backend;
    uint64_t submit_count;
    int refs;
} ROCmQueueData;

typedef struct {
    ROCmQueueData* owner;
    void* event;
} ROCmSignalData;

/**
 * Drop one reference to queue data, freeing the backend with the last one.
 * @param qd (ROCmQueueData*)
 * @return (void)
 */
static void queue_data_release(ROCmQueueData* qd) {
    if (!qd || --qd->refs > 0)
        return;
    cml_rocm_backend_free(qd->backend);
    cml_free(qd);
}

/**
 * Destroy a signal's event through the backend that created it and drop that backend.
 * @param sd (ROCmSignalData*)
 * @return (void)
 */
static void signal_detach(ROCmSignalData* sd) {
    if (sd->event && sd->owner && sd->owner->backend->hipEventDestroy)
        sd->owner->backend->hipEventDestroy(sd->event);
    sd->event = NULL;
    queue_data_release(sd->owner);
    sd->owner = NULL;
}

/**
 * Unwrap the ROCm backend stored in a queue's native handle (NULL-safe).
 * @param queue (CMLHCQQueue*)
 * @return (CMLROCmBackend*)
 */
static CMLROCmBackend* rocm_backend_of(CMLHCQQueue* queue) {
    ROCmQueueData* qd = (ROCmQueueData*)(queue ? queue->native_handle : NULL);
    return qd ? qd->backend : NULL;
}

/**
 * Public accessor so tests can reach the backend behind a queue (e.g. the
 * HIP mock driver's journal checks).
 * @param queue (CMLHCQQueue*)
 * @return (CMLROCmBackend*)
 */
CMLROCmBackend* cml_hcq_rocm_queue_backend(CMLHCQQueue* queue) { return rocm_backend_of(queue); }

/**
 * Create and init a ROCm backend and wrap it in a queue (NULL if HIP is absent).
 * @return (CMLHCQQueue*)
 */
CMLHCQQueue* cml_hcq_rocm_queue_create(void) {
    CMLROCmBackend* backend = cml_rocm_backend_create();
    if (!backend)
        return NULL;
    if (cml_rocm_backend_init(backend, 0) != 0) {
        cml_rocm_backend_free(backend);
        return NULL;
    }

    CMLHCQQueue* queue = (CMLHCQQueue*)cml_calloc(1, sizeof(CMLHCQQueue));
    ROCmQueueData* qd  = (ROCmQueueData*)cml_calloc(1, sizeof(ROCmQueueData));
    if (!queue || !qd) {
        cml_free(queue);
        cml_free(qd);
        cml_rocm_backend_free(backend);
        return NULL;
    }

    qd->backend          = backend;
    qd->refs             = 1;
    queue->backend       = CML_HCQ_ROCM;
    queue->native_handle = qd;
    queue->active        = true;
    return queue;
}

/**
 * Free the ROCm backend behind the queue, then the queue wrapper.
 * @param queue (CMLHCQQueue*)
 * @return (void)
 */
void cml_hcq_rocm_queue_destroy(CMLHCQQueue* queue) {
    if (!queue)
        return;
    queue_data_release((ROCmQueueData*)queue->native_handle);
    queue->native_handle = NULL;
    queue->active        = false;
    cml_free(queue);
}

/**
 * Copy the descriptor's geometry into the ROCm kernel and launch it.
 * @param queue (CMLHCQQueue*)
 * @param desc (const CMLHCQKernelDesc*)
 * @return (int)
 */
int cml_hcq_rocm_submit_kernel(CMLHCQQueue* queue, const CMLHCQKernelDesc* desc) {
    if (!queue || !desc || !desc->compiled_kernel)
        return -1;
    CMLROCmBackend* backend = rocm_backend_of(queue);
    if (!backend)
        return -1;

    CMLROCmKernel* kernel = (CMLROCmKernel*)desc->compiled_kernel;
    for (int i = 0; i < 3; i++) {
        kernel->grid_dim[i]  = (int)desc->grid[i];
        kernel->block_dim[i] = (int)desc->block[i];
    }

    int rc = cml_rocm_launch_kernel(backend, kernel, desc->args, desc->num_args);
    if (rc == 0)
        ((ROCmQueueData*)queue->native_handle)->submit_count++;
    return rc;
}

/**
 * Host-to-device copy delegated to the ROCm backend.
 * @param queue (CMLHCQQueue*)
 * @param dst (void*)
 * @param src (const void*)
 * @param bytes (size_t)
 * @return (int)
 */
int cml_hcq_rocm_memcpy_h2d(CMLHCQQueue* queue, void* dst, const void* src, size_t bytes) {
    if (!queue || !dst || !src || bytes == 0)
        return -1;
    return cml_rocm_memcpy_h2d(rocm_backend_of(queue), dst, src, bytes);
}

/**
 * Device-to-host copy delegated to the ROCm backend.
 * @param queue (CMLHCQQueue*)
 * @param dst (void*)
 * @param src (const void*)
 * @param bytes (size_t)
 * @return (int)
 */
int cml_hcq_rocm_memcpy_d2h(CMLHCQQueue* queue, void* dst, const void* src, size_t bytes) {
    if (!queue || !dst || !src || bytes == 0)
        return -1;
    return cml_rocm_memcpy_d2h(rocm_backend_of(queue), dst, (void*)(uintptr_t)src, bytes);
}

/**
 * Block until the ROCm stream drains.
 * @param queue (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_rocm_queue_synchronize(CMLHCQQueue* queue) {
    return cml_rocm_synchronize(rocm_backend_of(queue));
}

/**
 * Allocate a ROCm signal; the HIP event is created lazily on first record.
 * @return (CMLHCQSignal*)
 */
CMLHCQSignal* cml_hcq_rocm_signal_create(void) {
    CMLHCQSignal* signal = (CMLHCQSignal*)cml_calloc(1, sizeof(CMLHCQSignal));
    ROCmSignalData* sd   = (ROCmSignalData*)cml_calloc(1, sizeof(ROCmSignalData));
    if (!signal || !sd) {
        cml_free(signal);
        cml_free(sd);
        return NULL;
    }
    signal->backend       = CML_HCQ_ROCM;
    signal->native_handle = sd;
    signal->signaled      = false;
    return signal;
}

/**
 * Destroy the HIP event (if any) and free the signal wrapper.
 * @param signal (CMLHCQSignal*)
 * @return (void)
 */
void cml_hcq_rocm_signal_destroy(CMLHCQSignal* signal) {
    if (!signal)
        return;
    ROCmSignalData* sd = (ROCmSignalData*)signal->native_handle;
    if (sd) {
        signal_detach(sd);
        cml_free(sd);
    }
    signal->native_handle = NULL;
    cml_free(signal);
}

/**
 * Record a HIP event into the stream, or synchronize if events are unavailable.
 * @param queue (CMLHCQQueue*)
 * @param signal (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_rocm_signal_record(CMLHCQQueue* queue, CMLHCQSignal* signal) {
    if (!queue || !signal)
        return -1;
    ROCmQueueData* qd       = (ROCmQueueData*)queue->native_handle;
    CMLROCmBackend* backend = qd ? qd->backend : NULL;
    ROCmSignalData* sd      = (ROCmSignalData*)signal->native_handle;
    if (!backend || !sd)
        return -1;

    if (sd->owner != qd) {
        signal_detach(sd);
        sd->owner = qd;
        qd->refs++;
    }
    if (backend->hipEventCreate && backend->hipEventRecord && !sd->event) {
        void* ev = NULL;
        if (backend->hipEventCreate(&ev) == 0)
            sd->event = ev;
        else
            LOG_WARNING("ROCm HCQ: hipEventCreate failed; using sync semantics");
    }

    if (sd->event) {
        if (backend->hipEventRecord(sd->event, backend->stream) != 0)
            return -1;
        signal->signaled = false;
    } else {
        if (cml_rocm_synchronize(backend) != 0)
            return -1;
        signal->signaled = true;
    }
    signal->timeline_value++;
    return 0;
}

/**
 * Order the queue after the signal: free on the stream that recorded it, otherwise block the
 * host on its event, since every ROCm queue owns a separate backend and stream.
 * @param queue (CMLHCQQueue*)
 * @param signal (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_rocm_queue_wait(CMLHCQQueue* queue, CMLHCQSignal* signal) {
    if (!queue || !signal)
        return -1;
    ROCmSignalData* sd = (ROCmSignalData*)signal->native_handle;
    if (!sd || signal->signaled || !sd->event || sd->owner->backend == rocm_backend_of(queue))
        return 0;
    if (!sd->owner->backend->hipEventSynchronize ||
        sd->owner->backend->hipEventSynchronize(sd->event) != 0)
        return -1;
    signal->signaled = true;
    return 0;
}

/**
 * Block the host on the recorded HIP event (no timeout support in HIP).
 * @param signal (CMLHCQSignal*)
 * @param timeout_ms (uint64_t)
 * @return (int)
 */
int cml_hcq_rocm_signal_wait_cpu(CMLHCQSignal* signal, uint64_t timeout_ms) {
    (void)timeout_ms;
    if (!signal)
        return -1;
    ROCmSignalData* sd = (ROCmSignalData*)signal->native_handle;
    if (!sd)
        return -1;
    if (signal->signaled)
        return 0;
    if (!sd->event || !sd->owner->backend->hipEventSynchronize)
        return -1;

    if (sd->owner->backend->hipEventSynchronize(sd->event) != 0)
        return -1;
    signal->signaled = true;
    return 0;
}

#else

/**
 * Stub: ROCm is Linux-only, so no queue can be created.
 * @return (CMLHCQQueue*)
 */
CMLHCQQueue* cml_hcq_rocm_queue_create(void) { return NULL; }
/**
 * Stub: nothing to tear down off Linux.
 * @param q (CMLHCQQueue*)
 * @return (void)
 */
void cml_hcq_rocm_queue_destroy(CMLHCQQueue* q) { (void)q; }

/**
 * Stub: kernel submission unavailable off Linux.
 * @param q (CMLHCQQueue*)
 * @param d (const CMLHCQKernelDesc*)
 * @return (int)
 */
int cml_hcq_rocm_submit_kernel(CMLHCQQueue* q, const CMLHCQKernelDesc* d) {
    (void)q;
    (void)d;
    return -1;
}

/**
 * Stub: H2D copy unavailable off Linux.
 * @param q (CMLHCQQueue*)
 * @param d (void*)
 * @param s (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_hcq_rocm_memcpy_h2d(CMLHCQQueue* q, void* d, const void* s, size_t n) {
    (void)q;
    (void)d;
    (void)s;
    (void)n;
    return -1;
}

/**
 * Stub: D2H copy unavailable off Linux.
 * @param q (CMLHCQQueue*)
 * @param d (void*)
 * @param s (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_hcq_rocm_memcpy_d2h(CMLHCQQueue* q, void* d, const void* s, size_t n) {
    (void)q;
    (void)d;
    (void)s;
    (void)n;
    return -1;
}

/**
 * Stub: no ROCm off Linux, so no signal can be created.
 * @return (CMLHCQSignal*)
 */
CMLHCQSignal* cml_hcq_rocm_signal_create(void) { return NULL; }
/**
 * Stub: nothing to free off Linux.
 * @param s (CMLHCQSignal*)
 * @return (void)
 */
void cml_hcq_rocm_signal_destroy(CMLHCQSignal* s) { (void)s; }

/**
 * Stub: signal recording unavailable off Linux.
 * @param q (CMLHCQQueue*)
 * @param s (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_rocm_signal_record(CMLHCQQueue* q, CMLHCQSignal* s) {
    (void)q;
    (void)s;
    return -1;
}

/**
 * Stub: queue wait unavailable off Linux.
 * @param q (CMLHCQQueue*)
 * @param s (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_rocm_queue_wait(CMLHCQQueue* q, CMLHCQSignal* s) {
    (void)q;
    (void)s;
    return -1;
}

/**
 * Stub: host wait unavailable off Linux.
 * @param s (CMLHCQSignal*)
 * @param t (uint64_t)
 * @return (int)
 */
int cml_hcq_rocm_signal_wait_cpu(CMLHCQSignal* s, uint64_t t) {
    (void)s;
    (void)t;
    return -1;
}

/**
 * Stub: nothing to synchronize off Linux.
 * @param q (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_rocm_queue_synchronize(CMLHCQQueue* q) {
    (void)q;
    return -1;
}

#endif
