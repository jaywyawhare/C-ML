#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ops/ir/hcq.h"
#include "core/logging.h"

#ifdef CML_HAS_AM_DRIVER

#include "ops/ir/gpu/am_driver.h"
#include "alloc/cml_allocator.h"

#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

extern CMLAMDriver* cml_dispatch_get_am_driver(void);

/**
 * Build the AQL barrier-AND packet header (type, barrier bit, fence scopes).
 * @return (uint16_t)
 */
static uint16_t am_barrier_header(void) {
    uint16_t header = (2 << 0) | (1 << 8) | (3 << 9) | (3 << 11);
    return header;
}

/**
 * Bind the queue to the AM driver's shared AQL ring.
 * @param queue (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_am_queue_init(CMLHCQQueue* queue) {
    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized) {
        LOG_ERROR("AM HCQ: no AM driver available");
        return -1;
    }

    queue->native_handle = &drv->aql_queue;
    queue->active        = true;
    return 0;
}

/**
 * Detach the queue from the shared ring (the ring itself is driver-owned).
 * @param queue (CMLHCQQueue*)
 * @return (void)
 */
void cml_hcq_am_queue_destroy(CMLHCQQueue* queue) {
    if (!queue)
        return;
    queue->native_handle = NULL;
    queue->active        = false;
}

/**
 * Launch a compiled AM kernel with the descriptor's grid/block geometry.
 * @param queue (CMLHCQQueue*)
 * @param desc (const CMLHCQKernelDesc*)
 * @return (int)
 */
int cml_hcq_am_submit_kernel(CMLHCQQueue* queue, const CMLHCQKernelDesc* desc) {
    if (!queue || !desc)
        return -1;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized)
        return -1;

    CMLAMKernel* kernel = (CMLAMKernel*)desc->compiled_kernel;
    if (!kernel)
        return -1;

    uint32_t grid[3]  = {(uint32_t)desc->grid[0], (uint32_t)desc->grid[1], (uint32_t)desc->grid[2]};
    uint32_t block[3] = {(uint32_t)desc->block[0], (uint32_t)desc->block[1],
                         (uint32_t)desc->block[2]};

    if (desc->num_args < 0 || (desc->num_args > 0 && !desc->args))
        return -1;
    uint64_t* kernarg = NULL;
    if (desc->num_args > 0) {
        kernarg = cml_calloc((size_t)desc->num_args, sizeof(uint64_t));
        if (!kernarg)
            return -1;
        for (int i = 0; i < desc->num_args; i++)
            if (desc->args[i])
                memcpy(&kernarg[i], desc->args[i], sizeof(uint64_t));
    }
    int ret = cml_am_kernel_launch(drv, kernel, grid, block, kernarg,
                                   (uint32_t)((size_t)desc->num_args * sizeof(uint64_t)));
    cml_free(kernarg);
    return ret;
}

/**
 * H2D copy via a GTT staging buffer and SDMA engine (requires SDMA support).
 * @param queue (CMLHCQQueue*)
 * @param dst (void*)
 * @param src (const void*)
 * @param bytes (size_t)
 * @return (int)
 */
int cml_hcq_am_memcpy_h2d(CMLHCQQueue* queue, void* dst, const void* src, size_t bytes) {
    (void)queue;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized) {
        LOG_ERROR("AM HCQ: no AM driver for memcpy H2D");
        return -1;
    }

    if (drv->has_sdma) {
        CMLAMBuffer* staging = cml_am_buffer_create(drv, bytes, false);
        if (!staging)
            return -1;

        memcpy(staging->cpu_addr, src, bytes);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);

        uint64_t dst_va = (uint64_t)(uintptr_t)dst;
        int ret         = cml_am_sdma_copy(drv, dst_va, staging->gpu_va, bytes);
        if (ret == 0)
            ret = cml_am_sdma_synchronize(drv);

        cml_am_buffer_free(drv, staging);
        return ret;
    }

    return -1;
}

/**
 * D2H copy via SDMA into a GTT staging buffer, then memcpy to host.
 * @param queue (CMLHCQQueue*)
 * @param dst (void*)
 * @param src (const void*)
 * @param bytes (size_t)
 * @return (int)
 */
int cml_hcq_am_memcpy_d2h(CMLHCQQueue* queue, void* dst, const void* src, size_t bytes) {
    (void)queue;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized) {
        LOG_ERROR("AM HCQ: no AM driver for memcpy D2H");
        return -1;
    }

    if (drv->has_sdma) {
        CMLAMBuffer* staging = cml_am_buffer_create(drv, bytes, false);
        if (!staging)
            return -1;

        uint64_t src_va = (uint64_t)(uintptr_t)src;
        int ret         = cml_am_sdma_copy(drv, staging->gpu_va, src_va, bytes);
        if (ret == 0)
            ret = cml_am_sdma_synchronize(drv);

        if (ret == 0) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            memcpy(dst, staging->cpu_addr, bytes);
        }

        cml_am_buffer_free(drv, staging);
        return ret;
    }

    return -1;
}

/**
 * Create an AM signal, falling back to the shared driver signal on failure.
 * @param signal (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_signal_create(CMLHCQSignal* signal) {
    if (!signal)
        return -1;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized) {
        LOG_ERROR("AM HCQ: no AM driver for signal_create");
        return -1;
    }

    CMLAMSignal* am_sig = cml_am_signal_create(drv, 0);
    if (!am_sig) {
        signal->native_handle  = (void*)drv->signal;
        signal->timeline_value = drv->signal_value;
        signal->signaled       = false;
        return 0;
    }

    signal->native_handle  = am_sig;
    signal->timeline_value = 0;
    signal->signaled       = false;
    return 0;
}

/**
 * Free a per-signal AM handle; never frees the shared driver signal.
 * @param signal (CMLHCQSignal*)
 * @return (void)
 */
void cml_hcq_am_signal_destroy(CMLHCQSignal* signal) {
    if (!signal)
        return;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv) {
        signal->native_handle = NULL;
        return;
    }

    CMLAMSignal* am_sig = (CMLAMSignal*)signal->native_handle;
    if (am_sig && am_sig != (CMLAMSignal*)(void*)drv->signal) {
        cml_am_signal_free(drv, am_sig);
    }
    signal->native_handle = NULL;
}

/**
 * Enqueue a barrier-AND packet that signals the target value, then ring the doorbell.
 * @param queue (CMLHCQQueue*)
 * @param signal (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_signal_record(CMLHCQQueue* queue, CMLHCQSignal* signal) {
    if (!queue || !signal)
        return -1;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized)
        return -1;

    CMLAMQueue* q = (CMLAMQueue*)queue->native_handle;
    if (!q || !q->ring || !q->write_dispatch_id || !q->doorbell)
        return -1;

    uint64_t comp_signal;
    CMLAMSignal* am_sig = (CMLAMSignal*)signal->native_handle;
    if (am_sig && am_sig != (CMLAMSignal*)(void*)drv->signal) {
        am_sig->target++;
        signal->timeline_value = am_sig->target;
        comp_signal            = am_sig->gpu_va;
    } else {
        drv->signal_value++;
        signal->timeline_value = drv->signal_value;
        comp_signal            = drv->signal_gpu_va;
    }

    uint64_t write_idx = *q->write_dispatch_id;
    uint32_t slot      = (uint32_t)(write_idx % q->ring_size);

    uint8_t* pkt = (uint8_t*)&q->ring[slot];
    memset(pkt, 0, 64);

    memcpy(pkt + 56, &comp_signal, sizeof(uint64_t));

    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    uint16_t header = am_barrier_header();
    memcpy(pkt + 0, &header, sizeof(uint16_t));

    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    *q->write_dispatch_id = write_idx + 1;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *q->doorbell = (uint32_t)(write_idx + 1);

    signal->signaled = true;
    return 0;
}

/**
 * Enqueue a barrier-AND packet that blocks the ring on the signal's dependency VA.
 * @param queue (CMLHCQQueue*)
 * @param signal (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_queue_wait(CMLHCQQueue* queue, CMLHCQSignal* signal) {
    if (!queue || !signal)
        return -1;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized)
        return -1;

    CMLAMQueue* q = (CMLAMQueue*)queue->native_handle;
    if (!q || !q->ring || !q->write_dispatch_id || !q->doorbell)
        return -1;

    uint64_t dep_va;
    CMLAMSignal* am_sig = (CMLAMSignal*)signal->native_handle;
    if (am_sig && am_sig != (CMLAMSignal*)(void*)drv->signal) {
        dep_va = am_sig->gpu_va;
    } else {
        dep_va = drv->signal_gpu_va;
    }

    uint64_t write_idx = *q->write_dispatch_id;
    uint32_t slot      = (uint32_t)(write_idx % q->ring_size);

    uint8_t* pkt = (uint8_t*)&q->ring[slot];
    memset(pkt, 0, 64);

    memcpy(pkt + 8, &dep_va, sizeof(uint64_t));

    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    uint16_t header = am_barrier_header();
    memcpy(pkt + 0, &header, sizeof(uint16_t));

    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    *q->write_dispatch_id = write_idx + 1;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *q->doorbell = (uint32_t)(write_idx + 1);
    return 0;
}

/**
 * Block the host on the AM signal, or poll the shared driver signal as a fallback.
 * @param signal (CMLHCQSignal*)
 * @param timeout_ms (uint64_t)
 * @return (int)
 */
int cml_hcq_am_signal_wait(CMLHCQSignal* signal, uint64_t timeout_ms) {
    if (!signal)
        return -1;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized)
        return -1;

    CMLAMSignal* am_sig = (CMLAMSignal*)signal->native_handle;
    if (am_sig && am_sig != (CMLAMSignal*)(void*)drv->signal) {
        uint64_t timeout_ns =
            timeout_ms > UINT64_MAX / 1000000ULL ? UINT64_MAX : timeout_ms * 1000000ULL;
        int ret = cml_am_signal_wait(am_sig, signal->timeline_value, timeout_ns);
        if (ret == 0)
            signal->signaled = true;
        return ret;
    }

    if (!drv->signal)
        return -1;

    uint64_t expected   = signal->timeline_value;
    uint64_t timeout_us = timeout_ms > UINT64_MAX / 1000ULL ? UINT64_MAX : timeout_ms * 1000ULL;
    uint64_t elapsed    = 0;
    uint64_t poll_us    = 10;

    for (;;) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        uint64_t current = *drv->signal;
        if (current >= expected) {
            signal->signaled = true;
            return 0;
        }
        if (elapsed >= timeout_us)
            break;

        usleep((useconds_t)poll_us);
        elapsed += poll_us;
        if (poll_us < 1000)
            poll_us *= 2;
    }

    LOG_ERROR("AM HCQ: signal wait timed out after %lu ms", (unsigned long)timeout_ms);
    return -1;
}

/**
 * Block until all submitted AM work completes (full driver synchronize).
 * @param queue (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_am_synchronize(CMLHCQQueue* queue) {
    (void)queue;

    CMLAMDriver* drv = cml_dispatch_get_am_driver();
    if (!drv || !drv->initialized)
        return -1;

    return cml_am_synchronize(drv);
}

#else

#include <stddef.h>
#include <stdint.h>

/**
 * Stub: no AM driver compiled in, so the queue cannot bind to a ring.
 * @param q (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_am_queue_init(CMLHCQQueue* q) {
    (void)q;
    return -1;
}
/**
 * Stub: nothing to detach without the AM driver.
 * @param q (CMLHCQQueue*)
 * @return (void)
 */
void cml_hcq_am_queue_destroy(CMLHCQQueue* q) { (void)q; }
/**
 * Stub: kernel submission unavailable without the AM driver.
 * @param q (CMLHCQQueue*)
 * @param d (const CMLHCQKernelDesc*)
 * @return (int)
 */
int cml_hcq_am_submit_kernel(CMLHCQQueue* q, const CMLHCQKernelDesc* d) {
    (void)q;
    (void)d;
    return -1;
}
/**
 * Stub: H2D copy unavailable without the AM driver.
 * @param q (CMLHCQQueue*)
 * @param d (void*)
 * @param s (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_hcq_am_memcpy_h2d(CMLHCQQueue* q, void* d, const void* s, size_t n) {
    (void)q;
    (void)d;
    (void)s;
    (void)n;
    return -1;
}
/**
 * Stub: D2H copy unavailable without the AM driver.
 * @param q (CMLHCQQueue*)
 * @param d (void*)
 * @param s (const void*)
 * @param n (size_t)
 * @return (int)
 */
int cml_hcq_am_memcpy_d2h(CMLHCQQueue* q, void* d, const void* s, size_t n) {
    (void)q;
    (void)d;
    (void)s;
    (void)n;
    return -1;
}
/**
 * Stub: no AM driver, so no signal can be created.
 * @param s (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_signal_create(CMLHCQSignal* s) {
    (void)s;
    return -1;
}
/**
 * Stub: nothing to free without the AM driver.
 * @param s (CMLHCQSignal*)
 * @return (void)
 */
void cml_hcq_am_signal_destroy(CMLHCQSignal* s) { (void)s; }
/**
 * Stub: signal recording unavailable without the AM driver.
 * @param q (CMLHCQQueue*)
 * @param s (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_signal_record(CMLHCQQueue* q, CMLHCQSignal* s) {
    (void)q;
    (void)s;
    return -1;
}
/**
 * Stub: queue wait unavailable without the AM driver.
 * @param q (CMLHCQQueue*)
 * @param s (CMLHCQSignal*)
 * @return (int)
 */
int cml_hcq_am_queue_wait(CMLHCQQueue* q, CMLHCQSignal* s) {
    (void)q;
    (void)s;
    return -1;
}
/**
 * Stub: host wait unavailable without the AM driver.
 * @param s (CMLHCQSignal*)
 * @param t (uint64_t)
 * @return (int)
 */
int cml_hcq_am_signal_wait(CMLHCQSignal* s, uint64_t t) {
    (void)s;
    (void)t;
    return -1;
}
/**
 * Stub: nothing to synchronize without the AM driver.
 * @param q (CMLHCQQueue*)
 * @return (int)
 */
int cml_hcq_am_synchronize(CMLHCQQueue* q) {
    (void)q;
    return -1;
}

#endif
