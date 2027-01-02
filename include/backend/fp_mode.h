#ifndef CML_BACKEND_FP_MODE_H
#define CML_BACKEND_FP_MODE_H

#include <stdint.h>
#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#endif

/**
 * Read the calling thread's floating-point control register.
 * @return (uint64_t)
 */
static inline uint64_t cml_fp_mode_get(void) {
#if defined(__SSE2__) || defined(_M_X64)
    return _mm_getcsr();
#elif defined(__aarch64__) && defined(__GNUC__)
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

/**
 * Restore a floating-point control register read by cml_fp_mode_get.
 * @param mode (uint64_t)
 * @return (void)
 */
static inline void cml_fp_mode_set(uint64_t mode) {
#if defined(__SSE2__) || defined(_M_X64)
    _mm_setcsr((unsigned)mode);
#elif defined(__aarch64__) && defined(__GNUC__)
    __asm__ volatile("msr fpcr, %0" : : "r"(mode));
#else
    (void)mode;
#endif
}

/**
 * Flush subnormals to zero on this thread and return the previous mode.
 * @return (uint64_t)
 */
static inline uint64_t cml_fp_flush_subnormals(void) {
    uint64_t old = cml_fp_mode_get();
#if defined(__SSE2__) || defined(_M_X64)
    cml_fp_mode_set(old | 0x8040u);
#elif defined(__aarch64__) && defined(__GNUC__)
    cml_fp_mode_set(old | (1u << 24));
#endif
    return old;
}

#endif
