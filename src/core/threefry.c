#include "core/threefry.h"
#include "backend/threadpool.h"
#include "ops/simd_math.h"
#include <string.h>

#define ROTL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))

static const uint64_t SKEIN_KS_PARITY = 0x1BD11BDAA9FC1A22ULL;

#define RNG_BATCH 128

#define ROUND(r)                                                                                   \
    x0 += x1;                                                                                      \
    x1 = ROTL64(x1, r) ^ x0;

#define FOUR_ROUNDS(a, b, c, d, inject)                                                            \
    ROUND(a) ROUND(b) ROUND(c) ROUND(d) x0 += ks[(inject) % 3];                                    \
    x1 += ks[((inject) + 1) % 3] + (uint64_t)(inject);

typedef struct {
    CMLRNGState state;
    void* out;
    size_t n;
} RNGJob;

/**
 * Compute count <= RNG_BATCH consecutive Threefry-2x64-20 blocks of a stream.
 * @param state (const CMLRNGState*)
 * @param block (size_t) - offset of the first block from the state's counter
 * @param count (int)
 * @param lo (uint64_t*) - first word of each block
 * @param hi (uint64_t*) - second word of each block
 * @return (void)
 */
static void threefry_blocks(const CMLRNGState* state, size_t block, int count,
                            uint64_t* restrict lo, uint64_t* restrict hi) {
    const uint64_t ks[3] = {state->key[0], state->key[1],
                            SKEIN_KS_PARITY ^ state->key[0] ^ state->key[1]};
    const uint64_t first = state->counter + block;
    for (int i = 0; i < count; i++) {
        uint64_t counter = first + (uint64_t)i;
        uint64_t x0      = counter + ks[0];
        uint64_t x1      = (counter >> 1) + ks[1];
        FOUR_ROUNDS(16, 42, 12, 31, 1)
        FOUR_ROUNDS(16, 32, 24, 21, 2)
        FOUR_ROUNDS(16, 42, 12, 31, 3)
        FOUR_ROUNDS(16, 32, 24, 21, 4)
        FOUR_ROUNDS(16, 42, 12, 31, 5)
        lo[i] = x0;
        hi[i] = x1;
    }
}

#undef FOUR_ROUNDS
#undef ROUND

/**
 * Write the top 24 bits of each word as a float in [0,1).
 * @param words (const uint64_t*)
 * @param out (float*)
 * @param count (int)
 * @return (void)
 */
static inline void unit_floats(const uint64_t* restrict words, float* restrict out, int count) {
    static const float SCALE = 1.0f / (float)(1ULL << 24);
    for (int i = 0; i < count; i++)
        out[i] = (float)(int32_t)(words[i] >> 40) * SCALE;
}

/**
 * Interleave the pairs of a batch into the job's output, dropping a last odd element.
 * @param job (const RNGJob*)
 * @param block (size_t) - first block of the batch
 * @param count (int)
 * @param a (const float*)
 * @param b (const float*)
 * @return (void)
 */
static inline void store_pairs(const RNGJob* job, size_t block, int count, const float* restrict a,
                               const float* restrict b) {
    float* restrict out = (float*)job->out + 2 * block;
    int full            = job->n - 2 * block < 2 * (size_t)count ? count - 1 : count;
    for (int i = 0; i < full; i++) {
        out[2 * i]     = a[i];
        out[2 * i + 1] = b[i];
    }
    if (full < count)
        out[2 * full] = a[full];
}

/**
 * Generate uint32 blocks [start, end), four words each.
 * @param data (void*) - RNGJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void uint32_task(void* data, size_t start, size_t end) {
    const RNGJob* job = data;
    uint64_t lo[RNG_BATCH], hi[RNG_BATCH];
    for (size_t b = start; b < end; b += RNG_BATCH) {
        int count = end - b < RNG_BATCH ? (int)(end - b) : RNG_BATCH;
        threefry_blocks(&job->state, b, count, lo, hi);
        for (int i = 0; i < count; i++) {
            uint32_t* out    = (uint32_t*)job->out + 4 * (b + (size_t)i);
            uint32_t word[4] = {(uint32_t)lo[i], (uint32_t)(lo[i] >> 32), (uint32_t)hi[i],
                                (uint32_t)(hi[i] >> 32)};
            size_t left      = job->n - 4 * (b + (size_t)i);
            if (left >= 4)
                memcpy(out, word, sizeof(word));
            else
                memcpy(out, word, left * sizeof(uint32_t));
        }
    }
}

/**
 * Generate uniform blocks [start, end), two floats each.
 * @param data (void*) - RNGJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void uniform_task(void* data, size_t start, size_t end) {
    const RNGJob* job = data;
    uint64_t lo[RNG_BATCH], hi[RNG_BATCH];
    float a[RNG_BATCH], b[RNG_BATCH];
    for (size_t at = start; at < end; at += RNG_BATCH) {
        int count = end - at < RNG_BATCH ? (int)(end - at) : RNG_BATCH;
        threefry_blocks(&job->state, at, count, lo, hi);
        unit_floats(lo, a, count);
        unit_floats(hi, b, count);
        store_pairs(job, at, count, a, b);
    }
}

/**
 * Generate standard-normal blocks [start, end), two floats each, by the Box-Muller transform.
 * @param data (void*) - RNGJob
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void normal_task(void* data, size_t start, size_t end) {
    static const float TWO_PI = 6.283185307179586f;
    const RNGJob* job         = data;
    uint64_t lo[RNG_BATCH], hi[RNG_BATCH];
    float r[RNG_BATCH], theta[RNG_BATCH], c[RNG_BATCH], s[RNG_BATCH];
    for (size_t at = start; at < end; at += RNG_BATCH) {
        int count = end - at < RNG_BATCH ? (int)(end - at) : RNG_BATCH;
        threefry_blocks(&job->state, at, count, lo, hi);
        unit_floats(lo, r, count);
        unit_floats(hi, theta, count);
        for (int i = 0; i < count; i++)
            r[i] = r[i] < 1e-10f ? 1e-10f : r[i];
        simd_log_f32(r, r, (size_t)count);
        for (int i = 0; i < count; i++) {
            r[i]     = -2.0f * r[i];
            theta[i] = TWO_PI * theta[i];
        }
        simd_sqrt_f32(r, r, (size_t)count);
        simd_cos_f32(theta, c, (size_t)count);
        simd_sin_f32(theta, s, (size_t)count);
        for (int i = 0; i < count; i++) {
            c[i] = r[i] * c[i];
            s[i] = r[i] * s[i];
        }
        store_pairs(job, at, count, c, s);
    }
}

/**
 * Run a generator over n values, spreading large fills over the pool, and advance the counter.
 * @param state (CMLRNGState*)
 * @param task (TaskFunc)
 * @param out (void*)
 * @param n (size_t)
 * @param per_block (size_t) - values taken from each block
 * @param cost (size_t) - relative work per value
 * @return (void)
 */
static void rng_fill(CMLRNGState* state, TaskFunc task, void* out, size_t n, size_t per_block,
                     size_t cost) {
    RNGJob job    = {*state, out, n};
    size_t blocks = (n + per_block - 1) / per_block;
    cpu_parallel(task, &job, blocks, n * cost);
    state->counter += blocks;
}

/**
 * Initialize an RNG state from a seed (counter reset to 0).
 * @param state (CMLRNGState*)
 * @param seed (uint64_t)
 * @return (void)
 */
void cml_rng_init(CMLRNGState* state, uint64_t seed) {
    state->key[0]  = seed;
    state->key[1]  = seed ^ 0x0123456789ABCDEFULL;
    state->counter = 0;
}

/**
 * Fill `out` with `n` uniform 32-bit words, advancing the counter per block.
 * @param state (CMLRNGState*)
 * @param out (uint32_t*)
 * @param n (size_t)
 * @return (void)
 */
void cml_rng_uint32(CMLRNGState* state, uint32_t* out, size_t n) {
    rng_fill(state, uint32_task, out, n, 4, 1);
}

/**
 * Fill `out` with `n` floats uniform in [0,1) using the top 24 bits per draw.
 * @param state (CMLRNGState*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void cml_rng_uniform(CMLRNGState* state, float* out, size_t n) {
    rng_fill(state, uniform_task, out, n, 2, 1);
}

/**
 * Fill `out` with `n` standard-normal floats via the Box-Muller transform.
 * @param state (CMLRNGState*)
 * @param out (float*)
 * @param n (size_t)
 * @return (void)
 */
void cml_rng_normal(CMLRNGState* state, float* out, size_t n) {
    rng_fill(state, normal_task, out, n, 2, 4);
}

static __thread CMLRNGState g_rng     = {{0x12345678DEADBEEFULL, 0xFEDCBA9876543210ULL}, 0};
static __thread int g_rng_initialized = 0;

/**
 * Seed the thread-local global RNG.
 * @param seed (uint64_t)
 * @return (void)
 */
void cml_rng_set_global_seed(uint64_t seed) {
    cml_rng_init(&g_rng, seed);
    g_rng_initialized = 1;
}

/**
 * Return the thread-local global RNG, lazily seeding it from its address if needed.
 * @return (CMLRNGState*)
 */
CMLRNGState* cml_rng_get_global(void) {
    if (!g_rng_initialized) {
        uint64_t seed = (uint64_t)(uintptr_t)&g_rng ^ 0xDEADBEEFCAFEBABEULL;
        cml_rng_init(&g_rng, seed);
        g_rng_initialized = 1;
    }
    return &g_rng;
}

/**
 * Snapshot the global RNG for n values packed per_block per counter, then advance past them.
 * @param n (size_t)
 * @param per_block (size_t)
 * @return (CMLRNGState)
 */
CMLRNGState cml_rng_reserve(size_t n, size_t per_block) {
    CMLRNGState* g   = cml_rng_get_global();
    CMLRNGState snap = *g;
    g->counter += (n + per_block - 1) / per_block;
    return snap;
}

/**
 * Derive an independent child stream from `state`, advancing the parent's counter.
 * @param state (CMLRNGState*)
 * @return (CMLRNGState)
 */
CMLRNGState cml_rng_fork(CMLRNGState* state) {
    CMLRNGState forked;
    forked.key[0]  = state->key[0] ^ (state->counter * 0x9E3779B97F4A7C15ULL);
    forked.key[1]  = state->key[1] ^ (state->counter * 0x6C62272E07BB0142ULL);
    forked.counter = 0;
    state->counter++;
    return forked;
}
