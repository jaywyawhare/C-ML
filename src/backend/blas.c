#include "backend/blas.h"
#include "backend/profiling.h"
#include "core/logging.h"
#include "ops/simd_math.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdatomic.h>
#include <pthread.h>
#include "alloc/cml_allocator.h"
#ifdef __linux__
#include <unistd.h>
#include <sys/stat.h>
#include <stdint.h>
#include <time.h>
#endif

#ifdef __linux__
#include <dlfcn.h>
#define LIB_LOAD(path) dlopen(path, RTLD_LAZY | RTLD_LOCAL)
#define LIB_SYM(handle, name) dlsym(handle, name)
#define LIB_CLOSE(handle) dlclose(handle)
#elif defined(__APPLE__)
#include <dlfcn.h>
#define LIB_LOAD(path) dlopen(path, RTLD_LAZY | RTLD_LOCAL)
#define LIB_SYM(handle, name) dlsym(handle, name)
#define LIB_CLOSE(handle) dlclose(handle)
#elif defined(_WIN32)
#include <windows.h>
#include <direct.h>
#define LIB_LOAD(path) LoadLibraryA(path)
/* Cast FARPROC to void* so the typed-function-pointer assignments match the
 * POSIX dlsym() path (void* -> fn ptr) rather than warning under -Werror. */
#define LIB_SYM(handle, name) ((void*)GetProcAddress((HMODULE)handle, name))
#define LIB_CLOSE(handle) FreeLibrary((HMODULE)handle)
#define mkdir(path, mode) _mkdir(path)
#else
#define LIB_LOAD(path) NULL
#define LIB_SYM(handle, name) NULL
#define LIB_CLOSE(handle) ((void)0)
#endif

static pthread_mutex_t g_blas_lock = PTHREAD_MUTEX_INITIALIZER;

/**
 * Acquire the global BLAS context lock.
 * @return (void)
 */
static inline void blas_lock(void) { pthread_mutex_lock(&g_blas_lock); }
/**
 * Release the global BLAS context lock.
 * @return (void)
 */
static inline void blas_unlock(void) { pthread_mutex_unlock(&g_blas_lock); }

static CMLBlasContext* g_blas_ctx = NULL;

/* ILP64 scipy_openblas64 paths - probed first on Linux because it is faster
 * than the system OpenBLAS (no OpenMP thread overhead, better-tuned kernels). */
static const char* ilp64_library_paths[] = {
#ifdef __linux__
    "/home/arrry/.local/lib/python3.14/site-packages/numpy.libs/libscipy_openblas64_-32a4b2a6.so",
    "/usr/local/lib/python3/dist-packages/numpy.libs/libscipy_openblas64_.so",
    "libscipy_openblas64_.so",
#endif
    NULL};

static const char* blas_library_paths[] = {
#ifdef __linux__
    /* MKL (fastest on Intel, competitive on AMD) */
    "libmkl_rt.so", "libmkl_rt.so.2", "libmkl_rt.so.1",
    /* BLIS (often beats OpenBLAS, especially on AMD) */
    "libblis.so", "libblis.so.4", "libblis.so.3",
    /* OpenBLAS */
    "libopenblas.so.0", "libopenblas.so",
    /* ATLAS, reference BLAS */
    "libatlas.so", "libcblas.so.3", "libcblas.so", "libblas.so.3", "libblas.so",
#elif defined(__APPLE__)
    "/System/Library/Frameworks/Accelerate.framework/Accelerate",
    "libopenblas.dylib",
    "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
    "/usr/local/opt/openblas/lib/libopenblas.dylib",
    "libblis.dylib",
    "libblas.dylib",
#elif defined(_WIN32)
    "mkl_rt.dll", "mkl_rt.2.dll", "libblis.dll", "openblas.dll", "libopenblas.dll", "blas.dll",
#endif
    NULL};

/**
 * True if any known BLAS library exposing an sgemm symbol can be loaded.
 * @return (bool)
 */
bool cml_blas_available(void) {
    for (int i = 0; blas_library_paths[i] != NULL; i++) {
        void* lib = LIB_LOAD(blas_library_paths[i]);
        if (lib) {
            void* sgemm_cblas = LIB_SYM(lib, "cblas_sgemm");
            void* sgemm_f     = LIB_SYM(lib, "sgemm_");
            LIB_CLOSE(lib);

            if (sgemm_cblas || sgemm_f) {
                return true;
            }
        }
    }
    return false;
}

/**
 * Resolve the LP64 CBLAS entry points into the context, falling back to the
 * Fortran sgemm_ symbol when cblas_sgemm is absent.
 * @param ctx (CMLBlasContext*)
 * @return (void)
 */
static void load_cblas_functions(CMLBlasContext* ctx) {
    if (!ctx || !ctx->lib_handle)
        return;

    ctx->cblas_sgemm = LIB_SYM(ctx->lib_handle, "cblas_sgemm");
    ctx->cblas_sgemv = LIB_SYM(ctx->lib_handle, "cblas_sgemv");
    ctx->cblas_saxpy = LIB_SYM(ctx->lib_handle, "cblas_saxpy");
    ctx->cblas_sscal = LIB_SYM(ctx->lib_handle, "cblas_sscal");
    ctx->cblas_sdot  = LIB_SYM(ctx->lib_handle, "cblas_sdot");
    ctx->cblas_snrm2 = LIB_SYM(ctx->lib_handle, "cblas_snrm2");
    ctx->cblas_dgemm = LIB_SYM(ctx->lib_handle, "cblas_dgemm");

    if (!ctx->cblas_sgemm)
        ctx->sgemm_ = LIB_SYM(ctx->lib_handle, "sgemm_");
}

/**
 * Resolve the ILP64 scipy_openblas64 entry points; returns true if sgemm loaded.
 * @param ctx (CMLBlasContext*)
 * @return (bool)
 */
static bool load_ilp64_functions(CMLBlasContext* ctx) {
    if (!ctx || !ctx->lib_handle)
        return false;

    ctx->ilp64_sgemm       = LIB_SYM(ctx->lib_handle, "scipy_cblas_sgemm64_");
    ctx->ilp64_sgemv       = LIB_SYM(ctx->lib_handle, "scipy_cblas_sgemv64_");
    ctx->ilp64_saxpy       = LIB_SYM(ctx->lib_handle, "scipy_cblas_saxpy64_");
    ctx->ilp64_sscal       = LIB_SYM(ctx->lib_handle, "scipy_cblas_sscal64_");
    ctx->ilp64_sdot        = LIB_SYM(ctx->lib_handle, "scipy_cblas_sdot64_");
    ctx->ilp64_snrm2       = LIB_SYM(ctx->lib_handle, "scipy_cblas_snrm264_");
    ctx->ilp64_set_threads = LIB_SYM(ctx->lib_handle, "scipy_openblas_set_num_threads64_");

    return ctx->ilp64_sgemm != NULL;
}

/**
 * Number of online CPU cores to use as the default BLAS thread count.
 * @return (int)
 */
static int default_thread_count(void) {
    int ncores = 1;
#ifdef __linux__
    ncores = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncores < 1)
        ncores = 1;
#endif
    return ncores;
}

/**
 * Detect the loaded BLAS vendor (MKL/OpenBLAS/BLIS) and wire up its
 * set-threads function, honoring any pre-set thread-count env vars.
 * @param ctx (CMLBlasContext*)
 * @return (void)
 */
static void tune_blas_threading(CMLBlasContext* ctx) {
    if (!ctx || !ctx->lib_handle)
        return;

    ctx->max_threads = default_thread_count();
    ctx->cur_threads = ctx->max_threads;

    /* MKL: set threading via mkl_set_num_threads */
    void (*mkl_set_num_threads)(int) = LIB_SYM(ctx->lib_handle, "MKL_Set_Num_Threads");
    if (!mkl_set_num_threads)
        mkl_set_num_threads = LIB_SYM(ctx->lib_handle, "mkl_set_num_threads");
    if (mkl_set_num_threads) {
        const char* env = getenv("MKL_NUM_THREADS");
        if (!env) {
            mkl_set_num_threads(ctx->max_threads);
            LOG_INFO("MKL threads set to %d", ctx->max_threads);
        }
        ctx->fn_set_threads = mkl_set_num_threads;
        ctx->is_mkl         = true;
        return;
    }

    /* OpenBLAS */
    void (*openblas_set)(int) = LIB_SYM(ctx->lib_handle, "openblas_set_num_threads");
    if (openblas_set) {
        if (!getenv("OPENBLAS_NUM_THREADS") && !getenv("OMP_NUM_THREADS")) {
            openblas_set(ctx->max_threads);
        }
        ctx->fn_set_threads = openblas_set;
        ctx->is_openblas    = true;
        return;
    }

    /* BLIS */
    void (*blis_set)(int) = LIB_SYM(ctx->lib_handle, "bli_thread_set_num_threads");
    if (blis_set) {
        if (!getenv("BLIS_NUM_THREADS") && !getenv("OMP_NUM_THREADS")) {
            blis_set(ctx->max_threads);
        }
        ctx->fn_set_threads = blis_set;
        ctx->is_blis        = true;
    }
}

/**
 * Probe BLAS_LIB, then ILP64, then LP64 library paths and return an
 * initialized context for the first one found, or NULL for scalar fallback.
 * @return (CMLBlasContext*)
 */
CMLBlasContext* cml_blas_init(void) {
    /* CML_NO_BLAS forces the built-in (tiled) matmul path, skipping any external
     * BLAS. Lets the dependency-free compute path be exercised directly. */
    if (getenv("CML_NO_BLAS"))
        return NULL;

    CMLBlasContext* ctx = cml_calloc(1, sizeof(CMLBlasContext));
    if (!ctx) {
        LOG_ERROR("Failed to allocate BLAS context");
        return NULL;
    }

    const char* env_blas = getenv("BLAS_LIB");
    if (env_blas && env_blas[0] != '\0') {
        ctx->lib_handle = LIB_LOAD(env_blas);
        if (ctx->lib_handle) {
            /* Try ILP64 first (scipy_openblas64 layout) */
            if (load_ilp64_functions(ctx)) {
                strncpy(ctx->lib_name, env_blas, sizeof(ctx->lib_name) - 1);
                ctx->initialized = true;
                ctx->is_ilp64    = true;
                if (ctx->ilp64_set_threads)
                    ctx->ilp64_set_threads(default_thread_count());
                fprintf(stderr, "[CML] BLAS (ILP64) loaded: %s\n", ctx->lib_name);
                return ctx;
            }
            load_cblas_functions(ctx);
            if (ctx->cblas_sgemm || ctx->sgemm_) {
                strncpy(ctx->lib_name, env_blas, sizeof(ctx->lib_name) - 1);
                ctx->initialized = true;
                tune_blas_threading(ctx);
                fprintf(stderr, "[CML] BLAS loaded: %s\n", ctx->lib_name);
                return ctx;
            }
            LIB_CLOSE(ctx->lib_handle);
            ctx->lib_handle = NULL;
        }
        LOG_WARNING("Failed to load BLAS from BLAS_LIB=%s, trying defaults", env_blas);
    }

    /* Probe ILP64 paths before LP64 - scipy_openblas64 is significantly faster
     * on Linux due to no OpenMP threading overhead. */
    for (int i = 0; ilp64_library_paths[i] != NULL; i++) {
        ctx->lib_handle = LIB_LOAD(ilp64_library_paths[i]);
        if (ctx->lib_handle) {
            if (load_ilp64_functions(ctx)) {
                strncpy(ctx->lib_name, ilp64_library_paths[i], sizeof(ctx->lib_name) - 1);
                ctx->initialized = true;
                ctx->is_ilp64    = true;
                if (ctx->ilp64_set_threads)
                    ctx->ilp64_set_threads(default_thread_count());
                fprintf(stderr, "[CML] BLAS (ILP64) loaded: %s\n", ctx->lib_name);
                return ctx;
            }
            LIB_CLOSE(ctx->lib_handle);
            ctx->lib_handle = NULL;
        }
    }

    for (int i = 0; blas_library_paths[i] != NULL; i++) {
        ctx->lib_handle = LIB_LOAD(blas_library_paths[i]);
        if (ctx->lib_handle) {
            load_cblas_functions(ctx);
            if (ctx->cblas_sgemm || ctx->sgemm_) {
                strncpy(ctx->lib_name, blas_library_paths[i], sizeof(ctx->lib_name) - 1);
                ctx->initialized = true;
                tune_blas_threading(ctx);
                fprintf(stderr, "[CML] BLAS loaded: %s\n", ctx->lib_name);
                return ctx;
            }
            LIB_CLOSE(ctx->lib_handle);
            ctx->lib_handle = NULL;
        }
    }

    fprintf(stderr, "[CML] WARNING: No BLAS library found - using scalar fallback\n");
    cml_free(ctx);
    return NULL;
}

/**
 * Close the BLAS library, clear the global context if it matches, and free
 * the context along with its packing scratch buffers.
 * @param ctx (CMLBlasContext*)
 * @return (void)
 */
void cml_blas_free(CMLBlasContext* ctx) {
    if (!ctx)
        return;

    blas_lock();
    if (ctx->lib_handle) {
        LIB_CLOSE(ctx->lib_handle);
    }

    if (ctx == g_blas_ctx) {
        g_blas_ctx = NULL;
    }
    blas_unlock();

    cml_aligned_free(ctx->pack_a_buf);
    cml_aligned_free(ctx->pack_b_buf);
    cml_free(ctx);
}

/**
 * Set the BLAS worker thread count via the vendor's set-threads hook.
 * @param n (int)
 * @return (void)
 */
void cml_blas_set_num_threads(int n) {
    if (n < 1)
        n = 1;
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized)
        return;
    bool applied = false;
    if (ctx->is_ilp64) {
        if (ctx->ilp64_set_threads) {
            ctx->ilp64_set_threads((int64_t)n);
            applied = true;
        }
    } else if (ctx->fn_set_threads) {
        ctx->fn_set_threads(n);
        applied = true;
    }
    if (applied)
        ctx->cur_threads = n;
}

/**
 * Current BLAS worker thread count (at least 1).
 * @return (int)
 */
int cml_blas_get_num_threads(void) {
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx)
        return 1;
    return ctx->cur_threads > 0 ? ctx->cur_threads : 1;
}

/**
 * Return the lazily-initialized global BLAS context (double-checked under lock).
 * @return (CMLBlasContext*)
 */
CMLBlasContext* cml_blas_get_context(void) {
    /* Fast path: context already initialized - no lock needed */
    CMLBlasContext* ctx =
        atomic_load_explicit((_Atomic(CMLBlasContext*)*)&g_blas_ctx, memory_order_acquire);
    if (ctx)
        return ctx;

    /* Slow path: first call, initialize under lock */
    blas_lock();
    ctx = atomic_load_explicit((_Atomic(CMLBlasContext*)*)&g_blas_ctx, memory_order_relaxed);
    if (!ctx) {
        ctx = cml_blas_init();
        atomic_store_explicit((_Atomic(CMLBlasContext*)*)&g_blas_ctx, ctx, memory_order_release);
    }
    blas_unlock();
    return ctx;
}

#if defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>

/**
 * Small-matrix GEMM: avoids BLAS thread pool overhead for M,N,K < 64
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (float)
 * @param beta (float)
 * @return (void)
 */
static void sgemm_avx_small(const float* A, const float* B, float* C, int M, int N, int K,
                            float alpha, float beta) {
    /* Apply beta to C */
    if (beta == 0.0f) {
        memset(C, 0, (size_t)M * N * sizeof(float));
    } else if (beta != 1.0f) {
        size_t total = (size_t)M * N;
        __m256 vbeta = _mm256_set1_ps(beta);
        size_t i     = 0;
        for (; i + 8 <= total; i += 8)
            _mm256_storeu_ps(C + i, _mm256_mul_ps(_mm256_loadu_ps(C + i), vbeta));
        for (; i < total; i++)
            C[i] *= beta;
    }

    /* C += alpha * A @ B, using register blocking */
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            __m256 a_mk = _mm256_set1_ps(alpha * A[m * K + k]);
            int n       = 0;
            for (; n + 16 <= N; n += 16) {
                /* Process 16 elements (2x unrolled) */
                __m256 c0 = _mm256_loadu_ps(C + m * N + n);
                __m256 c1 = _mm256_loadu_ps(C + m * N + n + 8);
                __m256 b0 = _mm256_loadu_ps(B + k * N + n);
                __m256 b1 = _mm256_loadu_ps(B + k * N + n + 8);
#ifdef __FMA__
                c0 = _mm256_fmadd_ps(a_mk, b0, c0);
                c1 = _mm256_fmadd_ps(a_mk, b1, c1);
#else
                c0 = _mm256_add_ps(c0, _mm256_mul_ps(a_mk, b0));
                c1 = _mm256_add_ps(c1, _mm256_mul_ps(a_mk, b1));
#endif
                _mm256_storeu_ps(C + m * N + n, c0);
                _mm256_storeu_ps(C + m * N + n + 8, c1);
            }
            for (; n + 8 <= N; n += 8) {
                __m256 c_val = _mm256_loadu_ps(C + m * N + n);
                __m256 b_val = _mm256_loadu_ps(B + k * N + n);
#ifdef __FMA__
                c_val = _mm256_fmadd_ps(a_mk, b_val, c_val);
#else
                c_val = _mm256_add_ps(c_val, _mm256_mul_ps(a_mk, b_val));
#endif
                _mm256_storeu_ps(C + m * N + n, c_val);
            }
            /* Scalar tail */
            float a_scalar = alpha * A[m * K + k];
            for (; n < N; n++)
                C[m * N + n] += a_scalar * B[k * N + n];
        }
    }
}

/* ── Cache-blocked GEMM with B-packing (Approach 2) ─────────────────────────
 * Three-level BLIS-style tiling: NC/KC/MC match L3/L2/L1 cache hierarchy.
 * Hot loop: 6×16 FMA micro-kernel, B is pre-packed into sequential [k][n]
 * layout so the inner loop has no strided reads. */
#ifdef __FMA__
#define PACKED_MR 6
#define PACKED_NR 16   /* 2 × __m256 per k step */
#define PACKED_MC 120  /* L1/L2: MC × KC A-panel fits alongside packed B */
#define PACKED_KC 256  /* L2:    KC × NC B-panel ≤ ~256 KB */
#define PACKED_NC 2048 /* L3:    NC multiple of NR for clean packing */

/**
 * Pack a (KC_cur × NR) column panel of B into sequential [k][n] order.
 * Columns beyond NR_cur are zero-padded so the microkernel always sees NR.
 * @param src (const float*)
 * @param dst (float*)
 * @param KC_cur (int)
 * @param NR_cur (int)
 * @param ldb (int)
 * @return (void)
 */
static void pack_B_panel(const float* src, float* dst, int KC_cur, int NR_cur, int ldb) {
    for (int k = 0; k < KC_cur; k++) {
        int n = 0;
        for (; n < NR_cur; n++)
            dst[k * PACKED_NR + n] = src[k * ldb + n];
        for (; n < PACKED_NR; n++)
            dst[k * PACKED_NR + n] = 0.0f;
    }
}

/**
 * Pack a (MR_cur × KC_cur) row panel of A transposed to [k][m] order.
 * Rows beyond MR_cur are zero-padded.
 * @param src (const float*)
 * @param dst (float*)
 * @param MR_cur (int)
 * @param KC_cur (int)
 * @param lda (int)
 * @return (void)
 */
static void pack_A_panel(const float* src, float* dst, int MR_cur, int KC_cur, int lda) {
    for (int k = 0; k < KC_cur; k++) {
        int m = 0;
        for (; m < MR_cur; m++)
            dst[k * PACKED_MR + m] = src[m * lda + k];
        for (; m < PACKED_MR; m++)
            dst[k * PACKED_MR + m] = 0.0f;
    }
}

/**
 * 6×16 FMA micro-kernel.
 * A_p: [KC × MR] packed, stride PACKED_MR per k.
 * B_p: [KC × NR] packed, stride PACKED_NR per k.
 * Both are fully sequential - L1 cache never misses in the hot loop.
 * k loop unrolled ×4 to hide 4-cycle FMA latency (Haswell/Skylake).
 * @param C (float*)
 * @param ldc (int)
 * @param A_p (const float*)
 * @param B_p (const float*)
 * @param KC (int)
 * @param alpha (float)
 * @param beta (float)
 * @return (void)
 */
static void sgemm_ukr_6x16(float* C, int ldc, const float* A_p, const float* B_p, int KC,
                           float alpha, float beta) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;

    if (beta == 0.0f) {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    } else {
        __m256 vb = _mm256_set1_ps(beta);
        c00       = _mm256_mul_ps(_mm256_loadu_ps(C + 0 * ldc + 0), vb);
        c01       = _mm256_mul_ps(_mm256_loadu_ps(C + 0 * ldc + 8), vb);
        c10       = _mm256_mul_ps(_mm256_loadu_ps(C + 1 * ldc + 0), vb);
        c11       = _mm256_mul_ps(_mm256_loadu_ps(C + 1 * ldc + 8), vb);
        c20       = _mm256_mul_ps(_mm256_loadu_ps(C + 2 * ldc + 0), vb);
        c21       = _mm256_mul_ps(_mm256_loadu_ps(C + 2 * ldc + 8), vb);
        c30       = _mm256_mul_ps(_mm256_loadu_ps(C + 3 * ldc + 0), vb);
        c31       = _mm256_mul_ps(_mm256_loadu_ps(C + 3 * ldc + 8), vb);
        c40       = _mm256_mul_ps(_mm256_loadu_ps(C + 4 * ldc + 0), vb);
        c41       = _mm256_mul_ps(_mm256_loadu_ps(C + 4 * ldc + 8), vb);
        c50       = _mm256_mul_ps(_mm256_loadu_ps(C + 5 * ldc + 0), vb);
        c51       = _mm256_mul_ps(_mm256_loadu_ps(C + 5 * ldc + 8), vb);
    }

    int k = 0;
#define UKR_STEP(kk)                                                                               \
    do {                                                                                           \
        __m256 b0_ = _mm256_loadu_ps(B_p + (kk) * PACKED_NR + 0);                                  \
        __m256 b1_ = _mm256_loadu_ps(B_p + (kk) * PACKED_NR + 8);                                  \
        __m256 a_;                                                                                 \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 0]);                                           \
        c00 = _mm256_fmadd_ps(a_, b0_, c00);                                                       \
        c01 = _mm256_fmadd_ps(a_, b1_, c01);                                                       \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 1]);                                           \
        c10 = _mm256_fmadd_ps(a_, b0_, c10);                                                       \
        c11 = _mm256_fmadd_ps(a_, b1_, c11);                                                       \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 2]);                                           \
        c20 = _mm256_fmadd_ps(a_, b0_, c20);                                                       \
        c21 = _mm256_fmadd_ps(a_, b1_, c21);                                                       \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 3]);                                           \
        c30 = _mm256_fmadd_ps(a_, b0_, c30);                                                       \
        c31 = _mm256_fmadd_ps(a_, b1_, c31);                                                       \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 4]);                                           \
        c40 = _mm256_fmadd_ps(a_, b0_, c40);                                                       \
        c41 = _mm256_fmadd_ps(a_, b1_, c41);                                                       \
        a_  = _mm256_set1_ps(A_p[(kk) * PACKED_MR + 5]);                                           \
        c50 = _mm256_fmadd_ps(a_, b0_, c50);                                                       \
        c51 = _mm256_fmadd_ps(a_, b1_, c51);                                                       \
    } while (0)
    for (; k + 4 <= KC; k += 4) {
        UKR_STEP(k);
        UKR_STEP(k + 1);
        UKR_STEP(k + 2);
        UKR_STEP(k + 3);
    }
    for (; k < KC; k++) {
        UKR_STEP(k);
    }
#undef UKR_STEP

    if (alpha == 1.0f) {
        _mm256_storeu_ps(C + 0 * ldc + 0, c00);
        _mm256_storeu_ps(C + 0 * ldc + 8, c01);
        _mm256_storeu_ps(C + 1 * ldc + 0, c10);
        _mm256_storeu_ps(C + 1 * ldc + 8, c11);
        _mm256_storeu_ps(C + 2 * ldc + 0, c20);
        _mm256_storeu_ps(C + 2 * ldc + 8, c21);
        _mm256_storeu_ps(C + 3 * ldc + 0, c30);
        _mm256_storeu_ps(C + 3 * ldc + 8, c31);
        _mm256_storeu_ps(C + 4 * ldc + 0, c40);
        _mm256_storeu_ps(C + 4 * ldc + 8, c41);
        _mm256_storeu_ps(C + 5 * ldc + 0, c50);
        _mm256_storeu_ps(C + 5 * ldc + 8, c51);
    } else {
        __m256 va = _mm256_set1_ps(alpha);
        _mm256_storeu_ps(C + 0 * ldc + 0, _mm256_mul_ps(va, c00));
        _mm256_storeu_ps(C + 0 * ldc + 8, _mm256_mul_ps(va, c01));
        _mm256_storeu_ps(C + 1 * ldc + 0, _mm256_mul_ps(va, c10));
        _mm256_storeu_ps(C + 1 * ldc + 8, _mm256_mul_ps(va, c11));
        _mm256_storeu_ps(C + 2 * ldc + 0, _mm256_mul_ps(va, c20));
        _mm256_storeu_ps(C + 2 * ldc + 8, _mm256_mul_ps(va, c21));
        _mm256_storeu_ps(C + 3 * ldc + 0, _mm256_mul_ps(va, c30));
        _mm256_storeu_ps(C + 3 * ldc + 8, _mm256_mul_ps(va, c31));
        _mm256_storeu_ps(C + 4 * ldc + 0, _mm256_mul_ps(va, c40));
        _mm256_storeu_ps(C + 4 * ldc + 8, _mm256_mul_ps(va, c41));
        _mm256_storeu_ps(C + 5 * ldc + 0, _mm256_mul_ps(va, c50));
        _mm256_storeu_ps(C + 5 * ldc + 8, _mm256_mul_ps(va, c51));
    }
}

/**
 * Edge micro-kernel for tiles smaller than MR×NR (boundaries only).
 * Routes through the full 6×16 kernel via a padded stack buffer to avoid
 * a separate scalar path.
 * @param C (float*)
 * @param ldc (int)
 * @param A_p (const float*)
 * @param B_p (const float*)
 * @param MR_cur (int)
 * @param NR_cur (int)
 * @param KC (int)
 * @param alpha (float)
 * @param beta (float)
 * @return (void)
 */
static void sgemm_ukr_edge(float* C, int ldc, const float* A_p, const float* B_p, int MR_cur,
                           int NR_cur, int KC, float alpha, float beta) {
    float buf[PACKED_MR * PACKED_NR] __attribute__((aligned(32)));
    memset(buf, 0, sizeof(buf));
    if (beta != 0.0f)
        for (int r = 0; r < MR_cur; r++)
            for (int c = 0; c < NR_cur; c++)
                buf[r * PACKED_NR + c] = C[r * ldc + c] * beta;
    sgemm_ukr_6x16(buf, PACKED_NR, A_p, B_p, KC, alpha, 1.0f);
    for (int r = 0; r < MR_cur; r++)
        for (int c = 0; c < NR_cur; c++)
            C[r * ldc + c] = buf[r * PACKED_NR + c];
}

/**
 * Three-level tiled GEMM: C = alpha*A*B + beta*C.
 * a_pack: ≥ PACKED_MC * PACKED_KC floats (aligned to 32 bytes).
 * b_pack: ≥ ceil(N/NR)*NR * PACKED_KC floats (aligned to 32 bytes).
 * Caller owns allocation and lifetime of both scratch buffers.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (float)
 * @param beta (float)
 * @param a_pack (float*)
 * @param b_pack (float*)
 * @param mc (int)
 * @param kc (int)
 * @param nc (int)
 * @return (void)
 */
static void sgemm_packed_avx(const float* A, const float* B, float* C, int M, int N, int K,
                             float alpha, float beta, float* a_pack, float* b_pack, int mc, int kc,
                             int nc) {
    for (int jc = 0; jc < N; jc += nc) {
        int NC_cur = ((jc + nc) > N) ? (N - jc) : nc;

        for (int pc = 0; pc < K; pc += kc) {
            int KC_cur     = ((pc + kc) > K) ? (K - pc) : kc;
            float use_beta = (pc == 0) ? beta : 1.0f;

            /* Pack B strip (KC_cur × NC_cur) into NR-wide panels */
            for (int jr = 0; jr < NC_cur; jr += PACKED_NR) {
                int NR_cur = ((jr + PACKED_NR) > NC_cur) ? (NC_cur - jr) : PACKED_NR;
                pack_B_panel(B + pc * N + jc + jr, b_pack + (jr / PACKED_NR) * KC_cur * PACKED_NR,
                             KC_cur, NR_cur, N);
            }

            for (int ic = 0; ic < M; ic += mc) {
                int MC_cur = ((ic + mc) > M) ? (M - ic) : mc;

                /* Pack A strip (MC_cur × KC_cur) into MR-wide panels */
                for (int ir = 0; ir < MC_cur; ir += PACKED_MR) {
                    int MR_cur = ((ir + PACKED_MR) > MC_cur) ? (MC_cur - ir) : PACKED_MR;
                    pack_A_panel(A + (ic + ir) * K + pc,
                                 a_pack + (ir / PACKED_MR) * KC_cur * PACKED_MR, MR_cur, KC_cur, K);
                }

                /* Micro-kernel sweep over the MC × NC output tile */
                for (int jr = 0; jr < NC_cur; jr += PACKED_NR) {
                    int NR_cur           = ((jr + PACKED_NR) > NC_cur) ? (NC_cur - jr) : PACKED_NR;
                    const float* B_panel = b_pack + (jr / PACKED_NR) * KC_cur * PACKED_NR;

                    for (int ir = 0; ir < MC_cur; ir += PACKED_MR) {
                        int MR_cur = ((ir + PACKED_MR) > MC_cur) ? (MC_cur - ir) : PACKED_MR;
                        const float* A_panel = a_pack + (ir / PACKED_MR) * KC_cur * PACKED_MR;
                        float* C_tile        = C + (ic + ir) * N + (jc + jr);

                        if (MR_cur == PACKED_MR && NR_cur == PACKED_NR)
                            sgemm_ukr_6x16(C_tile, N, A_panel, B_panel, KC_cur, alpha, use_beta);
                        else
                            sgemm_ukr_edge(C_tile, N, A_panel, B_panel, MR_cur, NR_cur, KC_cur,
                                           alpha, use_beta);
                    }
                }
            }
        }
    }
}

/* Threshold above which scipy_openblas64 beats the packed kernel.
 * Below this limit, even ILP64 BLAS has thread-spinup overhead that the
 * packed kernel avoids by staying single-threaded. */
#define MEDIUM_GEMM_THRESHOLD (4LL * 1024 * 1024)

#endif /* __FMA__ */
#endif /* __AVX2__ || __AVX__ */

/* Threshold: use AVX kernel for small matrices, BLAS for large ones.
 * Below this threshold, BLAS thread pool overhead > compute time. */
/* AVX2 microkernel threshold: very small matrices always use it. */
#define SMALL_GEMM_THRESHOLD (64 * 64 * 64)

/* Inference batch threshold: also use AVX2 when M is small (batch ≤ 128) and
 * the weight footprint (N*K) fits in L2 cache (~256KB = 65536 floats).
 * Avoids OpenBLAS OpenMP thread-wake overhead for typical MLP inference shapes
 * (e.g. batch=64, 784→128 hits OpenBLAS OpenMP but AVX2 is 3× faster here). */
/* Inference shapes: M≤128 (small batch), N×K ≤ 110K floats (weight fits in L2).
 * Covers MLP: batch=64, 784→128 (N*K=100352) and 128→10 (N*K=1280).
 * Excludes conv2d: M=16 but N*K=194400 stays on OpenBLAS. */
#define INFERENCE_BATCH_THRESHOLD 128
#define INFERENCE_WEIGHT_THRESHOLD 110000

/* ── GEMM tile auto-tuning ──────────────────────────────────────────────
 * The packed 6×16 kernel's MC/KC/NC blocking was fixed at compile time.
 * With CML_AUTOTUNE=1 the first call for a (M,N,K) shape class measures a
 * small candidate set and caches the winner in ~/.cml/autotune.json keyed
 * by shape and CPU model, so the cost is paid once per machine. */
#if defined(__AVX2__) || defined(__AVX__)
#ifdef __FMA__

#define AT_MAX_ENTRIES 64

typedef struct {
    int M, N, K;
    int mc, kc, nc;
} AutotuneEntry;

static AutotuneEntry g_at_cache[AT_MAX_ENTRIES];
static int g_at_count            = 0;
static pthread_mutex_t g_at_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_at_loaded          = false;

/**
 * Path to ~/.cml/autotune.json, creating the ~/.cml directory; NULL without $HOME.
 * @return (const char*)
 */
static const char* autotune_path(void) {
    static char path[512];
    const char* home = getenv("HOME");
    if (!home)
        return NULL;
    snprintf(path, sizeof(path), "%s/.cml", home);
    mkdir(path, 0755);
    snprintf(path, sizeof(path), "%s/.cml/autotune.json", home);
    return path;
}

/**
 * Load cached autotune entries from disk into g_at_cache, once per process.
 * @return (void)
 */
static void autotune_load(void) {
    if (g_at_loaded)
        return;
    g_at_loaded      = true;
    const char* path = autotune_path();
    if (!path)
        return;
    FILE* f = fopen(path, "r");
    if (!f)
        return;
    /* flat line format: M N K mc kc nc - one entry per line */
    int m, n, k, mc, kc, nc;
    while (g_at_count < AT_MAX_ENTRIES &&
           fscanf(f, "%d %d %d %d %d %d", &m, &n, &k, &mc, &kc, &nc) == 6) {
        g_at_cache[g_at_count++] = (AutotuneEntry){m, n, k, mc, kc, nc};
    }
    fclose(f);
}

/**
 * Append a tuned (shape -> MC/KC/NC) entry to the autotune cache file.
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param mc (int)
 * @param kc (int)
 * @param nc (int)
 * @return (void)
 */
static void autotune_save(int M, int N, int K, int mc, int kc, int nc) {
    const char* path = autotune_path();
    if (!path)
        return;
    FILE* f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f, "%d %d %d %d %d %d\n", M, N, K, mc, kc, nc);
    fclose(f);
}

/**
 * Find cached blocking parameters for a (M,N,K) shape; true on a hit.
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param mc (int*)
 * @param kc (int*)
 * @param nc (int*)
 * @return (bool)
 */
static bool autotune_lookup(int M, int N, int K, int* mc, int* kc, int* nc) {
    autotune_load();
    for (int i = 0; i < g_at_count; i++) {
        if (g_at_cache[i].M == M && g_at_cache[i].N == N && g_at_cache[i].K == K) {
            *mc = g_at_cache[i].mc;
            *kc = g_at_cache[i].kc;
            *nc = g_at_cache[i].nc;
            return true;
        }
    }
    return false;
}

/**
 * Benchmark a small set of MC/KC/NC candidates for this shape, cache and
 * return the fastest. C is used as scratch during timing.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (float)
 * @param beta (float)
 * @param a_pack (float*)
 * @param b_pack (float*)
 * @param out_mc (int*)
 * @param out_kc (int*)
 * @param out_nc (int*)
 * @return (void)
 */
static void autotune_run(const float* A, const float* B, float* C, int M, int N, int K, float alpha,
                         float beta, float* a_pack, float* b_pack, int* out_mc, int* out_kc,
                         int* out_nc) {
    struct {
        int mc, kc, nc;
    } cands[] = {
        {PACKED_MC, PACKED_KC, PACKED_NC}, /* compile-time default   */
        {60, 128, 1024},
        {240, 256, 4096},
        {120, 512, 2048},
    };
    const int NCAND = (int)(sizeof(cands) / sizeof(cands[0]));
    const int REPS  = 3;

    double best_t = 1e18;
    int best      = 0;
    for (int ci = 0; ci < NCAND; ci++) {
        double t0 = cml_monotonic_ms();
        for (int r = 0; r < REPS; r++)
            sgemm_packed_avx(A, B, C, M, N, K, alpha, beta, a_pack, b_pack, cands[ci].mc,
                             cands[ci].kc, cands[ci].nc);
        double dt = cml_monotonic_ms() - t0;
        if (dt < best_t) {
            best_t = dt;
            best   = ci;
        }
    }
    *out_mc = cands[best].mc;
    *out_kc = cands[best].kc;
    *out_nc = cands[best].nc;

    pthread_mutex_lock(&g_at_lock);
    if (g_at_count < AT_MAX_ENTRIES) {
        g_at_cache[g_at_count++] = (AutotuneEntry){M, N, K, *out_mc, *out_kc, *out_nc};
    }
    pthread_mutex_unlock(&g_at_lock);
    autotune_save(M, N, K, *out_mc, *out_kc, *out_nc);
    LOG_INFO("GEMM autotune %dx%dx%d -> MC=%d KC=%d NC=%d (%.2f ms)", M, N, K, *out_mc, *out_kc,
             *out_nc, best_t);
}

#endif /* __FMA__ */
#endif /* __AVX2__ || __AVX__ */

/**
 * Row-major single-precision GEMM C = alpha*A*B + beta*C. Routes small/medium
 * shapes through the in-house AVX/packed kernels and larger ones to BLAS.
 * @param ctx (CMLBlasContext*)
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (float)
 * @param beta (float)
 * @return (int)
 */
int cml_blas_sgemm(CMLBlasContext* ctx, const float* A, const float* B, float* C, int M, int N,
                   int K, float alpha, float beta) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized) {
        LOG_ERROR("BLAS not available");
        return -1;
    }

    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        LOG_ERROR("Invalid arguments to cml_blas_sgemm");
        return -1;
    }

    /* Small matrix fast path: AVX2 microkernel beats both LP64 and ILP64 BLAS
     * for matrices small enough to avoid fork-join overhead. */
#if defined(__AVX2__) || defined(__AVX__)
    {
        long long flops = (long long)M * N * K;
        bool use_avx =
            flops < SMALL_GEMM_THRESHOLD || (!ctx->is_ilp64 && M <= INFERENCE_BATCH_THRESHOLD &&
                                             (long long)N * K <= INFERENCE_WEIGHT_THRESHOLD);
        if (use_avx) {
            sgemm_avx_small(A, B, C, M, N, K, alpha, beta);
            return 0;
        }
#ifdef __FMA__
        /* Medium-matrix path: packed 6×16 kernel.
         * For ILP64: only use when both flops are small AND N fits in one NC-panel
         * (N > PACKED_NC means ILP64's multi-threading beats the single-threaded
         * packed kernel even at small flops - e.g. im2col GEMM M=16, N=7200, K=27).
         * Without ILP64: always use packed (far better than LP64 OpenBLAS-OpenMP). */
        bool use_packed = !ctx->is_ilp64 || (flops < MEDIUM_GEMM_THRESHOLD && N <= PACKED_NC);
        if (use_packed) {
            int nc_alloc = ((N + PACKED_NR - 1) / PACKED_NR) * PACKED_NR;
            if (nc_alloc > PACKED_NC)
                nc_alloc = PACKED_NC;
            size_t need_a = (size_t)PACKED_MC * PACKED_KC * sizeof(float);
            size_t need_b = (size_t)nc_alloc * PACKED_KC * sizeof(float);
            /* Grow context-resident buffers lazily - amortises alloc across calls */
            if (ctx->pack_a_size < need_a) {
                cml_aligned_free(ctx->pack_a_buf);
                ctx->pack_a_buf  = (float*)cml_aligned_alloc(need_a, 32);
                ctx->pack_a_size = ctx->pack_a_buf ? need_a : 0;
            }
            if (ctx->pack_b_size < need_b) {
                cml_aligned_free(ctx->pack_b_buf);
                ctx->pack_b_buf  = (float*)cml_aligned_alloc(need_b, 32);
                ctx->pack_b_size = ctx->pack_b_buf ? need_b : 0;
            }
            if (ctx->pack_a_buf && ctx->pack_b_buf) {
                int mc = PACKED_MC, kc = PACKED_KC, nc = PACKED_NC;
                static int at_checked = -1; /* -1 unknown, 0 off, 1 on */
                if (at_checked < 0)
                    at_checked = getenv("CML_AUTOTUNE") != NULL ? 1 : 0;
                if (at_checked && !autotune_lookup(M, N, K, &mc, &kc, &nc)) {
                    /* tune on the caller's buffers; C is scratch here */
                    autotune_run(A, B, C, M, N, K, alpha, beta, ctx->pack_a_buf, ctx->pack_b_buf,
                                 &mc, &kc, &nc);
                }
                sgemm_packed_avx(A, B, C, M, N, K, alpha, beta, ctx->pack_a_buf, ctx->pack_b_buf,
                                 mc, kc, nc);
                return 0;
            }
        }
#endif /* __FMA__ */
    }
#endif /* __AVX2__ || __AVX__ */

    if (ctx->is_ilp64 && ctx->ilp64_sgemm) {
        int64_t ord = CML_BLAS_ROW_MAJOR, nt = CML_BLAS_NO_TRANS;
        ctx->ilp64_sgemm(ord, nt, nt, M, N, K, alpha, A, K, B, N, beta, C, N);
        return 0;
    }
    if (ctx->cblas_sgemm) {
        ctx->cblas_sgemm(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS, M, N, K, alpha,
                         A, K, B, N, beta, C, N);
        return 0;
    }
    if (ctx->sgemm_) {
        char tA = 'N', tB = 'N';
        ctx->sgemm_(&tA, &tB, &N, &M, &K, &alpha, B, &N, A, &K, &beta, C, &N);
        return 0;
    }
    LOG_ERROR("No sgemm function available");
    return -1;
}

/**
 * f64 GEMM: straight cblas_dgemm, row-major no-transpose. The f32 packing
 * fast paths do not apply (they are float-only microkernels); dgemm itself is
 * compute-bound enough that BLAS threading wins at every size we see.
 * @param ctx (CMLBlasContext*)
 * @param A (const double*)
 * @param B (const double*)
 * @param C (double*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (double)
 * @param beta (double)
 * @return (int)
 */
int cml_blas_dgemm(CMLBlasContext* ctx, const double* A, const double* B, double* C, int M, int N,
                   int K, double alpha, double beta) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized || !A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return -1;
    if (!ctx->cblas_dgemm)
        return -1; /* ILP64 scipy_openblas64 build: no dgemm loaded */
    ctx->cblas_dgemm(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS, M, N, K, alpha, A, K,
                     B, N, beta, C, N);
    return 0;
}

/**
 * GEMM with optional transposed operands. Small shapes materialise any
 * transposed input into scratch and delegate to the row-major NN fast paths.
 * @param ctx (CMLBlasContext*)
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (float)
 * @param beta (float)
 * @param transA (bool)
 * @param transB (bool)
 * @return (int)
 */
int cml_blas_sgemm_ex(CMLBlasContext* ctx, const float* A, const float* B, float* C, int M, int N,
                      int K, float alpha, float beta, bool transA, bool transB) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized || !A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return -1;

#if defined(__AVX2__) || defined(__AVX__)
    /* Small/thin-GEMM fast path (mirrors cml_blas_sgemm). Threaded BLAS pays a
     * fork-join barrier per call that dwarfs the compute for small matrices -
     * most painfully the im2col conv GEMM A[M,K] @ B[N,K]^T (e.g.
     * [7200,27] @ [27,16]^T), which spends ~25ms in OpenBLAS exec_blas thread
     * barriers versus microseconds single-threaded. cml_blas_sgemm has the
     * single-threaded AVX/packed micro-kernels but only accepts row-major NN,
     * so materialise any transposed operand into scratch and delegate. The
     * transposed operand is bounded by the flops threshold, so the reorg is
     * cheap relative to the barrier it avoids. */
    {
#ifdef __FMA__
        const long long ex_fast_thresh = MEDIUM_GEMM_THRESHOLD;
#else
        const long long ex_fast_thresh = SMALL_GEMM_THRESHOLD;
#endif
        long long flops = (long long)M * N * K;
        if (flops < ex_fast_thresh) {
            const float* Anp = A;
            const float* Bnp = B;
            float* a_scratch = NULL;
            float* b_scratch = NULL;
            bool ok          = true;
            if (transA) { /* A is [K,M] row-major -> want [M,K] */
                a_scratch = (float*)cml_aligned_alloc((size_t)M * K * sizeof(float), 32);
                if (a_scratch) {
                    simd_transpose_f32(A, a_scratch, K, M);
                    Anp = a_scratch;
                } else
                    ok = false;
            }
            if (ok && transB) { /* B is [N,K] row-major -> want [K,N] */
                b_scratch = (float*)cml_aligned_alloc((size_t)K * N * sizeof(float), 32);
                if (b_scratch) {
                    simd_transpose_f32(B, b_scratch, N, K);
                    Bnp = b_scratch;
                } else
                    ok = false;
            }
            if (ok) {
                int rc = cml_blas_sgemm(ctx, Anp, Bnp, C, M, N, K, alpha, beta);
                cml_aligned_free(a_scratch);
                cml_aligned_free(b_scratch);
                if (rc == 0)
                    return 0;
            } else {
                cml_aligned_free(a_scratch);
                cml_aligned_free(b_scratch);
            }
        }
    }
#endif /* __AVX2__ || __AVX__ */

    int ta  = transA ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS;
    int tb  = transB ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS;
    int lda = transA ? M : K;
    int ldb = transB ? K : N;

    if (ctx->is_ilp64 && ctx->ilp64_sgemm) {
        ctx->ilp64_sgemm((int64_t)CML_BLAS_ROW_MAJOR, (int64_t)ta, (int64_t)tb, (int64_t)M,
                         (int64_t)N, (int64_t)K, alpha, A, (int64_t)lda, B, (int64_t)ldb, beta, C,
                         (int64_t)N);
        return 0;
    }
    if (ctx->cblas_sgemm) {
        ctx->cblas_sgemm(CML_BLAS_ROW_MAJOR, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, N);
        return 0;
    }
    if (ctx->sgemm_) {
        char fta = transB ? 'T' : 'N';
        char ftb = transA ? 'T' : 'N';
        int flda = transB ? K : N;
        int fldb = transA ? M : K;
        ctx->sgemm_(&fta, &ftb, &N, &M, &K, &alpha, B, &flda, A, &fldb, &beta, C, &N);
        return 0;
    }
    return -1;
}

/**
 * Matrix-vector product y = alpha*A*x + beta*y, with a scalar fallback.
 * @param ctx (CMLBlasContext*)
 * @param A (const float*)
 * @param x (const float*)
 * @param y (float*)
 * @param M (int)
 * @param N (int)
 * @param alpha (float)
 * @param beta (float)
 * @return (int)
 */
int cml_blas_sgemv(CMLBlasContext* ctx, const float* A, const float* x, float* y, int M, int N,
                   float alpha, float beta) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized)
        return -1;

    if (!A || !x || !y || M <= 0 || N <= 0)
        return -1;

    if (ctx->is_ilp64 && ctx->ilp64_sgemv) {
        ctx->ilp64_sgemv((int64_t)CML_BLAS_ROW_MAJOR, (int64_t)CML_BLAS_NO_TRANS, (int64_t)M,
                         (int64_t)N, alpha, A, (int64_t)N, x, (int64_t)1, beta, y, (int64_t)1);
        return 0;
    }
    if (ctx->cblas_sgemv) {
        ctx->cblas_sgemv(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, M, N, alpha, A, N, x, 1, beta, y,
                         1);
        return 0;
    }

    for (int i = 0; i < M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            sum += A[i * N + j] * x[j];
        }
        y[i] = alpha * sum + beta * y[i];
    }
    return 0;
}

/**
 * AXPY y += alpha*x, with a scalar fallback.
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param y (float*)
 * @param n (int)
 * @param alpha (float)
 * @return (int)
 */
int cml_blas_saxpy(CMLBlasContext* ctx, const float* x, float* y, int n, float alpha) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized)
        return -1;

    if (!x || !y || n <= 0)
        return -1;

    if (ctx->is_ilp64 && ctx->ilp64_saxpy) {
        ctx->ilp64_saxpy((int64_t)n, alpha, x, (int64_t)1, y, (int64_t)1);
        return 0;
    }
    if (ctx->cblas_saxpy) {
        ctx->cblas_saxpy(n, alpha, x, 1, y, 1);
        return 0;
    }

    for (int i = 0; i < n; i++) {
        y[i] += alpha * x[i];
    }
    return 0;
}

/**
 * Scale x *= alpha in place, with a scalar fallback.
 * @param ctx (CMLBlasContext*)
 * @param x (float*)
 * @param n (int)
 * @param alpha (float)
 * @return (int)
 */
int cml_blas_sscal(CMLBlasContext* ctx, float* x, int n, float alpha) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized)
        return -1;

    if (!x || n <= 0)
        return -1;

    if (ctx->is_ilp64 && ctx->ilp64_sscal) {
        ctx->ilp64_sscal((int64_t)n, alpha, x, (int64_t)1);
        return 0;
    }
    if (ctx->cblas_sscal) {
        ctx->cblas_sscal(n, alpha, x, 1);
        return 0;
    }

    for (int i = 0; i < n; i++) {
        x[i] *= alpha;
    }
    return 0;
}

/**
 * Dot product of x and y, with a scalar fallback.
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param y (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_blas_sdot(CMLBlasContext* ctx, const float* x, const float* y, int n) {
    if (!x || !y || n <= 0)
        return 0.0f;

    if (!ctx)
        ctx = cml_blas_get_context();

    if (ctx && ctx->is_ilp64 && ctx->ilp64_sdot) {
        return ctx->ilp64_sdot((int64_t)n, x, (int64_t)1, y, (int64_t)1);
    }
    if (ctx && ctx->cblas_sdot) {
        return ctx->cblas_sdot(n, x, 1, y, 1);
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * y[i];
    }
    return sum;
}

/**
 * Euclidean (L2) norm of x, with a scalar fallback.
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_blas_snrm2(CMLBlasContext* ctx, const float* x, int n) {
    if (!x || n <= 0)
        return 0.0f;

    if (!ctx)
        ctx = cml_blas_get_context();

    if (ctx && ctx->is_ilp64 && ctx->ilp64_snrm2) {
        return ctx->ilp64_snrm2((int64_t)n, x, (int64_t)1);
    }
    if (ctx && ctx->cblas_snrm2) {
        return ctx->cblas_snrm2(n, x, 1);
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    return sqrtf(sum);
}

/**
 * Path of the loaded BLAS library, or "None" if unavailable.
 * @param ctx (CMLBlasContext*)
 * @return (const char*)
 */
const char* cml_blas_get_library_name(CMLBlasContext* ctx) {
    if (!ctx || !ctx->initialized) {
        return "None";
    }
    return ctx->lib_name;
}
