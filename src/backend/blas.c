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

static CMLBlasContext* g_blas_ctx  = NULL;
static pthread_mutex_t g_pack_lock = PTHREAD_MUTEX_INITIALIZER;

static const char* ilp64_library_paths[] = {
#ifdef __linux__
    "/usr/local/lib/python3/dist-packages/numpy.libs/libscipy_openblas64_.so",
    "libscipy_openblas64_.so",
#endif
    NULL};

static const char* blas_library_paths[] = {
#ifdef __linux__
    "libmkl_rt.so",
    "libmkl_rt.so.2",
    "libmkl_rt.so.1",
    "libblis.so",
    "libblis.so.4",
    "libblis.so.3",
    "libopenblas.so.0",
    "libopenblas.so",
    "libatlas.so",
    "libcblas.so.3",
    "libcblas.so",
    "libblas.so.3",
    "libblas.so",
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

    void (*openblas_set)(int) = LIB_SYM(ctx->lib_handle, "openblas_set_num_threads");
    if (openblas_set) {
        if (!getenv("OPENBLAS_NUM_THREADS") && !getenv("OMP_NUM_THREADS")) {
            openblas_set(ctx->max_threads);
        }
        ctx->fn_set_threads = openblas_set;
        ctx->is_openblas    = true;
        return;
    }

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
    CMLBlasContext* ctx =
        atomic_load_explicit((_Atomic(CMLBlasContext*)*)&g_blas_ctx, memory_order_acquire);
    if (ctx)
        return ctx;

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

    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) {
            __m256 a_mk = _mm256_set1_ps(alpha * A[m * K + k]);
            int n       = 0;
            for (; n + 16 <= N; n += 16) {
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
            float a_scalar = alpha * A[m * K + k];
            for (; n < N; n++)
                C[m * N + n] += a_scalar * B[k * N + n];
        }
    }
}

#ifdef __FMA__
#define PACKED_MR 6
#define PACKED_NR 16
#define PACKED_MC 120
#define PACKED_KC 256
#define PACKED_NC 2048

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
            dst[k * PACKED_NR + n] = src[(size_t)k * (size_t)ldb + (size_t)n];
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
            dst[k * PACKED_MR + m] = src[(size_t)m * (size_t)lda + (size_t)k];
        for (; m < PACKED_MR; m++)
            dst[k * PACKED_MR + m] = 0.0f;
    }
}

/**
 * 6x16 FMA micro-kernel over packed A and B panels.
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
    c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();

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

    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(beta);
#define UKR_STORE(off, acc)                                                                        \
    _mm256_storeu_ps(                                                                              \
        C + (off), beta == 0.0f                                                                    \
                       ? _mm256_mul_ps(va, acc)                                                    \
                       : _mm256_fmadd_ps(va, acc, _mm256_mul_ps(vb, _mm256_loadu_ps(C + (off)))))
    UKR_STORE(0 * ldc + 0, c00);
    UKR_STORE(0 * ldc + 8, c01);
    UKR_STORE(1 * ldc + 0, c10);
    UKR_STORE(1 * ldc + 8, c11);
    UKR_STORE(2 * ldc + 0, c20);
    UKR_STORE(2 * ldc + 8, c21);
    UKR_STORE(3 * ldc + 0, c30);
    UKR_STORE(3 * ldc + 8, c31);
    UKR_STORE(4 * ldc + 0, c40);
    UKR_STORE(4 * ldc + 8, c41);
    UKR_STORE(5 * ldc + 0, c50);
    UKR_STORE(5 * ldc + 8, c51);
#undef UKR_STORE
}

/**
 * Edge micro-kernel for partial tiles, run through the 6x16 kernel via a padded buffer.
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
                buf[r * PACKED_NR + c] = C[r * ldc + c];
    sgemm_ukr_6x16(buf, PACKED_NR, A_p, B_p, KC, alpha, beta);
    for (int r = 0; r < MR_cur; r++)
        for (int c = 0; c < NR_cur; c++)
            C[r * ldc + c] = buf[r * PACKED_NR + c];
}

/**
 * Three-level tiled GEMM C = alpha*A*B + beta*C using caller-owned pack buffers.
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

            for (int jr = 0; jr < NC_cur; jr += PACKED_NR) {
                int NR_cur = ((jr + PACKED_NR) > NC_cur) ? (NC_cur - jr) : PACKED_NR;
                pack_B_panel(B + (size_t)pc * (size_t)N + (size_t)(jc + jr),
                             b_pack + (jr / PACKED_NR) * KC_cur * PACKED_NR, KC_cur, NR_cur, N);
            }

            for (int ic = 0; ic < M; ic += mc) {
                int MC_cur = ((ic + mc) > M) ? (M - ic) : mc;

                for (int ir = 0; ir < MC_cur; ir += PACKED_MR) {
                    int MR_cur = ((ir + PACKED_MR) > MC_cur) ? (MC_cur - ir) : PACKED_MR;
                    pack_A_panel(A + (size_t)(ic + ir) * (size_t)K + (size_t)pc,
                                 a_pack + (ir / PACKED_MR) * KC_cur * PACKED_MR, MR_cur, KC_cur, K);
                }

                for (int jr = 0; jr < NC_cur; jr += PACKED_NR) {
                    int NR_cur           = ((jr + PACKED_NR) > NC_cur) ? (NC_cur - jr) : PACKED_NR;
                    const float* B_panel = b_pack + (jr / PACKED_NR) * KC_cur * PACKED_NR;

                    for (int ir = 0; ir < MC_cur; ir += PACKED_MR) {
                        int MR_cur = ((ir + PACKED_MR) > MC_cur) ? (MC_cur - ir) : PACKED_MR;
                        const float* A_panel = a_pack + (ir / PACKED_MR) * KC_cur * PACKED_MR;
                        float* C_tile = C + (size_t)(ic + ir) * (size_t)N + (size_t)(jc + jr);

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

#define MEDIUM_GEMM_THRESHOLD (4LL * 1024 * 1024)

#endif
#endif

#define SMALL_GEMM_THRESHOLD (64 * 64 * 64)

#define INFERENCE_BATCH_THRESHOLD 128
#define INFERENCE_WEIGHT_THRESHOLD 110000

#if defined(__AVX2__) || defined(__AVX__)
#ifdef __FMA__

#define AT_MAX_ENTRIES 64
#define AT_MAX_MC 240
#define AT_MAX_KC 512
#define AT_MAX_NC 4096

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
    int m, n, k, mc, kc, nc;
    while (g_at_count < AT_MAX_ENTRIES &&
           fscanf(f, "%d %d %d %d %d %d", &m, &n, &k, &mc, &kc, &nc) == 6) {
        if (mc <= 0 || mc > AT_MAX_MC || mc % PACKED_MR || kc <= 0 || kc > AT_MAX_KC || nc <= 0 ||
            nc > AT_MAX_NC || nc % PACKED_NR)
            continue;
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
    bool hit = false;
    pthread_mutex_lock(&g_at_lock);
    autotune_load();
    for (int i = 0; i < g_at_count; i++) {
        if (g_at_cache[i].M == M && g_at_cache[i].N == N && g_at_cache[i].K == K) {
            *mc = g_at_cache[i].mc;
            *kc = g_at_cache[i].kc;
            *nc = g_at_cache[i].nc;
            hit = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_at_lock);
    return hit;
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
        {PACKED_MC, PACKED_KC, PACKED_NC},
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

#endif
#endif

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
        bool use_packed = !ctx->is_ilp64 || (flops < MEDIUM_GEMM_THRESHOLD && N <= PACKED_NC);
        if (use_packed) {
            static int at_checked = -1;
            if (at_checked < 0)
                at_checked = getenv("CML_AUTOTUNE") != NULL ? 1 : 0;
            int max_mc   = at_checked ? AT_MAX_MC : PACKED_MC;
            int max_kc   = at_checked ? AT_MAX_KC : PACKED_KC;
            int max_nc   = at_checked ? AT_MAX_NC : PACKED_NC;
            int nc_alloc = ((N + PACKED_NR - 1) / PACKED_NR) * PACKED_NR;
            if (nc_alloc > max_nc)
                nc_alloc = max_nc;
            size_t need_a = (size_t)max_mc * max_kc * sizeof(float);
            size_t need_b = (size_t)nc_alloc * max_kc * sizeof(float);
            bool shared   = pthread_mutex_trylock(&g_pack_lock) == 0;
            float* pa     = NULL;
            float* pb     = NULL;
            if (shared) {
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
                pa = ctx->pack_a_buf;
                pb = ctx->pack_b_buf;
            } else {
                pa = (float*)cml_aligned_alloc(need_a, 32);
                pb = (float*)cml_aligned_alloc(need_b, 32);
            }
            if (pa && pb) {
                int mc = PACKED_MC, kc = PACKED_KC, nc = PACKED_NC;
                if (at_checked && beta == 0.0f && !autotune_lookup(M, N, K, &mc, &kc, &nc)) {
                    autotune_run(A, B, C, M, N, K, alpha, beta, pa, pb, &mc, &kc, &nc);
                }
                sgemm_packed_avx(A, B, C, M, N, K, alpha, beta, pa, pb, mc, kc, nc);
            }
            bool ran = pa && pb;
            if (shared) {
                pthread_mutex_unlock(&g_pack_lock);
            } else {
                cml_aligned_free(pa);
                cml_aligned_free(pb);
            }
            if (ran)
                return 0;
        }
#endif
    }
#endif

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
 * f64 GEMM via cblas_dgemm, row-major, no transpose.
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
        return -1;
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
            if (transA) {
                a_scratch = (float*)cml_aligned_alloc((size_t)M * K * sizeof(float), 32);
                if (a_scratch) {
                    simd_transpose_f32(A, a_scratch, K, M);
                    Anp = a_scratch;
                } else
                    ok = false;
            }
            if (ok && transB) {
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
#endif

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
            sum += A[(size_t)i * (size_t)N + (size_t)j] * x[j];
        }
        y[i] = beta == 0.0f ? alpha * sum : alpha * sum + beta * y[i];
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
