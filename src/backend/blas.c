#include "backend/blas.h"
#include "backend/threadpool.h"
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

static pthread_mutex_t g_blas_lock     = PTHREAD_MUTEX_INITIALIZER;
static pthread_rwlock_t g_product_lock = PTHREAD_RWLOCK_INITIALIZER;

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
 * Load the LP64 CBLAS functions from the open library, or Fortran sgemm_ if cblas_sgemm is absent.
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
    ctx->cblas_cgemm = LIB_SYM(ctx->lib_handle, "cblas_cgemm");
    ctx->cblas_zgemm = LIB_SYM(ctx->lib_handle, "cblas_zgemm");
    ctx->cblas_dtrsm = LIB_SYM(ctx->lib_handle, "cblas_dtrsm");
    ctx->dgetrf_     = LIB_SYM(ctx->lib_handle, "dgetrf_");
    ctx->dsyevd_     = LIB_SYM(ctx->lib_handle, "dsyevd_");
    ctx->dgesdd_     = LIB_SYM(ctx->lib_handle, "dgesdd_");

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
 * Return the default BLAS thread count, half the online CPUs.
 * @return int - at least 1
 */
static int default_thread_count(void) {
    int ncpus = 1;
#ifdef __linux__
    ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    return ncpus > 1 ? ncpus / 2 : 1;
}

#define OPENBLAS_OPENMP 2

/**
 * Detect MKL, OpenBLAS or BLIS and set its thread count; OpenMP OpenBLAS needs it set explicitly.
 * @param ctx (CMLBlasContext*)
 * @return (void)
 */
static void tune_blas_threading(CMLBlasContext* ctx) {
    if (!ctx || !ctx->lib_handle)
        return;

    ctx->max_threads  = default_thread_count();
    ctx->cur_threads  = ctx->max_threads;
    ctx->live_threads = ctx->max_threads;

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
        int (*parallel)(void) = LIB_SYM(ctx->lib_handle, "openblas_get_parallel");
        bool openmp           = parallel && parallel() == OPENBLAS_OPENMP;
        const char* env       = getenv("OPENBLAS_NUM_THREADS");
        if (!env)
            env = getenv("OMP_NUM_THREADS");
        if (openmp && env && atoi(env) > 0)
            ctx->max_threads = ctx->cur_threads = ctx->live_threads = atoi(env);
        if (openmp || !env) {
            openblas_set(ctx->max_threads);
            ctx->auto_threads = true;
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
 * Open the first usable BLAS library, trying BLAS_LIB first; NULL if none or CML_NO_BLAS is set.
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
 * Close the BLAS library and free the context, clearing the global context if it is the same.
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
    pthread_rwlock_wrlock(&g_product_lock);
    if (ctx->is_ilp64) {
        if (ctx->ilp64_set_threads) {
            ctx->ilp64_set_threads((int64_t)n);
            applied = true;
        }
    } else if (ctx->fn_set_threads) {
        ctx->fn_set_threads(n);
        applied = true;
    }
    if (applied) {
        ctx->cur_threads  = n;
        ctx->live_threads = n;
    }
    pthread_rwlock_unlock(&g_product_lock);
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

#endif

#define SMALL_GEMM_THRESHOLD (64 * 64 * 64)
#define THREADED_GEMM_THRESHOLD (8ll << 20)
#define GEMM_PIECE (512ll << 10)
#define GEMM_SPLIT_ALIGN 16

/**
 * Start a library product, giving OpenBLAS one thread when it is too small to share.
 * @param ctx (CMLBlasContext*)
 * @param flops (long long) - multiply-adds
 * @return (void)
 */
static void product_begin(CMLBlasContext* ctx, long long flops) {
    if (ctx->auto_threads && pthread_rwlock_trywrlock(&g_product_lock) == 0) {
        int want = flops < THREADED_GEMM_THRESHOLD ? 1 : ctx->cur_threads;
        if (ctx->live_threads != want) {
            ctx->fn_set_threads(want);
            ctx->live_threads = want;
        }
        pthread_rwlock_unlock(&g_product_lock);
    }
    pthread_rwlock_rdlock(&g_product_lock);
}

/**
 * Finish a product started with product_begin.
 * @return (void)
 */
static void product_end(void) { pthread_rwlock_unlock(&g_product_lock); }

/**
 * Hold OpenBLAS at one thread so that pool tasks can each run products with cml_blas_sgemm_ld.
 * @param ctx (CMLBlasContext*) - NULL when no library is loaded
 * @return (bool) - false when the library's thread count is not ours to change; nothing is held
 */
bool cml_blas_serial_begin(CMLBlasContext* ctx) {
    if (!ctx)
        return true;
    if (!ctx->auto_threads)
        return false;
    pthread_rwlock_rdlock(&g_product_lock);
    while (ctx->live_threads != 1) {
        pthread_rwlock_unlock(&g_product_lock);
        pthread_rwlock_wrlock(&g_product_lock);
        ctx->fn_set_threads(1);
        ctx->live_threads = 1;
        pthread_rwlock_unlock(&g_product_lock);
        pthread_rwlock_rdlock(&g_product_lock);
    }
    return true;
}

/**
 * End a region started by a successful cml_blas_serial_begin.
 * @param ctx (CMLBlasContext*)
 * @return (void)
 */
void cml_blas_serial_end(CMLBlasContext* ctx) {
    if (ctx)
        product_end();
}

/**
 * Row vector times matrix, c = alpha*a*op(B) + beta*c; false when the library has no sgemv.
 * @param ctx (CMLBlasContext*)
 * @param p (const CMLGemm*)
 * @return (bool)
 */
static bool gemm_one_row(CMLBlasContext* ctx, const CMLGemm* p) {
    if (!ctx->cblas_sgemv)
        return false;
    if (p->beta == 0.0f)
        memset(p->C, 0, (size_t)p->N * sizeof(float));
    int rows = p->transB ? p->N : p->K, cols = p->transB ? p->K : p->N;
    ctx->cblas_sgemv(CML_BLAS_ROW_MAJOR, p->transB ? CML_BLAS_NO_TRANS : CML_BLAS_TRANS, rows, cols,
                     p->alpha, p->B, p->ldb, p->A, p->transA ? p->lda : 1, p->beta, p->C, 1);
    return true;
}

/**
 * Call the loaded library's row-major float32 GEMM; -1 when it exports none.
 * @param ctx (CMLBlasContext*)
 * @param p (const CMLGemm*)
 * @return (int)
 */
static int sgemm_dispatch(CMLBlasContext* ctx, const CMLGemm* p) {
    if (p->M == 1 && gemm_one_row(ctx, p))
        return 0;

    int ta = p->transA ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS;
    int tb = p->transB ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS;

    if (ctx->is_ilp64 && ctx->ilp64_sgemm) {
        ctx->ilp64_sgemm((int64_t)CML_BLAS_ROW_MAJOR, (int64_t)ta, (int64_t)tb, (int64_t)p->M,
                         (int64_t)p->N, (int64_t)p->K, p->alpha, p->A, (int64_t)p->lda, p->B,
                         (int64_t)p->ldb, p->beta, p->C, (int64_t)p->ldc);
        return 0;
    }
    if (ctx->cblas_sgemm) {
        ctx->cblas_sgemm(CML_BLAS_ROW_MAJOR, ta, tb, p->M, p->N, p->K, p->alpha, p->A, p->lda, p->B,
                         p->ldb, p->beta, p->C, p->ldc);
        return 0;
    }
    if (ctx->sgemm_) {
        char fta = p->transB ? 'T' : 'N';
        char ftb = p->transA ? 'T' : 'N';
        ctx->sgemm_(&fta, &ftb, &p->N, &p->M, &p->K, &p->alpha, p->B, &p->ldb, p->A, &p->lda,
                    &p->beta, p->C, &p->ldc);
        return 0;
    }
    return -1;
}

/**
 * Run one product on the calling thread, inside a cml_blas_serial_begin region when tasks share it.
 * @param ctx (CMLBlasContext*) - NULL for plain loops
 * @param p (const CMLGemm*)
 * @return (void)
 */
void cml_blas_sgemm_ld(CMLBlasContext* ctx, const CMLGemm* p) {
#if defined(__AVX2__) || defined(__AVX__)
    if (!p->transA && !p->transB && p->lda == p->K && p->ldb == p->N && p->ldc == p->N &&
        (long long)p->M * p->N * p->K < SMALL_GEMM_THRESHOLD) {
        sgemm_avx_small(p->A, p->B, p->C, p->M, p->N, p->K, p->alpha, p->beta);
        return;
    }
#endif
    if (ctx && sgemm_dispatch(ctx, p) == 0)
        return;
    size_t am = p->transA ? 1 : (size_t)p->lda, ak = p->transA ? (size_t)p->lda : 1;
    size_t bk = p->transB ? 1 : (size_t)p->ldb, bn = p->transB ? (size_t)p->ldb : 1;
    for (size_t m = 0; m < (size_t)p->M; m++) {
        float* row = p->C + m * (size_t)p->ldc;
        for (int n = 0; n < p->N; n++)
            row[n] = p->beta == 0.0f ? 0.0f : row[n] * p->beta;
        for (size_t k = 0; k < (size_t)p->K; k++) {
            float a = p->alpha * p->A[m * am + k * ak];
            for (size_t n = 0; n < (size_t)p->N; n++)
                row[n] += a * p->B[k * bk + n * bn];
        }
    }
}

typedef struct {
    CMLBlasContext* ctx;
    CMLGemm whole;
    size_t pieces;
} GemmSplit;

/**
 * Compute pieces [start, end) of a product cut along the longer side of its result.
 * @param data (void*) - GemmSplit
 * @param start (size_t)
 * @param end (size_t)
 * @return (void)
 */
static void gemm_split_task(void* data, size_t start, size_t end) {
    const GemmSplit* s = data;
    CMLGemm p          = s->whole;
    bool by_row        = p.M >= p.N;
    size_t len         = (size_t)(by_row ? p.M : p.N);
    size_t step        = (len / s->pieces + GEMM_SPLIT_ALIGN) & ~(size_t)(GEMM_SPLIT_ALIGN - 1);
    size_t lo = start * step < len ? start * step : len, hi = end * step < len ? end * step : len;
    if (lo >= hi)
        return;
    if (by_row) {
        p.A += p.transA ? lo : lo * (size_t)p.lda;
        p.C += lo * (size_t)p.ldc;
        p.M = (int)(hi - lo);
    } else {
        p.B += p.transB ? lo * (size_t)p.ldb : lo;
        p.C += lo;
        p.N = (int)(hi - lo);
    }
    sgemm_dispatch(s->ctx, &p);
}

/**
 * Run a float32 GEMM on the library, middling ones cut up over the thread pool; -1 on failure.
 * @param ctx (CMLBlasContext*)
 * @param p (const CMLGemm*)
 * @return (int)
 */
static int sgemm_library(CMLBlasContext* ctx, const CMLGemm* p) {
    long long flops = (long long)p->M * p->N * p->K;
    if (flops >= 2 * GEMM_PIECE && ctx->cur_threads > 1 && cml_blas_serial_begin(ctx)) {
        GemmSplit split = {ctx, *p, (size_t)(flops / GEMM_PIECE)};
        size_t most     = 2 * threadpool_get_num_threads(threadpool_get_global());
        split.pieces    = split.pieces < most ? split.pieces : most;
        int rc          = ctx->cblas_sgemm || ctx->sgemm_ ? 0 : -1;
        if (rc == 0)
            threadpool_parallel_for(NULL, gemm_split_task, &split, split.pieces);
        cml_blas_serial_end(ctx);
        return rc;
    }
    product_begin(ctx, flops);
    int rc = sgemm_dispatch(ctx, p);
    product_end();
    return rc;
}

/**
 * Compute C = alpha*A*B + beta*C for row-major float32 matrices; 0 on success, -1 on error.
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
    if ((long long)M * N * K < SMALL_GEMM_THRESHOLD) {
        sgemm_avx_small(A, B, C, M, N, K, alpha, beta);
        return 0;
    }
#endif

    if (sgemm_library(ctx, &(CMLGemm){A, B, C, M, N, K, K, N, N, alpha, beta, false, false}) == 0)
        return 0;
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
    product_begin(ctx, (long long)M * N * K);
    ctx->cblas_dgemm(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS, M, N, K, alpha, A, K,
                     B, N, beta, C, N);
    product_end();
    return 0;
}

/**
 * Double-precision GEMM with optional transpose of A and B, row-major.
 * @param ctx (CMLBlasContext*)
 * @param A (const double*)
 * @param B (const double*)
 * @param C (double*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (double)
 * @param beta (double)
 * @param transA (bool)
 * @param transB (bool)
 * @return (int) - -1 when no BLAS is available
 */
int cml_blas_dgemm_ex(CMLBlasContext* ctx, const double* A, const double* B, double* C, int M,
                      int N, int K, double alpha, double beta, bool transA, bool transB) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized || !ctx->cblas_dgemm || !A || !B || !C || M <= 0 || N <= 0 ||
        K <= 0)
        return -1;
    product_begin(ctx, (long long)M * N * K);
    ctx->cblas_dgemm(CML_BLAS_ROW_MAJOR, transA ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS,
                     transB ? CML_BLAS_TRANS : CML_BLAS_NO_TRANS, M, N, K, alpha, A, transA ? M : K,
                     B, transB ? K : N, beta, C, N);
    product_end();
    return 0;
}

/** LU-factor a column-major n-by-n matrix in place; LAPACK info, or -1 without LAPACK. */
int cml_blas_dgetrf(double* a, int n, int* ipiv) {
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx || !ctx->dgetrf_)
        return -1;
    int info = 0;
    product_begin(ctx, (long long)n * n * n);
    ctx->dgetrf_(&n, &n, a, &n, ipiv, &info);
    product_end();
    return info;
}

/** Row-major triangular solve of [n, n] A against [n, k] B in place; -1 without BLAS. */
int cml_blas_dtrsm(const double* a, double* b, int n, int k, bool upper, bool unit) {
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx || !ctx->cblas_dtrsm)
        return -1;
    product_begin(ctx, (long long)n * n * k);
    ctx->cblas_dtrsm(CML_BLAS_ROW_MAJOR, CML_BLAS_LEFT, upper ? CML_BLAS_UPPER : CML_BLAS_LOWER,
                     CML_BLAS_NO_TRANS, unit ? CML_BLAS_UNIT : CML_BLAS_NON_UNIT, n, k, 1.0, a, n,
                     b, k);
    product_end();
    return 0;
}

/** Ascending eigenvalues w and column-major eigenvectors over symmetric a; 0 on success. */
int cml_blas_dsyevd(double* a, double* w, int n) {
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx || !ctx->dsyevd_)
        return -1;
    int info = 0, query = -1, iwant = 0;
    double want = 0.0;
    ctx->dsyevd_("V", "L", &n, a, &n, w, &want, &query, &iwant, &query, &info, 1, 1);
    int lwork = (int)want, liwork = iwant;
    double* work = info ? NULL : cml_malloc((size_t)lwork * sizeof(double));
    int* iwork   = info ? NULL : cml_malloc((size_t)liwork * sizeof(int));
    if (work && iwork) {
        bool held = cml_blas_serial_begin(ctx);
        ctx->dsyevd_("V", "L", &n, a, &n, w, work, &lwork, iwork, &liwork, &info, 1, 1);
        if (held)
            cml_blas_serial_end(ctx);
    } else {
        info = -1;
    }
    cml_free(work);
    cml_free(iwork);
    return info;
}

/** Thin SVD of column-major [m, n] a, which is destroyed; 0 on success. */
int cml_blas_dgesdd(double* a, int m, int n, double* s, double* u, double* vt) {
    CMLBlasContext* ctx = cml_blas_get_context();
    if (!ctx || !ctx->dgesdd_)
        return -1;
    int k = m < n ? m : n, info = 0, query = -1;
    double want = 0.0;
    int* iwork  = cml_malloc((size_t)k * 8 * sizeof(int));
    if (iwork)
        ctx->dgesdd_("S", &m, &n, a, &m, s, u, &m, vt, &k, &want, &query, iwork, &info, 1);
    int lwork    = (int)want;
    double* work = iwork && !info ? cml_malloc((size_t)lwork * sizeof(double)) : NULL;
    if (work) {
        bool held = cml_blas_serial_begin(ctx);
        ctx->dgesdd_("S", &m, &n, a, &m, s, u, &m, vt, &k, work, &lwork, iwork, &info, 1);
        if (held)
            cml_blas_serial_end(ctx);
    } else {
        info = -1;
    }
    cml_free(work);
    cml_free(iwork);
    return info;
}

/**
 * Complex GEMM through a loaded CBLAS function pointer.
 * @param ctx (CMLBlasContext*)
 * @param gemm (void (*)(...))
 * @param A (const void*)
 * @param B (const void*)
 * @param C (void*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param elem (int)
 * @return (int)
 */
static int cgemm_run(CMLBlasContext* ctx,
                     void (*gemm)(int, int, int, int, int, int, const void*, const void*, int,
                                  const void*, int, const void*, void*, int),
                     const void* A, const void* B, void* C, int M, int N, int K, int elem) {
    if (!ctx)
        ctx = cml_blas_get_context();
    if (!ctx || !ctx->initialized || !gemm || !A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return -1;
    if (elem == 8) {
        float alpha[2] = {1.0f, 0.0f}, beta[2] = {0.0f, 0.0f};
        product_begin(ctx, (long long)M * N * K);
        gemm(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS, M, N, K, alpha, A, K, B, N,
             beta, C, N);
        product_end();
        return 0;
    }
    double alpha[2] = {1.0, 0.0}, beta[2] = {0.0, 0.0};
    product_begin(ctx, (long long)M * N * K);
    gemm(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, CML_BLAS_NO_TRANS, M, N, K, alpha, A, K, B, N, beta,
         C, N);
    product_end();
    return 0;
}

/**
 * Complex64 GEMM C = A @ B, row-major interleaved [re, im] layout.
 * @param ctx (CMLBlasContext*)
 * @param A (const void*)
 * @param B (const void*)
 * @param C (void*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @return (int)
 */
int cml_blas_cgemm(CMLBlasContext* ctx, const void* A, const void* B, void* C, int M, int N,
                   int K) {
    if (!ctx)
        ctx = cml_blas_get_context();
    return cgemm_run(ctx, ctx ? ctx->cblas_cgemm : NULL, A, B, C, M, N, K, 8);
}

/**
 * Complex128 GEMM C = A @ B, row-major interleaved [re, im] layout.
 * @param ctx (CMLBlasContext*)
 * @param A (const void*)
 * @param B (const void*)
 * @param C (void*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @return (int)
 */
int cml_blas_zgemm(CMLBlasContext* ctx, const void* A, const void* B, void* C, int M, int N,
                   int K) {
    if (!ctx)
        ctx = cml_blas_get_context();
    return cgemm_run(ctx, ctx ? ctx->cblas_zgemm : NULL, A, B, C, M, N, K, 16);
}

/**
 * Row-major float32 GEMM with optionally transposed A and B; 0 on success, -1 on error.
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
        long long flops = (long long)M * N * K;
        if (flops < SMALL_GEMM_THRESHOLD) {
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

    return sgemm_library(ctx, &(CMLGemm){A, B, C, M, N, K, transA ? M : K, transB ? K : N, N, alpha,
                                         beta, transA, transB});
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
        product_begin(ctx, (long long)M * N);
        ctx->cblas_sgemv(CML_BLAS_ROW_MAJOR, CML_BLAS_NO_TRANS, M, N, alpha, A, N, x, 1, beta, y,
                         1);
        product_end();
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
