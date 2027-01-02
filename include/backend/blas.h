#ifndef CML_BACKEND_BLAS_H
#define CML_BACKEND_BLAS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CMLBlasOrder { CML_BLAS_ROW_MAJOR = 101 } CMLBlasOrder;
typedef enum CMLBlasTranspose { CML_BLAS_NO_TRANS = 111, CML_BLAS_TRANS = 112 } CMLBlasTranspose;
typedef enum CMLBlasUplo { CML_BLAS_UPPER = 121, CML_BLAS_LOWER = 122 } CMLBlasUplo;
typedef enum CMLBlasDiag { CML_BLAS_NON_UNIT = 131, CML_BLAS_UNIT = 132 } CMLBlasDiag;
typedef enum CMLBlasSide { CML_BLAS_LEFT = 141 } CMLBlasSide;

typedef struct CMLBlasContext {
    void* lib_handle;
    char lib_name[256];
    bool initialized;
    bool is_ilp64;

    void (*cblas_sgemm)(int Order, int TransA, int TransB, int M, int N, int K, float alpha,
                        const float* A, int lda, const float* B, int ldb, float beta, float* C,
                        int ldc);
    void (*cblas_sgemv)(int Order, int TransA, int M, int N, float alpha, const float* A, int lda,
                        const float* X, int incX, float beta, float* Y, int incY);
    void (*cblas_saxpy)(int N, float alpha, const float* X, int incX, float* Y, int incY);
    void (*cblas_sscal)(int N, float alpha, float* X, int incX);
    float (*cblas_sdot)(int N, const float* X, int incX, const float* Y, int incY);
    float (*cblas_snrm2)(int N, const float* X, int incX);
    void (*cblas_dgemm)(int Order, int TransA, int TransB, int M, int N, int K, double alpha,
                        const double* A, int lda, const double* B, int ldb, double beta, double* C,
                        int ldc);
    void (*cblas_cgemm)(int Order, int TransA, int TransB, int M, int N, int K, const void* alpha,
                        const void* A, int lda, const void* B, int ldb, const void* beta, void* C,
                        int ldc);
    void (*cblas_zgemm)(int Order, int TransA, int TransB, int M, int N, int K, const void* alpha,
                        const void* A, int lda, const void* B, int ldb, const void* beta, void* C,
                        int ldc);
    void (*sgemm_)(const char* TransA, const char* TransB, const int* M, const int* N, const int* K,
                   const float* alpha, const float* A, const int* lda, const float* B,
                   const int* ldb, const float* beta, float* C, const int* ldc);
    void (*cblas_dtrsm)(int Order, int Side, int Uplo, int TransA, int Diag, int M, int N,
                        double alpha, const double* A, int lda, double* B, int ldb);
    void (*dgetrf_)(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
    void (*dsyevd_)(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
                    double* w, double* work, const int* lwork, int* iwork, const int* liwork,
                    int* info, size_t jobz_len, size_t uplo_len);
    void (*dgesdd_)(const char* jobz, const int* m, const int* n, double* a, const int* lda,
                    double* s, double* u, const int* ldu, double* vt, const int* ldvt, double* work,
                    const int* lwork, int* iwork, int* info, size_t jobz_len);

    void (*ilp64_sgemm)(int64_t Order, int64_t TransA, int64_t TransB, int64_t M, int64_t N,
                        int64_t K, float alpha, const float* A, int64_t lda, const float* B,
                        int64_t ldb, float beta, float* C, int64_t ldc);
    void (*ilp64_sgemv)(int64_t Order, int64_t TransA, int64_t M, int64_t N, float alpha,
                        const float* A, int64_t lda, const float* X, int64_t incX, float beta,
                        float* Y, int64_t incY);
    void (*ilp64_saxpy)(int64_t N, float alpha, const float* X, int64_t incX, float* Y,
                        int64_t incY);
    void (*ilp64_sscal)(int64_t N, float alpha, float* X, int64_t incX);
    float (*ilp64_sdot)(int64_t N, const float* X, int64_t incX, const float* Y, int64_t incY);
    float (*ilp64_snrm2)(int64_t N, const float* X, int64_t incX);
    void (*ilp64_set_threads)(int64_t n);

    bool is_mkl;
    bool is_openblas;
    bool is_blis;

    void (*fn_set_threads)(int);
    int max_threads;
    int cur_threads;
    int live_threads;
    bool auto_threads;

} CMLBlasContext;

typedef struct {
    const float* A;
    const float* B;
    float* C;
    int M, N, K;
    int lda, ldb, ldc;
    float alpha, beta;
    bool transA, transB;
} CMLGemm;

bool cml_blas_available(void);
CMLBlasContext* cml_blas_init(void);
void cml_blas_free(CMLBlasContext* ctx);

/**
 * Lazy initialized singleton
 * @return (CMLBlasContext*)
 */
CMLBlasContext* cml_blas_get_context(void);

/**
 * C = alpha * A @ B + beta * C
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
                   int K, float alpha, float beta);

/**
 * C = alpha * op(A) @ op(B) + beta * C, where op(X) = X or X^T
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
                      int K, float alpha, float beta, bool transA, bool transB);

bool cml_blas_serial_begin(CMLBlasContext* ctx);
void cml_blas_serial_end(CMLBlasContext* ctx);
void cml_blas_sgemm_ld(CMLBlasContext* ctx, const CMLGemm* p);

/**
 * Double-precision matrix multiply C = alpha * A @ B + beta * C, row-major, through cblas_dgemm.
 * @param ctx (CMLBlasContext*)
 * @param A (const double*) - [M, K]
 * @param B (const double*) - [K, N]
 * @param C (double*) - [M, N]
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param alpha (double)
 * @param beta (double)
 * @return (int) - -1 when no BLAS is available
 */
int cml_blas_dgemm(CMLBlasContext* ctx, const double* A, const double* B, double* C, int M, int N,
                   int K, double alpha, double beta);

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
                      int N, int K, double alpha, double beta, bool transA, bool transB);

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
int cml_blas_cgemm(CMLBlasContext* ctx, const void* A, const void* B, void* C, int M, int N, int K);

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
int cml_blas_zgemm(CMLBlasContext* ctx, const void* A, const void* B, void* C, int M, int N, int K);

/**
 * y = alpha * A @ x + beta * y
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
                   float alpha, float beta);

/**
 * y = alpha * x + y
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param y (float*)
 * @param n (int)
 * @param alpha (float)
 * @return (int)
 */
int cml_blas_saxpy(CMLBlasContext* ctx, const float* x, float* y, int n, float alpha);

/**
 * result = x . y
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param y (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_blas_sdot(CMLBlasContext* ctx, const float* x, const float* y, int n);

/**
 * result = ||x||_2
 * @param ctx (CMLBlasContext*)
 * @param x (const float*)
 * @param n (int)
 * @return (float)
 */
float cml_blas_snrm2(CMLBlasContext* ctx, const float* x, int n);

/** LU-factor a column-major n-by-n matrix in place; LAPACK info, or -1 without LAPACK. */
int cml_blas_dgetrf(double* a, int n, int* ipiv);

/** Row-major triangular solve of [n, n] A against [n, k] B in place; -1 without BLAS. */
int cml_blas_dtrsm(const double* a, double* b, int n, int k, bool upper, bool unit);

/** Ascending eigenvalues w and column-major eigenvectors over symmetric a; 0 on success. */
int cml_blas_dsyevd(double* a, double* w, int n);

/** Thin SVD of column-major [m, n] a, which is destroyed; 0 on success. */
int cml_blas_dgesdd(double* a, int m, int n, double* s, double* u, double* vt);

const char* cml_blas_get_library_name(CMLBlasContext* ctx);

/**
 * Set or get the process-global BLAS thread count.
 * @param n (int)
 * @return (void)
 */
void cml_blas_set_num_threads(int n);
int cml_blas_get_num_threads(void);

#ifdef __cplusplus
}
#endif

#endif
