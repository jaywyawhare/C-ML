#include <stdio.h>
#include <stdlib.h>
#include "cml.h"
#include "backend/blas.h"
#include "test_harness.h"
#ifndef _WIN32
#include <dlfcn.h>
#endif

int main(void) {
    printf("test_blas_env\n\n");
#ifndef _WIN32
    setenv("OPENBLAS_NUM_THREADS", "1", 1);
    cml_init();
    CMLBlasContext* ctx      = cml_blas_get_context();
    int (*parallel)(void)    = NULL;
    int (*get_threads)(void) = NULL;
    if (ctx && ctx->lib_handle) {
        *(void**)&parallel    = dlsym(ctx->lib_handle, "openblas_get_parallel");
        *(void**)&get_threads = dlsym(ctx->lib_handle, "openblas_get_num_threads");
    }
    if (!parallel || !get_threads || parallel() != 2) {
        printf("no OpenMP OpenBLAS, skipping\n");
        return 0;
    }
    static float a[128 * 256], b[256 * 256], c[128 * 256];
    cml_blas_sgemm(ctx, a, b, c, 128, 256, 256, 1.0f, 0.0f);
    CHECK("the requested count is reported", cml_blas_get_num_threads() == 1);
    CHECK("the requested count reaches the library", get_threads() == 1);
#endif
    return TEST_SUMMARY();
}
