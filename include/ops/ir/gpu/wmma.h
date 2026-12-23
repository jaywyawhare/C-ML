#ifndef CML_OPS_IR_GPU_WMMA_H
#define CML_OPS_IR_GPU_WMMA_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WMMA_M16N16K16 = 0,
    WMMA_M32N8K16,
    WMMA_M8N32K16,
    WMMA_FRAGMENT_COUNT
} WMMAFragmentSize;

typedef struct {
    WMMAFragmentSize fragment;
    int M, N, K;
    int warp_m, warp_n;
    int block_m, block_n, block_k;
} WMMAConfig;

bool cml_wmma_available(void);
int cml_wmma_select_config(int M, int N, int K, WMMAConfig* config);

/**
 * Source of a CUDA matmul kernel that uses nvcuda::wmma intrinsics, ready for NVRTC.
 * @param config (const WMMAConfig*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @return (char*) - caller frees
 */
char* cml_wmma_generate_kernel(const WMMAConfig* config, int M, int N, int K);

/**
 * Matrix multiply C = A @ B on CUDA tensor cores.
 * @param A (const void*) - [M, K] fp16
 * @param B (const void*) - [K, N] fp16
 * @param C (void*) - [M, N] fp32
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @return (int) - 0 on success, -1 on error or when WMMA is unavailable
 */
int cml_wmma_matmul(const void* A, const void* B, void* C, int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif
