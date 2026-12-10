#ifndef CML_OPS_IR_GPU_LDS_TILING_H
#define CML_OPS_IR_GPU_LDS_TILING_H

#ifdef __cplusplus
extern "C" {
#endif

#define CML_LDS_TILE 16

/**
 * @brief Return an OpenCL kernel source implementing LDS-tiled matmul.
 * @return const char*
 */
const char* cml_lds_tiled_matmul_source(void);

/**
 * @brief CPU mirror of the tiled kernel: C[MxN] = A[MxK] * B[KxN], tile TILE.
 * @param A const float*
 * @param B const float*
 * @param C float*
 * @param M int
 * @param N int
 * @param K int
 * @param tile int
 * @return void
 */
void cml_lds_tiled_matmul_ref(const float* A, const float* B, float* C, int M, int N, int K,
                              int tile);

#ifdef __cplusplus
}
#endif

#endif
