#ifndef CML_OPS_IR_GPU_LDS_TILING_H
#define CML_OPS_IR_GPU_LDS_TILING_H

#ifdef __cplusplus
extern "C" {
#endif

/* Local-data-store (shared-memory) tiled matmul.
 *
 * The naive GPU matmul reads both operands from global memory in the inner K
 * loop, so the same rows and columns are re-fetched by every thread and the GPU
 * cannot hide the latency. LDS tiling -- the one classic GPU optimization the
 * naive path skips -- stages a TILE x TILE block of each operand into local
 * memory once per K-block, barriers, then accumulates from local memory, cutting
 * global traffic by a factor of TILE. cml_lds_tiled_matmul_source() returns the
 * OpenCL kernel; cml_lds_tiled_matmul_ref() is the identical algorithm on the CPU
 * (same blocking and barrier points) so the tiling can be verified numerically
 * without a GPU. */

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
