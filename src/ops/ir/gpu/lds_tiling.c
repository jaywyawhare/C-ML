#include "ops/ir/gpu/lds_tiling.h"
#include <string.h>

/* OpenCL LDS-tiled matmul. Each workgroup owns a TILE x TILE output block; it
 * walks K in TILE-wide steps, cooperatively loading a tile of A and a tile of B
 * into __local memory, barriers so the tiles are fully populated, accumulates
 * the partial product from local memory, then barriers again before overwriting
 * the tiles. Out-of-range loads are zero-filled so ragged edges are handled. */
static const char* const LDS_TILED_MATMUL_SOURCE =
    "__kernel void cl_matmul_tiled(__global const float* a, __global const float* b,\n"
    "                              __global float* out, int m, int n, int k) {\n"
    "    const int T = 16;\n"
    "    __local float As[16][16];\n"
    "    __local float Bs[16][16];\n"
    "    int lr = get_local_id(0);\n"
    "    int lc = get_local_id(1);\n"
    "    int row = get_group_id(0) * T + lr;\n"
    "    int col = get_group_id(1) * T + lc;\n"
    "    float sum = 0.0f;\n"
    "    for (int t = 0; t < (k + T - 1) / T; t++) {\n"
    "        int a_col = t * T + lc;\n"
    "        int b_row = t * T + lr;\n"
    "        As[lr][lc] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;\n"
    "        Bs[lr][lc] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        for (int i = 0; i < T; i++)\n"
    "            sum += As[lr][i] * Bs[i][lc];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    if (row < m && col < n)\n"
    "        out[row * n + col] = sum;\n"
    "}\n";

/**
 * Return an OpenCL kernel source implementing LDS-tiled matmul.
 * @return (const char*)
 */
const char* cml_lds_tiled_matmul_source(void) { return LDS_TILED_MATMUL_SOURCE; }

/**
 * CPU mirror of the tiled kernel: C[MxN] = A[MxK] * B[KxN], tile TILE. Follows
 * the same blocking and local-tile staging the kernel uses (a tile of A and a
 * tile of B copied to scratch, zero-filled past the edges, accumulated from
 * scratch) so a numeric match proves the tiled schedule computes a true matmul.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param tile (int)
 * @return (void)
 */
void cml_lds_tiled_matmul_ref(const float* A, const float* B, float* C, int M, int N, int K,
                              int tile) {
    if (tile <= 0 || tile > CML_LDS_TILE)
        tile = CML_LDS_TILE;
    float As[CML_LDS_TILE][CML_LDS_TILE];
    float Bs[CML_LDS_TILE][CML_LDS_TILE];
    for (int i = 0; i < M * N; i++)
        C[i] = 0.0f;

    for (int br = 0; br < M; br += tile) {
        for (int bc = 0; bc < N; bc += tile) {
            int ntiles = (K + tile - 1) / tile;
            for (int t = 0; t < ntiles; t++) {
                /* stage one tile of A and B (zero-filled past the edges) */
                for (int lr = 0; lr < tile; lr++)
                    for (int lc = 0; lc < tile; lc++) {
                        int row    = br + lr;
                        int a_col  = t * tile + lc;
                        int b_row  = t * tile + lr;
                        int col    = bc + lc;
                        As[lr][lc] = (row < M && a_col < K) ? A[(size_t)row * K + a_col] : 0.0f;
                        Bs[lr][lc] = (b_row < K && col < N) ? B[(size_t)b_row * N + col] : 0.0f;
                    }
                /* accumulate this K-block from the staged tiles */
                for (int lr = 0; lr < tile; lr++) {
                    int row = br + lr;
                    if (row >= M)
                        continue;
                    for (int lc = 0; lc < tile; lc++) {
                        int col = bc + lc;
                        if (col >= N)
                            continue;
                        float s = 0.0f;
                        for (int i = 0; i < tile; i++)
                            s += As[lr][i] * Bs[i][lc];
                        C[(size_t)row * N + col] += s;
                    }
                }
            }
        }
    }
}
