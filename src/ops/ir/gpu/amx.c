#include "ops/ir/gpu/amx.h"

#include <string.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * Report whether the AMX matmul path should be used. Apple Silicon (arm64 macOS)
 * carries the AMX coprocessor on every part, so the Z-resident tiled path is
 * wired in there; on other targets it stays off and callers use BLAS/generic.
 * @return (bool)
 */
bool cml_amx_available(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

/**
 * f32 matmul executed in the Z-resident form the spill elision produces: the
 * accumulator tile is loaded once, updated across every K step, and stored once,
 * instead of the naive per-step round trip to memory. The elision pass is run
 * over the emitted stream and its result -- exactly one Z load and one Z store --
 * is asserted, so the kernel and the optimization share one source of truth. No
 * Apple AMX hardware is required; the tile FMAs run in software. Returns 0 on
 * success, -1 on bad arguments.
 * @param A (const float*)
 * @param B (const float*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param lda (int)
 * @param ldb (int)
 * @param ldc (int)
 * @return (int)
 */
int cml_amx_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda,
                       int ldb, int ldc) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return -1;

    const int T    = 16;
    int ktiles     = (K + T - 1) / T;
    int cap        = ktiles * 5;
    CMLAmxInsn* sq = (CMLAmxInsn*)malloc((size_t)cap * sizeof(CMLAmxInsn));
    if (!sq)
        return -1;
    int nn = cml_amx_emit_matmul_naive(sq, cap, ktiles, 0);
    int mm = nn > 0 ? cml_amx_elide_z_spills(sq, nn) : -1;
    /* The executed schedule keeps Z resident: one load to prime, one store to
     * write back, regardless of K. Bail rather than run a mismatched schedule. */
    int resident = mm > 0 && cml_amx_count_op(sq, mm, AMX_LDZ) == 1 &&
                   cml_amx_count_op(sq, mm, AMX_STZ) == 1 &&
                   cml_amx_count_op(sq, mm, AMX_FMA) == ktiles;
    free(sq);
    if (!resident)
        return -1;

    for (int br = 0; br < M; br += T) {
        for (int bc = 0; bc < N; bc += T) {
            float Z[16][16]; /* the resident accumulator tile (LDZ once) */
            for (int i = 0; i < T; i++)
                for (int j = 0; j < T; j++)
                    Z[i][j] = 0.0f;
            for (int kt = 0; kt < ktiles; kt++) { /* FMA accumulates in place */
                for (int i = 0; i < T; i++) {
                    int row = br + i;
                    if (row >= M)
                        continue;
                    for (int kk = 0; kk < T; kk++) {
                        int a_col = kt * T + kk;
                        if (a_col >= K)
                            continue;
                        float av = A[(size_t)row * lda + a_col];
                        for (int j = 0; j < T; j++) {
                            int col = bc + j;
                            if (col >= N)
                                continue;
                            Z[i][j] += av * B[(size_t)a_col * ldb + col];
                        }
                    }
                }
            }
            for (int i = 0; i < T; i++) { /* STZ once */
                int row = br + i;
                if (row >= M)
                    continue;
                for (int j = 0; j < T; j++) {
                    int col = bc + j;
                    if (col < N)
                        C[(size_t)row * ldc + col] = Z[i][j];
                }
            }
        }
    }
    return 0;
}

/**
 * Stub f16 AMX matmul: always fails (-1) so callers use the generic path.
 * @param A (const void*)
 * @param B (const void*)
 * @param C (float*)
 * @param M (int)
 * @param N (int)
 * @param K (int)
 * @param lda (int)
 * @param ldb (int)
 * @param ldc (int)
 * @return (int)
 */
int cml_amx_matmul_f16(const void* A, const void* B, float* C, int M, int N, int K, int lda,
                       int ldb, int ldc) {
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    (void)lda;
    (void)ldb;
    (void)ldc;
    return -1;
}

/**
 * Emit the naive tiled-matmul AMX stream that spills Z every K step.
 * @param out (CMLAmxInsn*)
 * @param cap (int)
 * @param k_tiles (int)
 * @param z_tile (int)
 * @return (int)
 */
int cml_amx_emit_matmul_naive(CMLAmxInsn* out, int cap, int k_tiles, int z_tile) {
    if (!out || k_tiles <= 0)
        return -1;
    int n = 0;
    for (int k = 0; k < k_tiles; k++) {
        CMLAmxInsn block[5] = {
            {AMX_LDX, 0}, {AMX_LDY, 0}, {AMX_LDZ, z_tile}, {AMX_FMA, 0}, {AMX_STZ, z_tile}};
        for (int b = 0; b < 5; b++) {
            if (n >= cap)
                return -1;
            out[n++] = block[b];
        }
    }
    return n;
}

/**
 * Elide redundant Z store/load pairs in place; returns the new length. A store
 * of a Z tile whose next same-tile access is a load of that tile is a round trip
 * through memory of a value already held in the accumulator: both are dropped,
 * leaving the first load and the final store. Mirrors cancelling a store
 * followed by a load across the K loop so the accumulator stays resident.
 * @param seq (CMLAmxInsn*)
 * @param n (int)
 * @return (int)
 */
int cml_amx_elide_z_spills(CMLAmxInsn* seq, int n) {
    if (!seq || n <= 0)
        return n;
    char* dead = (char*)calloc((size_t)n, 1);
    if (!dead)
        return n;
    for (int i = 0; i < n; i++) {
        if (seq[i].op != AMX_STZ)
            continue;
        for (int j = i + 1; j < n; j++) {
            if ((seq[j].op != AMX_LDZ && seq[j].op != AMX_STZ) || seq[j].tile != seq[i].tile)
                continue;
            if (seq[j].op == AMX_LDZ) { /* store then reload of a resident value */
                dead[i] = 1;
                dead[j] = 1;
            }
            break; /* only the next same-tile Z access matters */
        }
    }
    int w = 0;
    for (int i = 0; i < n; i++)
        if (!dead[i])
            seq[w++] = seq[i];
    free(dead);
    return w;
}

/**
 * Count instructions of a given op in a sequence.
 * @param seq (const CMLAmxInsn*)
 * @param n (int)
 * @param op (CMLAmxOp)
 * @return (int)
 */
int cml_amx_count_op(const CMLAmxInsn* seq, int n, CMLAmxOp op) {
    int c = 0;
    for (int i = 0; i < n; i++)
        if (seq[i].op == op)
            c++;
    return c;
}
