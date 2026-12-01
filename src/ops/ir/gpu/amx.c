#include "ops/ir/gpu/amx.h"

#include <string.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * No AMX path is wired up on any target yet: both Apple AMX and the x86
 * AMX-TILE tiles fall back to the generic matmul.
 * @return (bool)
 */
bool cml_amx_available(void) { return false; }

/**
 * Stub f32 AMX matmul: always fails (-1) so callers use the generic path.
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
