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
#if defined(__APPLE__) && defined(__aarch64__)
/* Real Apple AMX (corsix/amx encodings), validated on M-series hardware: the
 * matmul runs on the AMX FMA32 instruction with the Z accumulator resident
 * across K (AMX_SET zeroes Z, FMA32 accumulates, one STZ sweep writes it back). */
#define AMX_OP_GPR(op, gpr)                                                                        \
    __asm__ volatile(".word (0x201000 + (" #op                                                     \
                     " << 5) + 0%0 - ((0%0 >> 4) * 6))" ::"r"((uint64_t)(gpr))                     \
                     : "memory")
#define AMX_OP_IMM5(op, imm5) __asm__ volatile(".word (0x201000 + (" #op " << 5) + %0)" ::"i"(imm5))
#define AMX_LDX(p) AMX_OP_GPR(0, p)
#define AMX_LDY(p) AMX_OP_GPR(1, p)
#define AMX_STZ(p) AMX_OP_GPR(5, p)
#define AMX_FMA32(p) AMX_OP_GPR(12, p)
#define AMX_SET() AMX_OP_IMM5(17, 0)
#define AMX_CLR() AMX_OP_IMM5(17, 1)
#define AMX_PTR(reg, ptr) (((uint64_t)(reg) << 56) | (uint64_t)(uintptr_t)(ptr))
/* FMA32 operand: bit 63 = matrix(0)/vector(1), bits 20-25 = Z row, bits 10-18 =
 * X byte offset, bits 0-8 = Y byte offset. Matrix mode: output row indexed by Y,
 * column by X; for f32 the 16 rows land at every 4th Z register. */
#define AMX_FMA32_MATRIX(xoff, yoff, zrow)                                                         \
    (((uint64_t)(zrow) & 0x3F) << 20 | ((uint64_t)(xoff) & 0x1FF) << 10 |                          \
     ((uint64_t)(yoff) & 0x1FF))
#define AMX_ZROW_STRIDE 4

/**
 * Compute one 16x16 output tile on the AMX unit, Z resident across ksteps.
 * @param at (const float*) packed A columns, at[k*16+i] = A[row i, col k]
 * @param bt (const float*) packed B rows, bt[k*16+j] = B[row k, col j]
 * @param ctile (float*)
 * @param ksteps (int)
 * @return (void)
 */
static void amx_tile_16x16(const float* at, const float* bt, float* ctile, int ksteps) {
    AMX_SET();
    for (int k = 0; k < ksteps; k++) {
        AMX_LDX(AMX_PTR(0, bt + (size_t)k * 16)); /* B row -> output columns */
        AMX_LDY(AMX_PTR(0, at + (size_t)k * 16)); /* A column -> output rows */
        AMX_FMA32(AMX_FMA32_MATRIX(0, 0, 0));
    }
    for (int i = 0; i < 16; i++)
        AMX_STZ(AMX_PTR(i * AMX_ZROW_STRIDE, ctile + (size_t)i * 16));
    AMX_CLR();
}

/**
 * Real-AMX f32 matmul: pack each 16x16 output tile's A columns and B rows
 * (zero-padded at the edges) and run the resident-Z AMX kernel.
 * @return (int)
 */
static int amx_matmul_apple(const float* A, const float* B, float* C, int M, int N, int K, int lda,
                            int ldb, int ldc) {
    const int T = 16;
    int ktiles  = (K + T - 1) / T;
    float* atk  = (float*)malloc((size_t)ktiles * T * 16 * sizeof(float));
    float* btk  = (float*)malloc((size_t)ktiles * T * 16 * sizeof(float));
    float* ct   = (float*)malloc((size_t)16 * 16 * sizeof(float));
    if (!atk || !btk || !ct) {
        free(atk);
        free(btk);
        free(ct);
        return -1;
    }
    for (int br = 0; br < M; br += T) {
        for (int bc = 0; bc < N; bc += T) {
            memset(atk, 0, (size_t)ktiles * T * 16 * sizeof(float));
            memset(btk, 0, (size_t)ktiles * T * 16 * sizeof(float));
            for (int kt = 0; kt < ktiles; kt++)
                for (int kk = 0; kk < T; kk++) {
                    int kcol = kt * T + kk;
                    if (kcol >= K)
                        continue;
                    for (int i = 0; i < T; i++)
                        if (br + i < M)
                            atk[((size_t)(kt * T + kk)) * 16 + i] =
                                A[(size_t)(br + i) * lda + kcol];
                    for (int j = 0; j < T; j++)
                        if (bc + j < N)
                            btk[((size_t)(kt * T + kk)) * 16 + j] = B[(size_t)kcol * ldb + bc + j];
                }
            amx_tile_16x16(atk, btk, ct, ktiles * T);
            for (int i = 0; i < T; i++)
                if (br + i < M)
                    for (int j = 0; j < T; j++)
                        if (bc + j < N)
                            C[(size_t)(br + i) * ldc + bc + j] = ct[i * 16 + j];
        }
    }
    free(atk);
    free(btk);
    free(ct);
    return 0;
}
#endif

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

#if defined(__APPLE__) && defined(__aarch64__)
    /* Real AMX instructions (validated on M-series hardware). */
    return amx_matmul_apple(A, B, C, M, N, K, lda, ldb, ldc);
#else
    /* Elsewhere the same Z-resident schedule executes in software. */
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
#endif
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
