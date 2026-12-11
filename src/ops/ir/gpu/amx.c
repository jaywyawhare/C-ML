#include "backend/threadpool.h"
#include "ops/ir/gpu/amx.h"

#include <string.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * Report whether the AMX matmul path is available (arm64 macOS only).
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
 * f32 matmul with the accumulator tile kept resident across K steps; 0 on success, -1 on bad
 * arguments.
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
        AMX_LDX(AMX_PTR(0, bt + (size_t)k * 16));
        AMX_LDY(AMX_PTR(0, at + (size_t)k * 16));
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

#if !(defined(__APPLE__) && defined(__aarch64__))
#define AMX_SW_ROWS 4
#define AMX_SW_COLS 256

typedef struct {
    const float* A;
    const float* B;
    float* C;
    int N, K, lda, ldb, ldc, M;
} AmxSwArgs;

/**
 * Software matmul over row blocks [start, end): each C element sums k ascending from 0.0f.
 * @param data void*
 * @param start size_t
 * @param end size_t
 * @return void
 */
static void amx_sw_rows(void* data, size_t start, size_t end) {
    const AmxSwArgs* g = data;
    float acc[AMX_SW_ROWS][AMX_SW_COLS];
    for (size_t blk = start; blk < end; blk++) {
        int r0 = (int)blk * AMX_SW_ROWS;
        int nr = g->M - r0 < AMX_SW_ROWS ? g->M - r0 : AMX_SW_ROWS;
        for (int j0 = 0; j0 < g->N; j0 += AMX_SW_COLS) {
            int nc = g->N - j0 < AMX_SW_COLS ? g->N - j0 : AMX_SW_COLS;
            for (int r = 0; r < nr; r++)
                for (int j = 0; j < nc; j++)
                    acc[r][j] = 0.0f;
            for (int k = 0; k < g->K; k++) {
                const float* brow = g->B + (size_t)k * g->ldb + j0;
                for (int r = 0; r < nr; r++) {
                    float av  = g->A[(size_t)(r0 + r) * g->lda + k];
                    float* ar = acc[r];
                    for (int j = 0; j < nc; j++)
                        ar[j] += av * brow[j];
                }
            }
            for (int r = 0; r < nr; r++)
                memcpy(g->C + (size_t)(r0 + r) * g->ldc + j0, acc[r], (size_t)nc * sizeof(float));
        }
    }
}
#endif

int cml_amx_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda,
                       int ldb, int ldc) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0)
        return -1;

#if defined(__APPLE__) && defined(__aarch64__)
    const int T    = 16;
    int ktiles     = (K + T - 1) / T;
    int cap        = ktiles * 5;
    CMLAmxInsn* sq = (CMLAmxInsn*)malloc((size_t)cap * sizeof(CMLAmxInsn));
    if (!sq)
        return -1;
    int nn       = cml_amx_emit_matmul_naive(sq, cap, ktiles, 0);
    int mm       = nn > 0 ? cml_amx_elide_z_spills(sq, nn) : -1;
    int resident = mm > 0 && cml_amx_count_op(sq, mm, AMX_LDZ) == 1 &&
                   cml_amx_count_op(sq, mm, AMX_STZ) == 1 &&
                   cml_amx_count_op(sq, mm, AMX_FMA) == ktiles;
    free(sq);
    if (!resident)
        return -1;
    return amx_matmul_apple(A, B, C, M, N, K, lda, ldb, ldc);
#else
    AmxSwArgs args = {A, B, C, N, K, lda, ldb, ldc, M};
    size_t blocks  = (size_t)(M + AMX_SW_ROWS - 1) / AMX_SW_ROWS;
    if ((size_t)M * (size_t)N * (size_t)K < (size_t)1 << 18)
        amx_sw_rows(&args, 0, blocks);
    else
        threadpool_parallel_for(NULL, amx_sw_rows, &args, blocks);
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
 * Remove redundant Z store/load pairs in place and return the new length.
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
            if (seq[j].op == AMX_LDZ) {
                dead[i] = 1;
                dead[j] = 1;
            }
            break;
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
