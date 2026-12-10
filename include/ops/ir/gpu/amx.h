#ifndef CML_OPS_IR_GPU_AMX_H
#define CML_OPS_IR_GPU_AMX_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

bool cml_amx_available(void);

int cml_amx_matmul_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda,
                       int ldb, int ldc);
int cml_amx_matmul_f16(const void* A, const void* B, float* C, int M, int N, int K, int lda,
                       int ldb, int ldc);

typedef enum { AMX_LDX, AMX_LDY, AMX_FMA, AMX_LDZ, AMX_STZ } CMLAmxOp;

typedef struct CMLAmxInsn {
    CMLAmxOp op;
    int tile;
} CMLAmxInsn;

/**
 * @brief Emit the naive tiled-matmul AMX stream that spills Z every K step.
 * @param out CMLAmxInsn*
 * @param cap int
 * @param k_tiles int
 * @param z_tile int
 * @return int
 */
int cml_amx_emit_matmul_naive(CMLAmxInsn* out, int cap, int k_tiles, int z_tile);

/**
 * @brief Elide redundant Z store/load pairs in place; returns the new length.
 * @param seq CMLAmxInsn*
 * @param n int
 * @return int
 */
int cml_amx_elide_z_spills(CMLAmxInsn* seq, int n);

/**
 * @brief Count instructions of a given op in a sequence.
 * @param seq const CMLAmxInsn*
 * @param n int
 * @param op CMLAmxOp
 * @return int
 */
int cml_amx_count_op(const CMLAmxInsn* seq, int n, CMLAmxOp op);

#ifdef __cplusplus
}
#endif

#endif
