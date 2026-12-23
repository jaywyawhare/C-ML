#ifndef CML_CORE_HEVC_H
#define CML_CORE_HEVC_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CMLHEVCParser CMLHEVCParser;

typedef struct CMLHEVCFrame {
    uint8_t* data;
    int width;
    int height;
    int stride;
    int64_t pts;
    int nal_type;
} CMLHEVCFrame;

#define HEVC_NAL_TRAIL_N 0
#define HEVC_NAL_TRAIL_R 1
#define HEVC_NAL_IDR_W_RADL 19
#define HEVC_NAL_IDR_N_LP 20
#define HEVC_NAL_VPS 32
#define HEVC_NAL_SPS 33
#define HEVC_NAL_PPS 34
#define HEVC_NAL_AUD 35
#define HEVC_NAL_SEI_PREFIX 39

typedef struct CMLHEVCNalUnit {
    const uint8_t* data;
    size_t size;
    int type;
    int temporal_id;
} CMLHEVCNalUnit;

CMLHEVCParser* cml_hevc_parser_create(void);
void cml_hevc_parser_free(CMLHEVCParser* parser);

int cml_hevc_parser_feed(CMLHEVCParser* parser, const uint8_t* data, size_t size);

/**
 * Mark end of input so the trailing NAL unit can be emitted; call after the last feed.
 * @param parser (CMLHEVCParser*)
 * @return (void)
 */
void cml_hevc_parser_end_of_stream(CMLHEVCParser* parser);

CMLHEVCNalUnit* cml_hevc_next_nal(CMLHEVCParser* parser);
void cml_hevc_nal_free(CMLHEVCNalUnit* nal);

int cml_hevc_parse_sps(const uint8_t* sps_data, size_t sps_size, int* width, int* height);

CMLHEVCFrame* cml_hevc_decode_iframe(CMLHEVCParser* parser, CMLHEVCNalUnit* nal);
void cml_hevc_frame_free(CMLHEVCFrame* frame);

#ifdef __cplusplus
}
#endif

#endif

/**
 * Return the 4x4 DCT-II transform matrix (row-major); NULL for other sizes or DST.
 * @param size (int)
 * @param dst (int)
 * @return (const int16_t*)
 */
const int16_t* cml_hevc_transform_matrix(int size, int dst);

/**
 * Separable 2-D forward transform of a size x size block.
 * @param block (const int32_t*) - row-major input samples
 * @param coeffs (int32_t*) - row-major output coefficients
 * @param size (int)
 * @param dst (int) - nonzero for DST-VII (size 4), 0 for DCT-II
 * @return (int) - 0 on success
 */
int cml_hevc_forward_transform(const int32_t* block, int32_t* coeffs, int size, int dst);
int cml_hevc_inverse_transform(const int32_t* coeffs, int32_t* block, int size, int dst);

int cml_hevc_intra_predict(int mode, int n, const uint8_t* top, const uint8_t* left, uint8_t corner,
                           uint8_t* out);

/**
 * Reconstruct an n x n block as pred + residual clipped to 8 bits (H.265 8.6.5).
 * @param pred (const uint8_t*) - row-major n*n
 * @param residual (const int32_t*) - row-major n*n
 * @param n (int)
 * @param out (uint8_t*) - row-major n*n
 * @return (int) - 0 on success, -1 on bad arguments
 */
int cml_hevc_reconstruct(const uint8_t* pred, const int32_t* residual, int n, uint8_t* out);
