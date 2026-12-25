#ifndef CML_CORE_GGUF_H
#define CML_CORE_GGUF_H

#include "tensor/tensor.h"
#include "nn.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGUF_MAGIC 0x46554747

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} GGUFMetadataType;

typedef enum {
    GGUF_TENSOR_F32  = 0,
    GGUF_TENSOR_F16  = 1,
    GGUF_TENSOR_Q4_0 = 2,
    GGUF_TENSOR_Q4_1 = 3,
    GGUF_TENSOR_Q8_0 = 8,
    GGUF_TENSOR_Q4_K = 12,
    GGUF_TENSOR_Q5_K = 13,
    GGUF_TENSOR_Q6_K = 14,
    GGUF_TENSOR_I8   = 24,
    GGUF_TENSOR_I16  = 25,
    GGUF_TENSOR_I32  = 26,
    GGUF_TENSOR_I64  = 27,
    GGUF_TENSOR_F64  = 28,
    GGUF_TENSOR_BF16 = 30,
} GGUFTensorType;

typedef struct GGUFContext GGUFContext;

GGUFContext* gguf_open_read(const char* filepath);
GGUFContext* gguf_open_write(const char* filepath);
void gguf_close(GGUFContext* ctx);
int gguf_get_num_tensors(GGUFContext* ctx);
const char* gguf_get_tensor_name(GGUFContext* ctx, int index);
typedef struct GGUFTokenizer {
    char** tokens;
    int num_tokens;
    char** merges;
    int num_merges;
    float* scores;
    int num_scores;
    const char* model;
    int bos_id;
    int eos_id;
    int unk_id;
    int pad_id;
    int add_bos;
    int add_space_prefix;
} GGUFTokenizer;

/**
 * Borrow the tokenizer metadata owned by ctx.
 * @param ctx GGUFContext* - file opened for read
 * @return const GGUFTokenizer* - NULL when the file has no vocab; unset ids and flags are -1
 */
const GGUFTokenizer* gguf_get_tokenizer(GGUFContext* ctx);

/**
 * Read a numeric or boolean metadata value.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @param out double* - receives the value
 * @return bool - false if absent or a string
 */
bool gguf_get_number(GGUFContext* ctx, const char* key, double* out);

/**
 * Borrow a string metadata value.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @return const char* - NULL if absent or not a string
 */
const char* gguf_get_string(GGUFContext* ctx, const char* key);
Tensor* gguf_read_tensor(GGUFContext* ctx, const char* name);
Tensor* gguf_read_f32(GGUFContext* ctx, const char* name);
Tensor* gguf_read_blocks(GGUFContext* ctx, const char* name);

/**
 * Read a GGUF [out, in] projection weight as [in, out]; Q8_0, Q4_0 and Q4_K stay blocks only.
 * @param ctx GGUFContext* - file opened for read
 * @param name const char* - tensor name
 * @return Tensor* - NULL if absent, not 2-D, or unreadable
 */
Tensor* gguf_read_linear(GGUFContext* ctx, const char* name);
int gguf_write_tensor(GGUFContext* ctx, const char* name, Tensor* tensor);
int module_save_gguf(Module* module, const char* filepath);
int module_load_gguf(Module* module, const char* filepath);

#ifdef __cplusplus
}
#endif

#endif
