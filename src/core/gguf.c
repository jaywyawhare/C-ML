#include "core/gguf.h"
#include "core/gguf_quant.h"
#include "ops/simd_math.h"
#include "tensor/dtype_access.h"
#include "core/serialization.h"
#include "core/logging.h"
#include "core/name_index.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "alloc/cml_allocator.h"

#define GGUF_VERSION 3
#define GGUF_MAX_DIMS 8
#define GGUF_MAX_ARRAY_DEPTH 8
#define GGUF_DEFAULT_ALIGNMENT 32

typedef struct GGUFTensorInfo {
    char* name;
    int ndim;
    int shape[GGUF_MAX_DIMS];
    GGUFTensorType type;
    uint64_t offset;
    size_t data_size;
} GGUFTensorInfo;

typedef struct {
    char* key;
    double num;
    char* str;
} GGUFScalar;

struct GGUFContext {
    FILE* file;
    char* filepath;
    bool is_write;
    bool flushed;
    int num_tensors;
    int num_metadata;
    GGUFTensorInfo* tensors;
    uint64_t data_offset;
    uint32_t alignment;
    GGUFTokenizer tok;
    GGUFScalar* kv;
    int num_kv;
    int write_count;
    uint8_t* write_data;
    size_t write_data_size;
    size_t write_data_cap;
    int tensors_cap;
    CMLNameIndex index;
};

static const struct {
    GGUFTensorType gguf;
    DType dtype;
} GGUF_PLAIN_TYPES[] = {
    {GGUF_TENSOR_F32, DTYPE_FLOAT32},   {GGUF_TENSOR_F16, DTYPE_FLOAT16},
    {GGUF_TENSOR_BF16, DTYPE_BFLOAT16}, {GGUF_TENSOR_F64, DTYPE_FLOAT64},
    {GGUF_TENSOR_I8, DTYPE_INT8},       {GGUF_TENSOR_I16, DTYPE_INT16},
    {GGUF_TENSOR_I32, DTYPE_INT32},     {GGUF_TENSOR_I64, DTYPE_INT64},
};
#define GGUF_NUM_PLAIN_TYPES (sizeof(GGUF_PLAIN_TYPES) / sizeof(GGUF_PLAIN_TYPES[0]))

/**
 * DType stored by a plain GGUF tensor type; false for quantized or unsupported types.
 * @param type (GGUFTensorType)
 * @param out (DType*)
 * @return (bool)
 */
static bool gguf_type_to_dtype(GGUFTensorType type, DType* out) {
    for (size_t i = 0; i < GGUF_NUM_PLAIN_TYPES; i++) {
        if (GGUF_PLAIN_TYPES[i].gguf == type) {
            *out = GGUF_PLAIN_TYPES[i].dtype;
            return true;
        }
    }
    return false;
}

/**
 * GGUF tensor type that stores `dtype`; false when GGUF has no plain encoding for it.
 * @param dtype (DType)
 * @param out (GGUFTensorType*)
 * @return (bool)
 */
static bool dtype_to_gguf_type(DType dtype, GGUFTensorType* out) {
    for (size_t i = 0; i < GGUF_NUM_PLAIN_TYPES; i++) {
        if (GGUF_PLAIN_TYPES[i].dtype == dtype) {
            *out = GGUF_PLAIN_TYPES[i].gguf;
            return true;
        }
    }
    return false;
}

/**
 * Read a GGUF length-prefixed string (u64 len + bytes) into a NUL-terminated buffer.
 * @param f (FILE*)
 * @return (char*)
 */
static char* read_gguf_string(FILE* f) {
    uint64_t len;
    if (fread(&len, 8, 1, f) != 1)
        return NULL;
    if (len > 65536 || !cml_stream_has_bytes(f, len))
        return NULL;
    char* str = cml_malloc(len + 1);
    if (!str)
        return NULL;
    if (fread(str, 1, len, f) != len) {
        cml_free(str);
        return NULL;
    }
    str[len] = '\0';
    return str;
}

/**
 * Write a GGUF length-prefixed string (u64 len + bytes).
 * @param f (FILE*)
 * @param str (const char*)
 * @return (void)
 */
static void write_gguf_string(FILE* f, const char* str) {
    uint64_t len = strlen(str);
    fwrite(&len, 8, 1, f);
    fwrite(str, 1, len, f);
}

/**
 * Byte width of a fixed-size GGUF metadata type; 0 for strings, arrays and unknown types.
 * @param type (uint32_t)
 * @return (size_t)
 */
static size_t gguf_scalar_size(uint32_t type) {
    switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
        return 1;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
        return 2;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
        return 4;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
        return 8;
    default:
        return 0;
    }
}

static bool skip_gguf_value(FILE* f, uint32_t type, int depth);

/**
 * Seek past the elements of a GGUF array whose header was already read; false on failure.
 * @param f (FILE*)
 * @param arr_type (uint32_t)
 * @param arr_len (uint64_t)
 * @param depth (int)
 * @return (bool)
 */
static bool skip_gguf_array(FILE* f, uint32_t arr_type, uint64_t arr_len, int depth) {
    size_t width = gguf_scalar_size(arr_type);
    if (width)
        return arr_len <= LONG_MAX / width && fseek(f, (long)(arr_len * width), SEEK_CUR) == 0;
    for (uint64_t i = 0; i < arr_len; i++)
        if (!skip_gguf_value(f, arr_type, depth + 1))
            return false;
    return true;
}

/**
 * Seek past one GGUF metadata value; false if truncated, invalid or nested too deeply.
 * @param f (FILE*)
 * @param type (uint32_t)
 * @param depth (int)
 * @return (bool)
 */
static bool skip_gguf_value(FILE* f, uint32_t type, int depth) {
    size_t width = gguf_scalar_size(type);
    if (width)
        return fseek(f, (long)width, SEEK_CUR) == 0;
    if (type == GGUF_TYPE_STRING) {
        uint64_t len;
        return fread(&len, 8, 1, f) == 1 && len <= LONG_MAX && fseek(f, (long)len, SEEK_CUR) == 0;
    }
    if (type != GGUF_TYPE_ARRAY || depth >= GGUF_MAX_ARRAY_DEPTH)
        return false;
    uint32_t arr_type;
    uint64_t arr_len;
    return fread(&arr_type, 4, 1, f) == 1 && fread(&arr_len, 8, 1, f) == 1 &&
           skip_gguf_array(f, arr_type, arr_len, depth);
}

/**
 * Free a string list of `n` entries (NULL-safe).
 * @param items (char**)
 * @param n (int)
 * @return (void)
 */
static void free_string_list(char** items, int n) {
    if (!items)
        return;
    for (int i = 0; i < n; i++)
        cml_free(items[i]);
    cml_free(items);
}

/**
 * Convert a little-endian GGUF scalar to double.
 * @param raw const unsigned char* - value bytes
 * @param type uint32_t - fixed-size GGUF type
 * @return double - the value
 */
static double gguf_scalar_value(const unsigned char* raw, uint32_t type) {
    union {
        uint8_t u8;
        int8_t i8;
        uint16_t u16;
        int16_t i16;
        uint32_t u32;
        int32_t i32;
        float f32;
        uint64_t u64;
        int64_t i64;
        double f64;
    } v;
    memcpy(&v, raw, gguf_scalar_size(type));
    switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_BOOL:
        return v.u8;
    case GGUF_TYPE_INT8:
        return v.i8;
    case GGUF_TYPE_UINT16:
        return v.u16;
    case GGUF_TYPE_INT16:
        return v.i16;
    case GGUF_TYPE_UINT32:
        return v.u32;
    case GGUF_TYPE_INT32:
        return v.i32;
    case GGUF_TYPE_FLOAT32:
        return v.f32;
    case GGUF_TYPE_UINT64:
        return (double)v.u64;
    case GGUF_TYPE_INT64:
        return (double)v.i64;
    default:
        return v.f64;
    }
}

/**
 * Read a GGUF string array into a newly allocated list.
 * @param f FILE* - positioned after the array header
 * @param n uint64_t - element count
 * @return char** - NULL on failure
 */
static char** read_string_array(FILE* f, uint64_t n) {
    if (!cml_stream_has_bytes(f, n * sizeof(uint64_t)))
        return NULL;
    char** items = cml_calloc((size_t)n, sizeof(char*));
    for (uint64_t k = 0; items && k < n; k++) {
        items[k] = read_gguf_string(f);
        if (!items[k]) {
            free_string_list(items, (int)n);
            return NULL;
        }
    }
    return items;
}

/**
 * Read one metadata value, keeping scalars and tokenizer arrays and skipping other arrays.
 * @param f FILE* - positioned at the value
 * @param key const char* - metadata key
 * @param type uint32_t - value type
 * @param ctx GGUFContext* - receives recognised values
 * @return bool - false on a truncated or malformed value
 */
static bool read_metadata_value(FILE* f, const char* key, uint32_t type, GGUFContext* ctx) {
    GGUFTokenizer* tok = &ctx->tok;
    if (type != GGUF_TYPE_ARRAY) {
        GGUFScalar v = {0};
        if (type == GGUF_TYPE_STRING) {
            v.str = read_gguf_string(f);
            if (!v.str)
                return false;
        } else {
            unsigned char raw[8];
            size_t width = gguf_scalar_size(type);
            if (!width || fread(raw, width, 1, f) != 1)
                return false;
            v.num = gguf_scalar_value(raw, type);
        }
        GGUFScalar* grown = cml_realloc(ctx->kv, (size_t)(ctx->num_kv + 1) * sizeof(GGUFScalar));
        v.key             = cml_strdup(key);
        if (!grown || !v.key) {
            if (grown)
                ctx->kv = grown;
            cml_free(v.key);
            cml_free(v.str);
            return false;
        }
        ctx->kv                = grown;
        ctx->kv[ctx->num_kv++] = v;
        return true;
    }

    uint32_t arr_type;
    uint64_t n;
    if (fread(&arr_type, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1)
        return false;
    bool sized = n > 0 && n < 10000000ULL;
    if (sized && arr_type == GGUF_TYPE_STRING && strcmp(key, "tokenizer.ggml.tokens") == 0) {
        char** items = read_string_array(f, n);
        if (!items)
            return false;
        free_string_list(tok->tokens, tok->num_tokens);
        tok->tokens     = items;
        tok->num_tokens = (int)n;
        return true;
    }
    if (sized && arr_type == GGUF_TYPE_STRING && strcmp(key, "tokenizer.ggml.merges") == 0) {
        char** items = read_string_array(f, n);
        if (!items)
            return false;
        free_string_list(tok->merges, tok->num_merges);
        tok->merges     = items;
        tok->num_merges = (int)n;
        return true;
    }
    if (sized && arr_type == GGUF_TYPE_FLOAT32 && strcmp(key, "tokenizer.ggml.scores") == 0) {
        float* scores = cml_stream_has_bytes(f, n * sizeof(float))
                            ? cml_malloc((size_t)n * sizeof(float))
                            : NULL;
        if (!scores || fread(scores, sizeof(float), (size_t)n, f) != (size_t)n) {
            cml_free(scores);
            return false;
        }
        cml_free(tok->scores);
        tok->scores     = scores;
        tok->num_scores = (int)n;
        return true;
    }
    return skip_gguf_array(f, arr_type, n, 0);
}

/**
 * Find a scalar metadata entry by key.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @return const GGUFScalar* - NULL if absent
 */
static const GGUFScalar* find_scalar(GGUFContext* ctx, const char* key) {
    for (int i = 0; ctx && key && i < ctx->num_kv; i++)
        if (strcmp(ctx->kv[i].key, key) == 0)
            return &ctx->kv[i];
    return NULL;
}

/**
 * Read a numeric or boolean metadata value.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @param out double* - receives the value
 * @return bool - false if absent or a string
 */
bool gguf_get_number(GGUFContext* ctx, const char* key, double* out) {
    const GGUFScalar* v = find_scalar(ctx, key);
    if (!v || v->str)
        return false;
    *out = v->num;
    return true;
}

/**
 * Borrow a string metadata value.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @return const char* - NULL if absent or not a string
 */
const char* gguf_get_string(GGUFContext* ctx, const char* key) {
    const GGUFScalar* v = find_scalar(ctx, key);
    return v ? v->str : NULL;
}

/**
 * Integer metadata value, or fallback when absent.
 * @param ctx GGUFContext* - file opened for read
 * @param key const char* - metadata key
 * @param fallback int - value when absent
 * @return int - the value
 */
static int scalar_int(GGUFContext* ctx, const char* key, int fallback) {
    double v;
    return gguf_get_number(ctx, key, &v) && v >= 0 && v <= INT_MAX ? (int)v : fallback;
}

/**
 * Name of the i-th tensor record, or NULL.
 * @param ctx (const void*) - GGUFContext
 * @param i (int)
 * @return (const char*)
 */
static const char* tensor_name_at(const void* ctx, int i) {
    return ((const GGUFContext*)ctx)->tensors[i].name;
}

/**
 * Open a GGUF file, reading tokenizer metadata and tensor descriptors.
 * @param filepath (const char*)
 * @return (GGUFContext*)
 */
GGUFContext* gguf_open_read(const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        LOG_ERROR("gguf_open_read: cannot open %s", filepath);
        return NULL;
    }

    uint32_t magic;
    if (fread(&magic, 4, 1, f) != 1 || magic != GGUF_MAGIC) {
        LOG_ERROR("gguf_open_read: invalid GGUF magic");
        fclose(f);
        return NULL;
    }

    uint32_t version;
    if (fread(&version, 4, 1, f) != 1 || (version != 2 && version != 3)) {
        LOG_ERROR("gguf_open_read: unsupported GGUF version in %s", filepath);
        fclose(f);
        return NULL;
    }

    uint64_t num_tensors, num_metadata;
    if (fread(&num_tensors, 8, 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    if (fread(&num_metadata, 8, 1, f) != 1) {
        fclose(f);
        return NULL;
    }

    if (num_tensors > INT_MAX || num_metadata > INT_MAX) {
        LOG_ERROR("gguf_open_read: implausible tensor/metadata counts in %s", filepath);
        fclose(f);
        return NULL;
    }

    GGUFContext* ctx = cml_calloc(1, sizeof(GGUFContext));
    if (!ctx) {
        fclose(f);
        return NULL;
    }
    ctx->file         = f;
    ctx->filepath     = cml_strdup(filepath);
    ctx->is_write     = false;
    ctx->num_tensors  = (int)num_tensors;
    ctx->num_metadata = (int)num_metadata;
    ctx->alignment    = GGUF_DEFAULT_ALIGNMENT;

    for (uint64_t i = 0; i < num_metadata; i++) {
        char* key = read_gguf_string(f);
        uint32_t val_type;
        if (!key || fread(&val_type, 4, 1, f) != 1) {
            cml_free(key);
            goto malformed;
        }

        bool ok = read_metadata_value(f, key, val_type, ctx);
        cml_free(key);
        if (!ok)
            goto malformed;
    }
    int align = scalar_int(ctx, "general.alignment", 0);
    if (align > 0 && (align & (align - 1)) == 0)
        ctx->alignment = (uint32_t)align;

    ctx->tensors = cml_stream_has_bytes(f, num_tensors * 24)
                       ? cml_calloc(num_tensors, sizeof(GGUFTensorInfo))
                       : NULL;
    if (!ctx->tensors) {
        gguf_close(ctx);
        return NULL;
    }

    for (uint64_t i = 0; i < num_tensors; i++) {
        GGUFTensorInfo* info = &ctx->tensors[i];
        info->name           = read_gguf_string(f);
        uint32_t ndim;
        if (!info->name || fread(&ndim, 4, 1, f) != 1)
            goto malformed;
        if (ndim > GGUF_MAX_DIMS)
            goto malformed;
        info->ndim = (int)ndim;
        for (uint32_t d = 0; d < ndim; d++) {
            uint64_t dim;
            if (fread(&dim, 8, 1, f) != 1)
                goto malformed;
            if (dim > INT_MAX)
                goto malformed;
            info->shape[ndim - 1 - d] = (int)dim;
        }
        uint32_t type;
        if (fread(&type, 4, 1, f) != 1)
            goto malformed;
        info->type = (GGUFTensorType)type;
        if (fread(&info->offset, 8, 1, f) != 1)
            goto malformed;

        size_t numel;
        DType dtype;
        if (!tensor_numel_checked(info->shape, info->ndim, &numel))
            goto malformed;
        if (gguf_type_is_quantized(info->type)) {
            size_t block_size = (size_t)gguf_quant_block_size(info->type);
            size_t num_blocks = numel / block_size + (numel % block_size != 0);
            if (__builtin_mul_overflow(num_blocks, gguf_quant_type_size(info->type),
                                       &info->data_size))
                goto malformed;
        } else if (gguf_type_to_dtype(info->type, &dtype) &&
                   !tensor_nbytes_checked(numel, dtype, &info->data_size)) {
            goto malformed;
        }
    }

    long pos = ftell(f);
    if (pos < 0)
        goto malformed;
    cml_name_index_sync(&ctx->index, tensor_name_at, ctx, ctx->num_tensors);
    ctx->data_offset = ((uint64_t)pos + ctx->alignment - 1) & ~(uint64_t)(ctx->alignment - 1);

    return ctx;

malformed:
    LOG_ERROR("gguf_open_read: malformed tensor info in %s", filepath);
    gguf_close(ctx);
    return NULL;
}

/**
 * Create a write context that buffers tensor data in memory until close.
 * @param filepath (const char*)
 * @return (GGUFContext*)
 */
GGUFContext* gguf_open_write(const char* filepath) {
    GGUFContext* ctx = cml_calloc(1, sizeof(GGUFContext));
    if (!ctx)
        return NULL;
    ctx->filepath       = cml_strdup(filepath);
    ctx->is_write       = true;
    ctx->write_data_cap = 4096;
    ctx->write_data     = cml_malloc(ctx->write_data_cap);
    if (!ctx->write_data) {
        gguf_close(ctx);
        return NULL;
    }
    return ctx;
}

/**
 * Write a write context's header, tensor infos and buffered data to disk once.
 * @param ctx (GGUFContext*)
 * @return (int)
 */
static int gguf_flush(GGUFContext* ctx) {
    if (!ctx->is_write || !ctx->filepath || ctx->write_count <= 0 || ctx->flushed)
        return 0;
    ctx->flushed = true;
    FILE* f      = cml_atomic_open(ctx->filepath);
    if (!f)
        return -1;
    uint32_t magic   = GGUF_MAGIC;
    uint32_t version = GGUF_VERSION;
    uint64_t nt      = ctx->write_count;
    uint64_t nm      = 0;
    bool ok          = fwrite(&magic, 4, 1, f) == 1 && fwrite(&version, 4, 1, f) == 1 &&
              fwrite(&nt, 8, 1, f) == 1 && fwrite(&nm, 8, 1, f) == 1;

    for (int i = 0; ok && i < ctx->write_count; i++) {
        write_gguf_string(f, ctx->tensors[i].name);
        uint32_t ndim = (uint32_t)ctx->tensors[i].ndim;
        fwrite(&ndim, 4, 1, f);
        for (int d = ctx->tensors[i].ndim - 1; d >= 0; d--) {
            uint64_t dim = (uint64_t)ctx->tensors[i].shape[d];
            fwrite(&dim, 8, 1, f);
        }
        uint32_t type = (uint32_t)ctx->tensors[i].type;
        fwrite(&type, 4, 1, f);
        ok = fwrite(&ctx->tensors[i].offset, 8, 1, f) == 1;
    }

    long pos     = ftell(f);
    ok           = ok && pos >= 0;
    long aligned = (pos + GGUF_DEFAULT_ALIGNMENT - 1) & ~(long)(GGUF_DEFAULT_ALIGNMENT - 1);
    static const uint8_t zeros[GGUF_DEFAULT_ALIGNMENT] = {0};
    ok = ok && fwrite(zeros, 1, (size_t)(aligned - pos), f) == (size_t)(aligned - pos);
    ok = ok && fwrite(ctx->write_data, 1, ctx->write_data_size, f) == ctx->write_data_size;
    return cml_atomic_commit(f, ctx->filepath, ok);
}

/**
 * Close the context and free it, first writing out the file if it was opened for writing.
 * @param ctx (GGUFContext*)
 * @return (void)
 */
void gguf_close(GGUFContext* ctx) {
    if (!ctx)
        return;

    gguf_flush(ctx);

    if (ctx->file)
        fclose(ctx->file);
    if (ctx->tensors) {
        for (int i = 0; i < ctx->num_tensors || i < ctx->write_count; i++) {
            cml_free(ctx->tensors[i].name);
        }
        cml_free(ctx->tensors);
    }
    cml_name_index_reset(&ctx->index);
    free_string_list(ctx->tok.tokens, ctx->tok.num_tokens);
    free_string_list(ctx->tok.merges, ctx->tok.num_merges);
    cml_free(ctx->tok.scores);
    for (int i = 0; i < ctx->num_kv; i++) {
        cml_free(ctx->kv[i].key);
        cml_free(ctx->kv[i].str);
    }
    cml_free(ctx->kv);
    cml_free(ctx->filepath);
    cml_free(ctx->write_data);
    cml_free(ctx);
}

/**
 * Borrow the tokenizer metadata owned by ctx.
 * @param ctx GGUFContext* - file opened for read
 * @return const GGUFTokenizer* - NULL when the file has no vocab
 */
const GGUFTokenizer* gguf_get_tokenizer(GGUFContext* ctx) {
    if (!ctx || !ctx->tok.tokens || ctx->tok.num_tokens <= 0)
        return NULL;
    GGUFTokenizer* t    = &ctx->tok;
    t->model            = gguf_get_string(ctx, "tokenizer.ggml.model");
    t->bos_id           = scalar_int(ctx, "tokenizer.ggml.bos_token_id", -1);
    t->eos_id           = scalar_int(ctx, "tokenizer.ggml.eos_token_id", -1);
    t->unk_id           = scalar_int(ctx, "tokenizer.ggml.unknown_token_id", -1);
    t->pad_id           = scalar_int(ctx, "tokenizer.ggml.padding_token_id", -1);
    t->add_bos          = scalar_int(ctx, "tokenizer.ggml.add_bos_token", -1);
    t->add_space_prefix = scalar_int(ctx, "tokenizer.ggml.add_space_prefix", -1);
    return t;
}

/**
 * Number of tensors in an opened-for-read file.
 * @param ctx (GGUFContext*)
 * @return (int)
 */
int gguf_get_num_tensors(GGUFContext* ctx) { return ctx ? ctx->num_tensors : 0; }

/**
 * Name of the tensor at the given index, or NULL if out of range.
 * @param ctx (GGUFContext*)
 * @param index (int)
 * @return (const char*)
 */
const char* gguf_get_tensor_name(GGUFContext* ctx, int index) {
    if (!ctx || index < 0 || index >= ctx->num_tensors)
        return NULL;
    return ctx->tensors[index].name;
}

/**
 * Index of the tensor called `name` in an opened-for-read file, or -1 if absent.
 * @param ctx (GGUFContext*)
 * @param name (const char*)
 * @return (int)
 */
static int find_tensor(GGUFContext* ctx, const char* name) {
    return cml_name_index_find(&ctx->index, tensor_name_at, ctx, ctx->num_tensors, name);
}

/**
 * Quantized type a matmul kernel reads straight from a weight's GGUF blocks, or CML_QUANT_NONE.
 * @param info const GGUFTensorInfo* - tensor in the file
 * @return CMLQuantType - matching kernel type
 */
static CMLQuantType gguf_matmul_quant(const GGUFTensorInfo* info) {
    if (info->ndim != 2 || !gguf_type_is_quantized(info->type) ||
        info->shape[1] % gguf_quant_block_size(info->type) != 0)
        return CML_QUANT_NONE;
    switch (info->type) {
    case GGUF_TENSOR_Q8_0:
        return CML_QUANT_GGUF_Q8_0;
    case GGUF_TENSOR_Q4_0:
        return CML_QUANT_GGUF_Q4_0;
    case GGUF_TENSOR_Q4_K:
        return CML_QUANT_GGUF_Q4_K;
    default:
        return CML_QUANT_NONE;
    }
}

/**
 * Executed CPU tensor of the given shape, optionally without a data buffer.
 * @param shape const int* - dimensions
 * @param ndim int - rank
 * @param dtype DType - element type
 * @param with_data bool - false to leave data NULL
 * @return Tensor* - NULL on failure
 */
static Tensor* gguf_new_tensor(const int* shape, int ndim, DType dtype, bool with_data) {
    TensorConfig config = {
        .dtype = dtype, .device = DEVICE_CPU, .has_dtype = true, .has_device = true};
    Tensor* t = tensor_empty((int*)shape, ndim, &config);
    if (!t || tensor_ensure_executed(t) != 0 || !t->data) {
        tensor_free(t);
        return NULL;
    }
    if (!with_data)
        tensor_release_data(t);
    return t;
}

/**
 * Replace a tensor by its float32 cast.
 * @param t Tensor* - host tensor, consumed; may be NULL
 * @return Tensor* - NULL on failure
 */
static Tensor* gguf_as_f32(Tensor* t) {
    if (!t || t->dtype == DTYPE_FLOAT32)
        return t;
    Tensor* f = gguf_new_tensor(t->shape, t->ndim, DTYPE_FLOAT32, true);
    if (f && cml_cast_buffer(t->data, t->dtype, f->data, DTYPE_FLOAT32, t->numel) != 0) {
        tensor_free(f);
        f = NULL;
    }
    tensor_free(t);
    return f;
}

/**
 * Read a tensor as is, or a linear weight as [in, out] in blocks a kernel reads or as floats.
 * @param ctx GGUFContext* - file opened for read
 * @param name const char* - tensor name
 * @param linear bool - true for a projection weight
 * @return Tensor* - NULL if absent or unreadable
 */
static Tensor* gguf_read(GGUFContext* ctx, const char* name, bool linear) {
    if (!ctx || !name || ctx->is_write)
        return NULL;
    int idx = find_tensor(ctx, name);
    if (idx < 0)
        return NULL;
    GGUFTensorInfo* info = &ctx->tensors[idx];
    if (info->offset > (uint64_t)LONG_MAX - ctx->data_offset || (linear && info->ndim != 2))
        return NULL;
    long data_pos = (long)(ctx->data_offset + info->offset);

    bool quantized = gguf_type_is_quantized(info->type);
    DType dtype    = DTYPE_FLOAT32;
    if (!quantized && !gguf_type_to_dtype(info->type, &dtype)) {
        LOG_ERROR("gguf_read_tensor: '%s' has unsupported GGUF tensor type %d", name,
                  (int)info->type);
        return NULL;
    }
    if (fseek(ctx->file, data_pos, SEEK_SET) != 0 ||
        !cml_stream_has_bytes(ctx->file, info->data_size)) {
        LOG_ERROR("gguf_read_tensor: '%s' data lies past the end of the file", name);
        return NULL;
    }
    void* raw = cml_malloc(info->data_size);
    if (!raw || fread(raw, 1, info->data_size, ctx->file) != info->data_size) {
        cml_free(raw);
        return NULL;
    }

    CMLQuantType qt  = linear ? gguf_matmul_quant(info) : CML_QUANT_NONE;
    int out_shape[2] = {linear ? info->shape[1] : 0, linear ? info->shape[0] : 0};
    if (qt != CML_QUANT_NONE) {
        Tensor* w = gguf_new_tensor(out_shape, 2, DTYPE_FLOAT32, false);
        if (!w) {
            cml_free(raw);
            return NULL;
        }
        w->quant_type       = qt;
        w->quant_data       = raw;
        w->quant_data_bytes = info->data_size;
        return w;
    }

    Tensor* t = gguf_new_tensor(info->shape, info->ndim, dtype, true);
    if (!t || (quantized && gguf_dequantize(info->type, raw, (float*)t->data, t->numel) != 0)) {
        cml_free(raw);
        tensor_free(t);
        return NULL;
    }
    if (!quantized)
        memcpy(t->data, raw, info->data_size);
    cml_free(raw);
    if (!linear || !(t = gguf_as_f32(t)))
        return t;

    Tensor* w = gguf_new_tensor(out_shape, 2, DTYPE_FLOAT32, true);
    if (w)
        simd_transpose_f32(t->data, w->data, info->shape[0], info->shape[1]);
    tensor_free(t);
    return w;
}

/**
 * Read a named tensor; quantized tensors are dequantized to float32. NULL if absent.
 * @param ctx (GGUFContext*)
 * @param name (const char*)
 * @return (Tensor*)
 */
Tensor* gguf_read_tensor(GGUFContext* ctx, const char* name) { return gguf_read(ctx, name, false); }

/**
 * Read a named tensor as float32 whatever its type.
 * @param ctx GGUFContext* - file opened for read
 * @param name const char* - tensor name
 * @return Tensor* - NULL if absent or unreadable
 */
Tensor* gguf_read_f32(GGUFContext* ctx, const char* name) {
    return gguf_as_f32(gguf_read(ctx, name, false));
}

/**
 * Read a [out, in] projection weight as [in, out] float32, or as Q8_0, Q4_0 or Q4_K blocks only.
 * @param ctx GGUFContext* - file opened for read
 * @param name const char* - tensor name
 * @return Tensor* - NULL if absent, not 2-D, or unreadable
 */
Tensor* gguf_read_linear(GGUFContext* ctx, const char* name) { return gguf_read(ctx, name, true); }

/**
 * Read a 2-D weight like gguf_read_linear, but only when it can stay in quantized blocks.
 * @param ctx GGUFContext* - file opened for read
 * @param name const char* - tensor name
 * @return Tensor* - NULL if absent, unreadable or stored in another format
 */
Tensor* gguf_read_blocks(GGUFContext* ctx, const char* name) {
    int idx   = ctx && name && !ctx->is_write ? find_tensor(ctx, name) : -1;
    bool kept = idx >= 0 && gguf_matmul_quant(&ctx->tensors[idx]) != CML_QUANT_NONE;
    return kept ? gguf_read(ctx, name, true) : NULL;
}

/**
 * Append a tensor's raw bytes to the write buffer, recording its metadata; -1 on error.
 * @param ctx (GGUFContext*)
 * @param name (const char*)
 * @param tensor (Tensor*)
 * @return (int)
 */
int gguf_write_tensor(GGUFContext* ctx, const char* name, Tensor* tensor) {
    if (!ctx || !name || !tensor || !ctx->is_write)
        return -1;
    if (ctx->write_count >= ctx->tensors_cap) {
        int cap               = ctx->tensors_cap ? ctx->tensors_cap * 2 : 64;
        GGUFTensorInfo* grown = cml_realloc(ctx->tensors, (size_t)cap * sizeof(GGUFTensorInfo));
        if (!grown)
            return -1;
        ctx->tensors     = grown;
        ctx->tensors_cap = cap;
    }

    GGUFTensorType type;
    if (!dtype_to_gguf_type(tensor->dtype, &type) || tensor->ndim > GGUF_MAX_DIMS) {
        LOG_ERROR("gguf_write_tensor: '%s' (dtype %d, %d dims) has no GGUF encoding", name,
                  (int)tensor->dtype, tensor->ndim);
        return -1;
    }

    Tensor* src = tensor_dense(tensor);
    if (!src || !src->data || !device_is_host(src->device)) {
        LOG_ERROR("gguf_write_tensor: '%s' has no host data", name);
        if (src != tensor)
            tensor_free(src);
        return -1;
    }

    size_t data_size = tensor->numel * cml_dtype_size(tensor->dtype);
    size_t offset =
        (ctx->write_data_size + GGUF_DEFAULT_ALIGNMENT - 1) & ~(size_t)(GGUF_DEFAULT_ALIGNMENT - 1);

    while (offset + data_size > ctx->write_data_cap) {
        uint8_t* grown = cml_realloc(ctx->write_data, ctx->write_data_cap * 2);
        if (!grown) {
            if (src != tensor)
                tensor_free(src);
            return -1;
        }
        ctx->write_data = grown;
        ctx->write_data_cap *= 2;
    }

    char* name_copy = cml_strdup(name);
    if (!name_copy) {
        if (src != tensor)
            tensor_free(src);
        return -1;
    }
    GGUFTensorInfo* info = &ctx->tensors[ctx->write_count];
    info->name           = name_copy;
    info->ndim           = tensor->ndim;
    for (int d = 0; d < tensor->ndim; d++)
        info->shape[d] = tensor->shape[d];
    info->type      = type;
    info->offset    = offset;
    info->data_size = data_size;

    memset(ctx->write_data + ctx->write_data_size, 0, offset - ctx->write_data_size);
    memcpy(ctx->write_data + offset, src->data, data_size);
    if (src != tensor)
        tensor_free(src);
    ctx->write_data_size = offset + data_size;
    ctx->write_count++;
    return 0;
}

/**
 * Save all of a module's named parameters to a GGUF file.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_save_gguf(Module* module, const char* filepath) {
    if (!module || !filepath)
        return -1;

    NamedParameter* named_params = NULL;
    int num_params               = 0;
    if (module_named_parameters(module, &named_params, &num_params) != 0)
        return -1;

    GGUFContext* ctx = gguf_open_write(filepath);
    if (!ctx) {
        module_named_parameters_free(named_params, num_params);
        return -1;
    }

    int rc = 0;
    for (int i = 0; i < num_params; i++) {
        if (named_params[i].parameter && named_params[i].parameter->tensor &&
            gguf_write_tensor(ctx, named_params[i].name, named_params[i].parameter->tensor) != 0)
            rc = -1;
    }

    if (rc == 0 && gguf_flush(ctx) != 0)
        rc = -1;
    if (rc != 0)
        ctx->flushed = true;
    gguf_close(ctx);
    module_named_parameters_free(named_params, num_params);
    return rc;
}

/**
 * Load module parameters from a GGUF file; -1 on any missing or mismatched key.
 * @param module (Module*)
 * @param filepath (const char*)
 * @return (int)
 */
int module_load_gguf(Module* module, const char* filepath) {
    if (!module || !filepath)
        return -1;

    GGUFContext* ctx = gguf_open_read(filepath);
    if (!ctx)
        return -1;

    NamedParameter* named_params = NULL;
    int num_params               = 0;
    if (module_named_parameters(module, &named_params, &num_params) != 0) {
        gguf_close(ctx);
        return -1;
    }

    bool* used = cml_calloc((size_t)ctx->num_tensors + 1, sizeof(bool));
    if (!used) {
        module_named_parameters_free(named_params, num_params);
        gguf_close(ctx);
        return -1;
    }

    int rc = 0;
    for (int i = 0; i < num_params; i++) {
        Tensor* target = named_params[i].parameter ? named_params[i].parameter->tensor : NULL;
        if (!target)
            continue;
        const char* key = named_params[i].name;
        int idx         = find_tensor(ctx, key);
        if (idx < 0) {
            LOG_ERROR("module_load_gguf: missing key '%s'", key);
            rc = -1;
            continue;
        }
        used[idx]      = true;
        Tensor* loaded = gguf_read_tensor(ctx, key);
        if (!loaded) {
            LOG_ERROR("module_load_gguf: cannot read key '%s'", key);
            rc = -1;
            continue;
        }
        if (tensor_load_checked(target, loaded, key) != 0)
            rc = -1;
        tensor_free(loaded);
    }

    for (int i = 0; i < ctx->num_tensors; i++)
        if (!used[i])
            LOG_WARNING("module_load_gguf: unexpected key '%s' in %s", ctx->tensors[i].name,
                        filepath);

    cml_free(used);
    gguf_close(ctx);
    module_named_parameters_free(named_params, num_params);
    return rc;
}
