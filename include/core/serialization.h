#ifndef CML_CORE_SERIALIZATION_H
#define CML_CORE_SERIALIZATION_H

#include "nn.h"
#include "tensor/tensor.h"
#include "optim.h"
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

int module_save(Module* module, const char* filepath);
int module_load(Module* module, const char* filepath);
int module_save_stream(Module* module, FILE* file);
int module_load_stream(Module* module, FILE* file);

int tensor_write_file(Tensor* tensor, const char* filepath);
Tensor* tensor_read_file(const char* filepath);
int tensor_write_stream(Tensor* tensor, FILE* file);
Tensor* tensor_read_stream(FILE* file);

int optimizer_save(Optimizer* optimizer, const char* filepath);
int optimizer_load(Optimizer* optimizer, const char* filepath);
int optimizer_save_stream(Optimizer* optimizer, FILE* file);
int optimizer_load_stream(Optimizer* optimizer, FILE* file);

int tensor_load_checked(Tensor* dst, Tensor* src, const char* key);
bool cml_stream_has_bytes(FILE* file, uint64_t need);
uint8_t* cml_read_file(const char* path, size_t max_len, size_t* out_len);

/**
 * Little-endian uint16 at @p p.
 * @param p (const uint8_t*)
 * @return (uint16_t)
 */
static inline uint16_t cml_rd_le16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

/**
 * Little-endian uint32 at @p p.
 * @param p (const uint8_t*)
 * @return (uint32_t)
 */
static inline uint32_t cml_rd_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/**
 * Little-endian uint64 at @p p.
 * @param p (const uint8_t*)
 * @return (uint64_t)
 */
static inline uint64_t cml_rd_le64(const uint8_t* p) {
    return (uint64_t)cml_rd_le32(p) | ((uint64_t)cml_rd_le32(p + 4) << 32);
}

FILE* cml_atomic_open(const char* path);
int cml_atomic_commit(FILE* f, const char* path, bool ok);

typedef struct NamedParameter {
    char* name;
    Parameter* parameter;
} NamedParameter;

int module_named_parameters(Module* module, NamedParameter** named_params, int* num_params);
void module_named_parameters_free(NamedParameter* named_params, int num_params);

typedef struct NamedBuffer {
    char* name;
    Tensor* tensor;
} NamedBuffer;

int module_named_buffers(Module* module, NamedBuffer** out, int* count);
void module_named_buffers_free(NamedBuffer* nb, int count);

#ifdef __cplusplus
}
#endif

#endif
