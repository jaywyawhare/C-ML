#ifndef CML_CORE_NPY_IO_H
#define CML_CORE_NPY_IO_H

#include "tensor/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Save a contiguous tensor as a NumPy .npy file (version 1.0, C order). Returns 0 on success.
 * @param t (Tensor*)
 * @param path (const char*)
 * @return (int)
 */
int cml_tensor_save_npy(Tensor* t, const char* path);

/**
 * Load a NumPy .npy file in C order.
 * @param path (const char*)
 * @return (Tensor*) - new tensor the caller frees, NULL on error or an unsupported format
 */
Tensor* cml_tensor_load_npy(const char* path);

#ifdef __cplusplus
}
#endif

#endif
