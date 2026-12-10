#ifndef CML_TORCH_SELECTIVE_BUILD_H
#define CML_TORCH_SELECTIVE_BUILD_H

#include "core/export.h"
#include "ops/uops.h"
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_TORCH_MAX_SELECTIVE_DTYPES 16

typedef struct TorchSelectiveBuildConfig {
    bool all_enabled;
    bool enabled[UOP_COUNT];
    bool dtype_enabled[CML_TORCH_MAX_SELECTIVE_DTYPES];
} TorchSelectiveBuildConfig;

CML_API TorchSelectiveBuildConfig torch_selective_build_all(void);
CML_API TorchSelectiveBuildConfig torch_selective_build_none(void);

CML_API void torch_selective_build_enable_op(TorchSelectiveBuildConfig* cfg, UOpType op);
CML_API void torch_selective_build_enable_ops(TorchSelectiveBuildConfig* cfg, const UOpType* ops,
                                              int count);

CML_API void torch_selective_build_apply(const TorchSelectiveBuildConfig* cfg);
CML_API void torch_selective_build_reset(void);

CML_API bool torch_selective_build_is_op_enabled(UOpType op);
CML_API bool torch_selective_build_is_dtype_enabled(DType dtype);

/**
 * Parse a comma-separated, case-insensitive list of UOp names into `out`, skipping unknown names.
 * @param spec (const char*)
 * @param out (TorchSelectiveBuildConfig*)
 * @return (int)
 */
CML_API int torch_selective_build_from_string(const char* spec, TorchSelectiveBuildConfig* out);

/**
 * Derive required ops from a loaded .cpte program
 * @param pte_path (const char*)
 * @param out (TorchSelectiveBuildConfig*)
 * @return (int)
 */
CML_API int torch_selective_build_from_pte(const char* pte_path, TorchSelectiveBuildConfig* out);

CML_API int torch_selective_build_save(const TorchSelectiveBuildConfig* cfg, const char* path);
CML_API int torch_selective_build_load(const char* path, TorchSelectiveBuildConfig* out);

#ifdef __cplusplus
}
#endif

#endif
