#ifndef CML_ERROR_CODES_H
#define CML_ERROR_CODES_H

#define CM_SUCCESS 0
#define CM_MEMORY_ALLOCATION_ERROR -1
#define CM_INVALID_ARGUMENT -2
#define CM_OPERATION_FAILED -3
#define CM_NOT_IMPLEMENTED -4
#define CM_INVALID_STATE -5

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Human-readable name for a CM_* code (stable, never NULL).
 * @param code (int)
 * @return (const char*)
 */
const char* cml_error_string(int code);

#ifdef __cplusplus
}
#endif

#endif
