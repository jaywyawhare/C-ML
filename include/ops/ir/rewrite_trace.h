#ifndef CML_OPS_IR_REWRITE_TRACE_H
#define CML_OPS_IR_REWRITE_TRACE_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Whether match recording is active (VIZ or REWRITE_TRACE set, export allowed).
 * @return (bool)
 */
bool cml_rewrite_trace_enabled(void);

/**
 * Start a named rewrite pass; subsequent records are grouped under it.
 * @param pass_name (const char*)
 * @return (void)
 */
void cml_rewrite_trace_begin_pass(const char* pass_name);

/**
 * Record one successful rewrite rule application.
 * @param rule (const char*)
 * @param op (const char*) - op name of the matched node
 * @param from (const char*) - output name before
 * @param to (const char*) - output name after
 * @param dur_us (double) - time spent, in microseconds
 * @return (void)
 */
void cml_rewrite_trace_record(const char* rule, const char* op, const char* from, const char* to,
                              double dur_us);

/**
 * Drop all recorded events and passes.
 * @return (void)
 */
void cml_rewrite_trace_reset(void);

/**
 * Recorded passes and matches as JSON.
 * @return (char*) - caller frees, NULL if nothing was recorded
 */
char* cml_rewrite_trace_export_json(void);

#ifdef __cplusplus
}
#endif

#endif
