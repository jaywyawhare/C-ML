#ifndef CML_OPS_IR_FLAMEGRAPH_H
#define CML_OPS_IR_FLAMEGRAPH_H

#include "ops/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

struct IRNode;

/**
 * Whether kernel spans are recorded: FLAMEGRAPH, PROFILE or VIZ is on and NO_EXPORT is off.
 * @return (int)
 */
int cml_flame_enabled(void);

/**
 * Clear the accumulated spans (call at the start of a step you want to profile).
 * @return (void)
 */
void cml_flame_reset(void);

/**
 * Record one kernel span; no-op when recording is off.
 * @param node (const struct IRNode*) - read, not kept
 * @param ms (double) - measured wall time
 * @return (void)
 */
void cml_flame_record(const struct IRNode* node, double ms);

/**
 * Write the recorded spans as flamegraph JSON, keeping them in the buffer.
 * @param path (const char*)
 * @return (int) - 0 on success, -1 on error, when disabled or without spans
 */
int cml_flame_export(const char* path);

/**
 * Write recorded spans to `path` in Chrome Trace Event format; returns 0 on success, -1 otherwise.
 * @param path (const char*)
 * @return (int)
 */
int cml_flame_export_chrome_trace(const char* path);

/**
 * Total number of recorded node executions, including any the timeline dropped.
 * @return (long long)
 */
long long cml_flame_num_spans(void);

#ifdef __cplusplus
}
#endif

#endif
