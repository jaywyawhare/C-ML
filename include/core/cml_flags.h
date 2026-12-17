#ifndef CML_CORE_FLAGS_H
#define CML_CORE_FLAGS_H

#include <stdbool.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CML_FLAG_LIST(X)                                                                           \
                                                                                                   \
    X(DEBUG, "DEBUG", 0,                                                                           \
      "Leveled debug output: 1 flags/devices, 2 per-op timings, 3 debug logs, 4 kernel source, "   \
      "5 graph IR")                                                                                \
    X(NO_COLOR, "NO_COLOR", 0, "Disable ANSI color in log output")                                 \
    X(NOOPT, "NOOPT", 0, "Disable IR/kernel optimization passes")                                  \
    X(PROFILE, "PROFILE", 0, "Enable kernel/op profiling")                                         \
    X(NO_MEMORY_PLANNER, "NO_MEMORY_PLANNER", 0,                                                   \
      "Disable the graph memory planner (allocate each buffer independently)")                     \
    X(NO_EXPORT, "NO_EXPORT", 0,                                                                   \
      "Emit no dashboard/metrics files at all (training.json, graph.json, kernels.json, "          \
      "flamegraph.json) and skip the work that builds them. Mutually exclusive with VIZ")          \
    X(WINO, "WINO", -1, "Winograd conv override: -1 auto, 0 force off, 1 force on")                \
    X(CHECK_OOB, "CHECK_OOB", 0, "Enable out-of-bounds index checking in kernels")                 \
    X(CHECK_NAN, "CHECK_NAN", 0, "Fail the run at the first op producing a NaN or Inf output")     \
    X(VALIDATE_WITH_CPU, "VALIDATE_WITH_CPU", 0,                                                   \
      "Re-run graphs on CPU and diff results against the active backend")                          \
    X(OPENCL_MIN_FLOPS, "OPENCL_MIN_FLOPS", 50000000,                                              \
      "Smallest graph (FLOPs) BACKEND=opencl runs on the GPU; smaller graphs stay on CPU")         \
    X(CACHELEVEL, "CACHELEVEL", 2, "Kernel cache level: 0 none, 1 memory, 2 memory+disk")          \
    X(PLAN_CACHE_MB, "PLAN_CACHE_MB", 512,                                                         \
      "Per-thread budget (MiB) for buffers held by cached execution plans")                        \
                                                                                                   \
    X(JIT, "JIT", 1, "JIT control: 0 off, 1 on, 2 on but graphs disabled")                         \
    X(TC, "TC", 1, "Use tensor cores when available")                                              \
    X(TC_SELECT, "TC_SELECT", -1, "Select a specific tensor-core config (-1 auto)")                \
    X(TRANSCENDENTAL, "TRANSCENDENTAL", 1,                                                         \
      "Transcendental ops: 0 hardware, 1 auto, 2 always polynomial approximation")                 \
    X(NOLOCALS, "NOLOCALS", 0, "Disable use of local/shared memory in kernels")                    \
    X(SPLIT_REDUCEOP, "SPLIT_REDUCEOP", 1, "Split large reduce ops for parallelism")               \
    X(IGNORE_BEAM_CACHE, "IGNORE_BEAM_CACHE", 0, "Ignore the on-disk BEAM search cache")           \
    X(FUSE_OPTIM, "FUSE_OPTIM", 0,                                                                 \
      "Realize gradients in one backward-graph pass before the "                                   \
      "optimizer update (all optimizers)")                                                         \
    X(MAX_BUFFER_SIZE, "MAX_BUFFER_SIZE", 0,                                                       \
      "Cap single buffer allocation size in bytes (0 = "                                           \
      "unlimited)")                                                                                \
                                                                                                   \
    X(BEAM, "BEAM", 0, "Number of beams in kernel beam search (0 = disabled)")                     \
    X(DISABLE_FUSION, "DISABLE_FUSION", 0, "Disable operator fusion in the scheduler")             \
    X(DISABLE_JIT, "DISABLE_JIT", 0, "Disable JIT compilation (force interpreter/BLAS path)")      \
    X(VIZ, "VIZ", 0, "Launch the graph/kernel visualizer")                                         \
    X(FLAMEGRAPH, "FLAMEGRAPH", 0, "Capture per-node timings into flamegraph.json (VIZ implies)")  \
    X(REWRITE_TRACE, "REWRITE_TRACE", 0, "Record rewrite-rule firings (VIZ implies)")              \
    X(TINYJIT, "TINYJIT", 0, "Route CPU executes through TinyJit verified replay")                 \
    X(TINYJIT_REPLAY, "TINYJIT_REPLAY", 0, "Replay verified graph shapes by a plain node walk")    \
    X(FUSION_SCHEDULER, "FUSION_SCHEDULER", 1, "Elementwise fusion scheduler (0 disables)")        \
    X(ST_FUSE, "CML_ST_FUSE", 1, "Fuse movement inputs into elementwise kernels")                  \
    X(RANGEIFY, "CML_RANGEIFY", 0, "Execute standalone movement ops via rangeify gathers")         \
    X(TILED_MATMUL, "CML_TILED_MATMUL", 0, "Use the LDS-tiled reference matmul over BLAS")         \
    X(STRICT_GRAD, "CML_STRICT_GRAD", 0, "Fail backward when an op has no gradient rule")

typedef enum {
#define CML_FLAG_ENUM(id, name, dflt, desc) CML_FLAG_##id,
    CML_FLAG_LIST(CML_FLAG_ENUM)
#undef CML_FLAG_ENUM
        CML_FLAG_COUNT
} CmlFlag;

/**
 * Read all flags from the environment. Idempotent and thread-safe; called
 * automatically on first cml_flag() access, and explicitly from cml_init().
 * @return (void)
 */
void cml_flags_init(void);

/**
 * Current integer value of a flag.
 * @param id (CmlFlag)
 * @return (int)
 */
int cml_flag(CmlFlag id);

/**
 * Convenience: true when the flag is non-zero.
 * @param id (CmlFlag)
 * @return (bool)
 */
bool cml_flag_enabled(CmlFlag id);

/**
 * True if the flag was explicitly set via the environment (vs. left at default).
 * Useful for tri-state overrides such as WINO.
 * @param id (CmlFlag)
 * @return (bool)
 */
bool cml_flag_was_set(CmlFlag id);

/**
 * True when VIZ is on and NO_EXPORT is off: the single gate for every VIZ-only path.
 * @return (bool)
 */
bool cml_viz_enabled(void);

/**
 * The environment-variable name / description for a flag.
 * @param id (CmlFlag)
 * @return (const char*)
 */
const char* cml_flag_name(CmlFlag id);
const char* cml_flag_desc(CmlFlag id);

/**
 * Scoped override, mirroring tinygrad `with Context(FLAG=value):`.
 * cml_flag_push() returns the previous value; pass it back to cml_flag_pop().
 * @param id (CmlFlag)
 * @param value (int)
 * @return (int)
 */
int cml_flag_push(CmlFlag id, int value);
void cml_flag_pop(CmlFlag id, int previous);

/**
 * Print every flag whose value differs from its default (used by DEBUG>=1).
 * @param out (FILE*)
 * @return (void)
 */
void cml_flags_dump(FILE* out);

#ifdef __cplusplus
}
#endif

#endif
