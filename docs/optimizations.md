# Optimizations

What C-ML does to run fast on the CPU, how to turn each part off, and how to measure it.

## Fusion

Before a graph runs on the CPU, `cml_ir_prepare_cpu()` does two things:

1. Breaks composite ops into primitives.
2. Fuses them. A chain of elementwise ops whose results have a single reader becomes one
   `UOP_FUSED_ELEMENTWISE` node. Reshape, permute, expand, shrink and flip are read through
   an index map instead of being copied. Elementwise ops also fold into the reduction or
   matmul next to them.

`cml_ir_optimize()` removes dead nodes and then runs the same preparation, so you can look at
the graph that will actually run.

A result that was fused away is never written. Call `tensor_pin()` on it before execution if
you need to read it.

The code is in `src/ops/ir/fuse_elementwise.c` and `src/ops/ir/execution.c`.

## Compiled kernels

When C-ML is built with LLVM, fused nodes are compiled to native code. The C ones go through
the system `cc` and are cached on disk under `~/.cache/cml/aot`, so a second run starts faster. Without LLVM the
interpreter runs the same graph.

There are no hand-written SIMD kernels. The functions in `simd_math.h` are plain loops that
the compiler vectorizes, so `cml_get_simd_caps()` always reports nothing.

## BLAS

Matmul goes to a BLAS library loaded at runtime. C-ML tries MKL, OpenBLAS, ATLAS and CBLAS on
Linux, and Accelerate on macOS. Set `BLAS_LIB=/path/to/lib.so` to choose one, or
`CML_NO_BLAS=1` to use none.

BLAS gets half the online CPUs unless `OMP_NUM_THREADS` or the library's own variable is set.

## Caches

| Cache | Holds | Limit |
|-------|-------|-------|
| Plan cache | Output buffers for graphs seen before | 32 plans, `PLAN_CACHE_MB` (512) per thread |
| Kernel cache | Compiled kernels | 256 entries, least recently used goes first |

The plan cache is keyed by a hash of the graph structure. Buffer sizes are checked before
reuse, so a hash collision can't change a result.

In a training loop, reset with `cml_autograd_step_end(loss)` or `cml_reset_ir_graph_only()`.
They free the graph and keep both caches. `cml_reset_ir_context()` drops the plans too.

## Threads and memory

Large loops run on a global thread pool, sized by `CML_THREADS` (default: all cores, `1`
turns it off). Small allocations use per-thread size classes and large ones use a TLSF
allocator. See [Memory Management](memory_management.md).

## Build flags

`CML_NATIVE_OPTIMIZATIONS` is on by default and adds `-march=native`. Turn it off if the
binary has to run on another machine. Configure with `-DCMAKE_BUILD_TYPE=Release` for timing.

## Measuring

```c
printf("BLAS: %s\n", cml_blas_get_library_name(cml_blas_get_context()));
cml_kernel_cache_print_stats();
printf("hit rate: %.2f\n", cml_kernel_cache_hit_rate());
```

`CML_PROFILE_BEGIN(name)` and `CML_PROFILE_END()` time a region when `CML_PROFILE=1` is set,
and `cml_profiler_report()` prints the totals. `VIZ=1` gives a per-kernel breakdown in [Kernel Studio](kernel_studio.md).

## When a result looks wrong

Optimizations must not change results, so compare against a run without them:

| Variable | Turns off |
|----------|-----------|
| `NOOPT=1` | All graph optimization |
| `DISABLE_FUSION=1` | Fusion only |
| `JIT=0` | JIT only |

GPU backends are covered in [GPU Backends](gpu_backends.md).
