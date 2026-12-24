# Kernel Studio

Kernel Studio is the dashboard that shows what C-ML did with your program: the graph, the
kernels before and after optimization, training curves and where the time went.

```bash
VIZ=1 ./your_program
```

This opens the dashboard and writes these files to the working directory:

| File | Contents |
|------|----------|
| `graph.json` | IR graph with dead and fused flags, and the layer each node came from |
| `kernels.json` | Kernels, `unoptimized` and `optimized` side by side |
| `training.json` | Loss, accuracy and learning rate per epoch, plus weight and gradient distributions |
| `model_architecture.json` | Layers and parameter counts |
| `flamegraph.json` | Time per kernel |

Graph and kernel files are rewritten only when the graph changes shape, at most once a
second. `training.json` is updated up to once a second and when an epoch closes.

`NO_EXPORT=1` writes nothing and skips the work behind it, which is what you want for
benchmarks and long runs. Setting it together with `VIZ=1` makes `cml_init()` fail.

## Graph

Each node carries a `scope`, the module path that created it, such as `Sequential/Linear`.
Turn on **Group by module scope** to fold primitives back into the layers they came from.
Scopes are only recorded under `VIZ=1`.

Nodes marked **DEAD** are read by nothing and get removed. Nodes marked **FUSED** run inside
another kernel.

## Kernels

Switch between the unoptimized and optimized list to see what fusion did. For example, this
is five ops:

```c
t = sqrt(log(exp(a + b))) * c;
```

It runs as one loop over the elements, and the intermediate results are never written to
memory. See [Optimizations](optimizations.md) for the rules.

## Profile

`VIZ=1` times every kernel. Entries are grouped by phase, op and size, so the file stays
small however long the run is:

| Field | Meaning |
|-------|---------|
| `ms` | Total time |
| `count` | Number of executions |
| `max_ms` | Slowest single execution |

A large `max_ms` with a small `count` is usually a one-off such as an allocation, not a hot
loop. The file is written when the process exits. Set `FLAMEGRAPH=0` to skip timing.

## From C

```c
CMLGraph_t ir = cml_ir_new(IR_TARGET_C);
cml_ir_enable_auto_capture(ir);
Tensor* c = tensor_add(tensor_mul(a, b), a);
cml_ir_disable_auto_capture();

char* before = cml_ir_to_string(ir);
cml_ir_optimize(ir);
char* after = cml_ir_to_string(ir);
printf("%s\n%s\n", before, after);
cml_free(before);
cml_free(after);

char* json = cml_ir_export_kernel_analysis(ir, true);
cml_free(json);

cml_ir_free(ir);
```

To read the generated code, run with `DEBUG=4`.

`examples/demos/comprehensive_fusion_example.c` is a complete program. After a build with
examples on, run `./build/bin/comprehensive_fusion_example`.

## Adding an op to fusion

1. Teach `cml_fuse_elementwise_supported()` and the fused step evaluator in
   `src/ops/ir/execution.c` the new op.
2. Add its C expression to `src/ops/ir/gpu/cstyle.c`.
3. Add a test that the fused result is bit-identical to the unfused one.
