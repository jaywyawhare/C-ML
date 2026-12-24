# Kernel Studio Quick Reference

The full guide is in [Kernel Studio](kernel_studio.md).

| Command | Effect |
|---------|--------|
| `VIZ=1 ./prog` | Export everything and open the dashboard |
| `FLAMEGRAPH=1 ./prog` | Only record kernel timings |
| `REWRITE_TRACE=1 ./prog` | Only record rewrite rule firings |
| `NO_EXPORT=1 ./prog` | Write no files. Can't be combined with `VIZ=1` |
| `DEBUG=2 ./prog` | One line per executed op |
| `DEBUG=4 ./prog` | Print the C source of every compiled kernel |

| Tab | Shows | File |
|-----|-------|------|
| Graph | IR graph with dead and fused nodes | `graph.json` |
| Training | Loss, accuracy, learning rate, weight and gradient spread | `training.json` |
| Kernels | Kernels before and after optimization | `kernels.json` |
| Rewrites | Rewrite rules that fired | |
| Profile | Time per kernel | `flamegraph.json` |

| Function | Use |
|----------|-----|
| `cml_ir_to_string(ir)` | Print a graph |
| `cml_ir_optimize(ir)` | Remove dead nodes and fuse |
| `cml_ir_export_kernel_analysis(ir, optimized)` | Kernel listing as JSON |

Free the returned strings with `cml_free`.

If ops don't fuse, the usual reasons are that a result has more than one reader, that it is
pinned with `tensor_pin`, or that fusion is off (`NOOPT=1`, `DISABLE_FUSION=1`).
