# Formal verification

TLA+ models of three C-ML protocols where the bugs are about ordering, which the C
tests can't cover exhaustively. Each model has two configs: `*_correct.cfg` must
pass, and `*_broken.cfg` has one planted bug that TLC must find. `run.sh` checks both.

## Run

```bash
TLA2TOOLS=/path/to/tla2tools.jar ./verification/run.sh
```

If `TLA2TOOLS` is not set, `run.sh` looks for `$HOME/.cache/tla/tla2tools.jar`. CI
runs this in the nightly `formal` job.

## Models

| Spec | Code | What must hold | Planted bug |
|------|------|----------------|-------------|
| `IRReset` | `src/ops/ir/context.c`, `src/cml.c` | A tensor still in use is not left dangling by `cml_reset_*` | The input is not kept alive, so the reset frees it |
| `HCQSignal` | `src/ops/ir/hcq.c`, `src/ops/ir/hcq_backend.c` | A command never reads a buffer before it has been written | The consumer skips the signal wait |
| `RingAllreduce` | `src/distributed/ring_allreduce.c` | Every rank's contribution is counted exactly once | One step too few (`N-2` instead of `N-1`) |

## Limits

The models describe the protocols, not the C source. They won't catch a typo or a
buffer overrun. They are also small:

- `IRReset`: one input tensor, one reset per decode step
- `HCQSignal`: one producer, one consumer, one buffer
- `RingAllreduce`: 4 ranks

If you change one of the files above, run `run.sh` again, and update the spec if the
protocol changed.
