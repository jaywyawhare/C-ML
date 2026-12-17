# BEAM Search Auto-Tuning

C-ML's BEAM autotuner is built into the OpenCL IR backend and tunes tile parameters for GEMM kernels using OpenCL profiling events. It is opt-in through the `BEAM` environment variable.


## OpenCL GEMM BEAM Autotuner

**File:** `src/ops/ir/gpu/opencl_ir_backend.c`

The OpenCL IR backend has a built-in GEMM-specific autotuner that generates and benchmarks parameterized tile kernels. It is specialized for GEMM and uses OpenCL profiling events for timing.

### How It Works

At backend init, a set of parameterized `beam_gemm_N` kernels is compiled - each with different tile sizes and register blocks. On the first GEMM call for a given (M, N, K) shape, the autotuner benchmarks all applicable variants and caches the winner. Subsequent calls for the same shape use the cached variant with zero tuning overhead.

```
Backend init:
  compile beam_gemm_0 .. beam_gemm_N  (all valid tile variants)

First GEMM for shape (M, N, K):
  for each applicable variant:
    1 warmup run
    probe run → skip if >4× slower than current best
    3 timed runs via CL_PROFILING_COMMAND_START/END
    take median
  store winner in 64-entry cache keyed by (M<<40)|(N<<20)|K

Subsequent calls:
  cache hit → dispatch cached variant directly
```

### Parameter Space

| Parameter | Values | Notes |
|-----------|--------|-------|
| Tile M × N | 128×128, 128×64, 64×128, 64×64 | Larger tiles preferred first |
| K tile (TSK) | 16, 8 | |
| Register block M × N | 8×8, 8×4, 4×8, 4×4 | Higher compute density preferred first |
| SLM row padding | 0, 1 | Avoids bank conflicts |
| A layout | always transposed | Proven faster on Intel Xe |

Variants are rejected before compilation if:
- WG size > 512
- Tile loading is not evenly divisible across threads
- Register pressure (acc + a + b) > 80 floats
- SLM usage > 64 KB

A variant is skipped during autotuning if M < TSM or N < TSN or M/N/K not divisible by the tile sizes.

### Environment Variable

```bash
export BEAM=0    # Disable (default when unset): use static matmul / matmul_naive only
export BEAM=4    # Enable, limiting the search to the first 4 applicable variants
```

When disabled, the backend falls back to:
- `matmul` - for M,N multiples of 128 and K multiple of 16
- `matmul_naive` - for all other shapes

### Logging

Set log level to INFO to see autotuning progress:

```
BEAM: compiled 32 GEMM variants
BEAM: autotuning GEMM M=1024 N=1024 K=1024 (width=32, 32 variants)...
BEAM:   V0: TSM=128 TSN=128 TSK=16 reg=8x8 pad=0 -> 142.3 GFLOPS (7.55 ms)
BEAM:   V1: TSM=128 TSN=128 TSK=16 reg=8x8 pad=1 -> 139.1 GFLOPS (7.72 ms)
BEAM:   V2: TSM=128 TSN=64  TSK=16 reg=8x8 pad=0 -> SKIP (probe 31.2ms, best 7.5ms)
BEAM: WINNER V0 (TSM=128 TSN=128 TSK=16 reg=8x8 pad=0) -> 142.3 GFLOPS
```
