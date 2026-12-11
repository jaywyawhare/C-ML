# Architecture review (December 2026)

A pass over every subsystem under `src/` (about 163k lines across 13 directories): what was
suboptimal, what changed, how it was verified, and what is still a known limitation.

## Verification baseline

| Check | Result |
|---|---|
| Full test suite (default configuration, includes distributed) | 317 / 317 pass, 0 build warnings |
| Same suite under AddressSanitizer + UndefinedBehaviorSanitizer | 317 / 317 pass, 0 sanitizer reports |
| Full test suite on macOS (Apple silicon, Metal on), Release build | 313 / 313 pass, 0 build warnings; Metal dispatch clean under `NSZombieEnabled` |
| clang static analyzer (`scan-build`) over the library | 46 reports: 2 real bugs fixed, 44 traced to invariants that rule them out |
| Python bindings, including the PyTorch parity sweep | 405 / 405 pass with distributed on; 203 pass and the distributed module skips with it off |
| TLA+ models (IR reset, HCQ signalling, ring all-reduce) | each correct spec holds and each broken variant is refuted |
| Model regression, greedy decoding | byte-identical before and after on stories15M (f32, Q4_0, Q8_0) and TinyLlama 1.1B Q4_K_M |
| Every commit builds; every function carries a docblock | enforced by `scripts/check_docblocks.py` and the pre-commit hook |

## Subsystems

### `ops/ir`: lazy graph, scheduler, execution (78k lines)

- **Graph lifetime.** Executed nodes were never retired, so long loops grew the graph without
  bound. Nodes now retire after execution with their edge references released (`02fdc922`); KV
  caches survive graph resets and unbounded growth warns once (`548147bc`).
- **Graph construction.** `cml_ir_new` set fields one by one on recycled pool memory, so a new
  field read garbage; it now zeroes the whole struct (`0144144a`, found by UBSan).
- **Fusion.** Transposes, reduce prologues and matmul epilogues fold into their consumers
  (`3ee2c089`); bias rows broadcast through fast paths (`5f8a500f`).
- **Op definitions.** Two op tables and duplicated uop builders were merged into one
  (`3b93b004`).
- **Execution.** Lower-then-run is in place: `cml_lower_to_program` fixes each step's dispatch
  (CPU, JIT, fused, Vulkan) once, fused elementwise groups compile to one AOT kernel per step, and
  compiled kernels are cached by source hash across runs. The per-node interpreter stays as the
  fallback for ops without codegen, as tinygrad keeps its eager path beside TinyJit.
- **Data-less inputs.** The executor zero-filled any input without data, which would hand a
  quantized-only weight a zero buffer; quant-backed tensors are now excluded (`848e0d98`).
- **AOT.** Module weights are baked in when requested (`9a88953b`); operand buffers fit the
  widest load (`1b453957`); a failed `realloc` no longer leaves a stale capacity (`bbe07a71`).
- **Lowering.** Scalar fill nodes no longer `memcpy` from a NULL shape (`974c22a0`).
- **Codegen backends.** GPU and LLVM backends tightened (`91c9c86b`). C-like renderers (Metal,
  Adreno, OpenCL) share `cstyle.c`; WGSL, PTX, SPIR-V and LLVM stay separate renderers, matching
  tinygrad's split.

### `autograd` (4k lines)

- A second, eager backward path and gradient checkpointing duplicated the graph-based autograd;
  both were removed (`7fe9c8ee`).
- Leaf gradients now accumulate across backward calls and backward consumes the graph
  (`d1101b8a`); semantics are documented in `docs/autograd.md` (`e2e9de18`).
- Gradients are rules in `pm_gradient` (89 ops); a fallback handles fused composite ops.

### `tensor` (11k lines)

- Ownership of shape inputs and tensor data made explicit, shape parameters `const`
  (`50122a5d`).
- Random tensors reserve their RNG stream when created, so values no longer depend on when the
  graph runs (`713398e8`).
- A tensor stored only in quantized form refuses non-matmul reads with a clear error
  (`848e0d98`).

### `backend` and `alloc` (8k lines)

- Dead allocators removed and the allocator and backend layers simplified (`7fe9c8ee`,
  `2b0b9c4d`).
- A hand-written packed SGEMM (about 460 lines with an autotuner) was slower than the system
  BLAS; anything above 64^3 flops now routes to BLAS (`ca4d1e6f`).
- BLAS defaults to half the online CPUs, measured fastest on hybrid P/E-core parts under load
  (`c5796828`).
- macOS runs exposed three bugs the Linux suite could not reach. Buffer-cache memory was freed
  by the device allocator instead of the cache, and Metal tensors took a GPU allocation path
  though the CPU executor writes them; both now use plain host memory (`21fec58e`). Writers,
  optimizers and metrics accepted only `DEVICE_CPU`, so Metal tensors (host memory on Apple
  silicon) were rejected or skipped; `device_is_host` is now the single test (`52e7e71f`). The
  Metal dynamic-kernel cache released a freshly compiled pipeline it did not own, found with
  `NSZombieEnabled` (`eb19afee`).

### `core`: GGUF, ONNX, training loop, metrics (22k lines)

- GGUF scalar metadata is kept and exposed through `gguf_get_number` / `gguf_get_string`
  (`9c43a587`).
- `gguf_read_tensor` returns plain float32. `gguf_read_linear` is the single producer of
  matmul-layout weights with quantized blocks attached, so a raw `[out, in]` tensor can no longer
  be misread by a quantized kernel (`2b22bdc5`).
- Q4_K weights stay quantized: a dedicated kernel serves up to 12 rows and threaded
  dequantization plus BLAS serves longer prompts (`848e0d98`, `87811988`, `2902890e`). TinyLlama
  peak memory fell from 4.65 GB to about 2 GB and decode roughly doubled.
- Per-step training metrics are only collected when the visualizer is on (`0b78289d`).

### `nn`: layers, LLaMA, tokenizer (18k lines)

- Layer code cleaned up (`db4f0d4e`).
- The LLaMA config is read from GGUF metadata and mis-shaped weights fail the load
  (`c5990f94`).
- The SentencePiece tokenizer was rewritten and ranks merges by the GGUF merge list
  (`40ecb35e`, `0d02be51`); it matches the reference `sentencepiece` token for token on 7,903
  lines.

### `optim` (0.1k lines plus fused kernels)

- Optimizer step kernels shared instead of duplicated per optimizer (`afc615c4`).

### `distributed` (6k lines)

- Pipeline-parallel backward counted gradients twice (`79f58a6d`).
- InfiniBand transport setup called `dlclose(NULL)` on mock-mode error paths; setup now unwinds
  through one path (`9fd65c16`).

### `datasets`, `torch`, `symbolic`, `zoo` (16k lines)

- Cleaned up without behaviour change (`9c4ae09e`, `30e24e33`); the analyzer's reports in these
  directories were all traced to invariants.

### Bindings, examples, docs, build

- Python bindings synced with the C API (`c76feb5e`). They declared the distributed API
  unconditionally, so `import cml` failed against a library built with
  `ENABLE_DISTRIBUTED=OFF`; the declarations now follow the build option and
  `cml.distributed.is_available()` reports it.
- Examples updated (`e067b478`); stale and orphan docblocks repaired (`ca5faa6e`); Sequential
  docs fixed (`c324767c`).
- Public headers may not define feature-test macros; `scripts/check_sovereign.sh` fails the
  build if one does (`f2bbb1a5`, which fixed the macOS build).

## Known limitations

- **GPU backends other than Metal are validated through codegen, mocks and interpreters.**
  CUDA, ROCm and WebGPU kernels are checked by codegen tests, mock drivers and the PTX
  interpreter; this review ran no kernel on those GPUs.
- **HEVC intra-frame decoding is not implemented.** `cml_hevc_decode_iframe` parses the NAL and
  fails with `CM_NOT_IMPLEMENTED` instead of returning unvalidated pixels; it stays that way until
  conformance streams are available.
- **Graph memory is bounded only when callers free results** they no longer need
  (`tensor_free`), or reset the graph between independent workloads.
- **Exp-based lowerings can produce NaN gradients** at saturation; they are guarded by
  `lower_guard_no_grad` so lowering is skipped when a gradient is required.
