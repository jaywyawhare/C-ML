<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/cml-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/cml-banner-light.svg">
    <img alt="C-ML: machine learning in pure C" src="docs/cml-banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/jaywyawhare/C-ML/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/jaywyawhare/C-ML/ci.yml?branch=master&label=CI&style=flat&labelColor=201C19"></a>
  <a href="https://github.com/jaywyawhare/C-ML/actions/workflows/nightly.yml"><img alt="nightly" src="https://img.shields.io/github/actions/workflow/status/jaywyawhare/C-ML/nightly.yml?branch=master&label=nightly&style=flat&labelColor=201C19"></a>
  <a href="https://github.com/jaywyawhare/C-ML/actions/workflows/wheels.yml"><img alt="wheels" src="https://img.shields.io/github/actions/workflow/status/jaywyawhare/C-ML/wheels.yml?branch=master&label=wheels&style=flat&labelColor=201C19"></a>
  <a href="https://github.com/jaywyawhare/C-ML/actions/workflows/deploy-website.yml"><img alt="website" src="https://img.shields.io/github/actions/workflow/status/jaywyawhare/C-ML/deploy-website.yml?branch=master&label=website&style=flat&labelColor=201C19"></a>
</p>

<p align="center">
  <a href="https://github.com/jaywyawhare/C-ML/releases"><img alt="Release" src="https://img.shields.io/github/v/release/jaywyawhare/C-ML?include_prereleases&label=release&color=BB5015&style=flat&labelColor=201C19"></a>
  <img alt="C11" src="https://img.shields.io/badge/C-11-BB5015?style=flat&labelColor=201C19">
  <a href="python/README.md"><img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-BB5015?style=flat&labelColor=201C19"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platform-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-BB5015?style=flat&labelColor=201C19">
  <img alt="Zero dependencies" src="https://img.shields.io/badge/dependencies-zero-BB5015?style=flat&labelColor=201C19">
  <a href="LICENSE.md"><img alt="License" src="https://img.shields.io/badge/license-DBaJ--NC--CFL-BB5015?style=flat&labelColor=201C19"></a>
  <a href="https://github.com/jaywyawhare/C-ML/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/jaywyawhare/C-ML?color=BB5015&style=flat&labelColor=201C19"></a>
  <a href="https://github.com/jaywyawhare/C-ML/commits/master"><img alt="Last commit" src="https://img.shields.io/github/last-commit/jaywyawhare/C-ML/master?color=BB5015&style=flat&labelColor=201C19"></a>
</p>

<p align="center">
  <a href="https://jaywyawhare.github.io/C-ML/"><b>Website</b></a> ·
  <a href="docs/getting_started.md"><b>Getting started</b></a> ·
  <a href="docs/api_reference.md"><b>API reference</b></a> ·
  <a href="python/README.md"><b>Python</b></a> ·
  <a href="examples/README.md"><b>Examples</b></a> ·
  <a href="https://github.com/jaywyawhare/C-ML/releases"><b>Releases</b></a>
</p>

C-ML is a machine learning library written from scratch in C11. It has tensors,
autograd, the usual layers and optimizers, and a compiler that fuses ops and
generates CPU and GPU kernels. It can train small models, run LLaMA from a GGUF
file, and read ONNX and SafeTensors. Nothing beyond a C compiler and CMake is
required. LLVM and BLAS are used if they are installed.

## Quick start

```bash
git clone https://github.com/jaywyawhare/C-ML.git
cd C-ML && mkdir -p build && cd build
cmake -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON .. && make -j$(nproc)
./bin/hello_cml
```

Fit `y = 2x + 1` with one linear layer:

```c
#include "cml.h"
#include <stdio.h>

int main(void) {
    cml_init();

    float xs[8], ys[8];
    for (int i = 0; i < 8; i++) {
        xs[i] = i / 7.0f;
        ys[i] = 2.0f * xs[i] + 1.0f;
    }
    Tensor* x = cml_tensor_2d(xs, 8, 1);
    Tensor* y = cml_tensor_2d(ys, 8, 1);

    Module* model = (Module*)cml_nn_linear(1, 1, DTYPE_FLOAT32, DEVICE_CPU, true);
    Optimizer* opt = cml_optim_sgd_for_model(model, 0.1f, 0.0f, 0.0f);

    for (int step = 1; step <= 200; step++) {
        cml_optim_zero_grad(opt);
        Tensor* loss = cml_nn_mse_loss(cml_nn_module_forward(model, x), y);
        cml_backward(loss, NULL, false, false);
        cml_optim_step(opt);
        if (step % 50 == 0)
            printf("step %d  loss %.5f\n", step, tensor_get_float(loss, 0));
        tensor_free(loss);
    }

    cml_cleanup();
    return 0;
}
```

There are more programs like this in [examples](examples/README.md), from XOR up to a
transformer encoder.

### Python

```bash
cd python && pip install cffi && python3 cml/build_cffi.py && pip install -e .
python3 -c "import cml; cml.init(); print('ok'); cml.cleanup()"
```

Run this after the C build above. The API follows PyTorch, see the
[Python README](python/README.md).

## Features

| Area | What's there |
|:--|:--|
| **Layers** | Linear, Conv1d/2d/3d, ConvTranspose, RNN, LSTM, GRU, Transformer, BatchNorm, LayerNorm, RMSNorm, pooling, Dropout, PixelShuffle |
| **Training** | 11 optimizers, 14 losses, 8 LR schedulers, gradient checkpointing, DDP, pipeline and tensor parallelism |
| **LLMs** | LLaMA, LoRA and QLoRA, flash attention, GQA, ALiBi, RoPE scaling, paged and sliding-window KV cache, MoE, speculative decoding, batching server |
| **Compiler** | Lazy IR, op fusion, codegen to C, PTX, SPIR-V, WGSL and MSL, AOT and JIT, kernel cache |
| **Runtime** | LLVM JIT with an interpreter fallback, f32, f64, f16, bf16 and int dtypes, TLSF allocator, thread pool |
| **Model I/O** | GGUF, SafeTensors, ONNX, PyTorch checkpoints, int8, int4 and NF4 quantization |

## Backend status

CI has no GPUs. It tests the GPU code against a CPU reference backend, mocks and
emulators, so only the backends marked hardware-tested have run on a real device.
Status as of December 2026:

| Backend | Status | Notes |
|:--|:--|:--|
| CPU (SIMD, BLAS, LLVM JIT) | **Stable** | Default. The full test suite runs here |
| HCQ queues and signals | **Stable** | Shared dispatch path, tested on the CPU reference |
| Metal | **Hardware-tested** | Test suite passes on Apple silicon |
| WebGPU (wgpu-native) | **Hardware-tested** | Matches the CPU on an Intel Iris Xe. Graphs containing an op without a WGSL kernel are rejected |
| CUDA, ROCm, OpenCL, Vulkan | **Build-verified** | Compiles, and fails cleanly when there is no device. Not yet run on a GPU |
| NV and AMD kernel drivers | **Experimental** | Mock tests only |
| Multi-GPU | **Simulated** | Device simulator only |
| Adreno, Hexagon, Thunder, USB | **Placeholder** | Stubs or generic kernels, don't use them |

## Architecture

```mermaid
---
config:
  flowchart:
    wrappingWidth: 640
    nodeSpacing: 24
    rankSpacing: 28
---
flowchart TB
    user["<b>Your code</b><br/>C or Python"]
    api["<b>Public API</b><br/>layers · optimizers · losses · LLM ops · serving"]
    autograd["<b>Autograd</b><br/>dynamic graphs · checkpointing · distributed"]
    ops["<b>Tensor ops</b><br/>broadcasting · SIMD · BLAS"]
    subgraph compiler["Compiler"]
        direction LR
        ir["IR"] --> sched["schedule"] --> lin["linearize"] --> cg["codegen<br/>C · PTX · SPIR-V · WGSL · MSL"] --> cache["kernel cache"]
    end
    drivers["<b>Runtime & drivers</b><br/>LLVM JIT · HCQ · NV (RM ioctl) · AM (KFD) · TLSF · pools"]
    hw["<b>Hardware</b><br/>CPU · CUDA · ROCm · Vulkan · Metal · WebGPU · OpenCL · Adreno · Hexagon"]

    user --> api --> autograd --> ops --> compiler --> drivers --> hw

    classDef layer fill:#F8F2E7,stroke:#201C19,stroke-width:1.5px,color:#201C19
    classDef step fill:#F8F2E7,stroke:#BB5015,stroke-width:1.5px,color:#201C19
    classDef edge fill:#201C19,stroke:#BB5015,stroke-width:1.5px,color:#F8F2E7
    class api,autograd,ops,drivers layer
    class ir,sched,lin,cg,cache step
    class user,hw edge
    style compiler fill:transparent,stroke:#BB5015,stroke-width:1.5px,stroke-dasharray:4 3,color:#BB5015
    linkStyle default stroke:#BB5015,stroke-width:1.5px
```

## Documentation

| Topic | Guides |
|:--|:--|
| **Start here** | [Getting started](docs/getting_started.md) · [API reference](docs/api_reference.md) · [Examples](docs/examples.md) · [Python bindings](docs/python_installation.md) |
| **Models** | [NN layers](docs/nn_layers.md) · [Advanced NN and LLMs](docs/advanced_nn.md) · [Speculative decoding](docs/speculative_decoding.md) · [BEAM search](docs/beam_search.md) |
| **Training** | [Training](docs/training.md) · [Autograd](docs/autograd.md) · [Datasets](docs/datasets.md) · [Distributed training](docs/distributed.md) |
| **Compiler** | [Compiler pipeline](docs/compiler_pipeline.md) · [IR graph management](docs/ir_graph_management.md) · [Graph mode](docs/graph_mode.md) · [Linearization](docs/linearization.md) · [Optimizations](docs/optimizations.md) |
| **Runtime** | [GPU backends](docs/gpu_backends.md) · [Memory management](docs/memory_management.md) · [Kernel Studio](docs/kernel_studio.md) ([quick reference](docs/kernel_studio_quickref.md)) |
| **Reference** | [Model I/O](docs/model_io.md) · [Benchmarks](docs/benchmarks.md) · [External dependencies](docs/EXTERNAL_DEPENDENCIES.md) · [Miscellaneous](docs/miscellaneous.md) · [All docs](docs/index.md) |

## License

[DBaJ-NC-CFL](LICENSE.md), the "Don't Be a Jerk" non-commercial license. Third-party notices are in [python/NOTICE](python/NOTICE).
