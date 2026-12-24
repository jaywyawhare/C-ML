<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="cml-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="cml-banner-light.svg">
    <img alt="C-ML: machine learning in pure C" src="cml-banner-light.svg" width="100%">
  </picture>
</p>

# C-ML Documentation

Version 0.0.3. [GitHub](https://github.com/jaywyawhare/C-ML), [issues](https://github.com/jaywyawhare/C-ML/issues)

C-ML is a machine learning library written in C11, with tensors, autograd, neural network
layers, optimizers and a compiler for CPU and GPU kernels. New here? Start with
[Getting Started](getting_started.md).

## Basics

- [Getting Started](getting_started.md): build, link and write a first program
- [Examples](examples.md): what each example program does
- [Python Bindings](python_installation.md): install and troubleshooting
- [API Reference](api_reference.md): the C API

## Building and training models

- [Neural Network Layers](nn_layers.md): every layer with its parameters and weight shapes
- [Training](training.md): optimizers, schedulers, losses and metrics
- [Autograd](autograd.md): gradients and the backward pass
- [Datasets](datasets.md): built-in datasets and CSV loading
- [Model I/O](model_io.md): GGUF, SafeTensors, ONNX, PyTorch checkpoints, quantization
- [Advanced NN and LLMs](advanced_nn.md): LoRA, attention variants, KV cache, LLaMA, serving
- [Speculative Decoding](speculative_decoding.md): draft and verify generation
- [Distributed Training](distributed.md): DDP, pipeline and tensor parallelism

## How it works

- [Graph Mode](graph_mode.md): lazy execution and capturing a graph yourself
- [IR Graph Management](ir_graph_management.md): when to reset the graph and what survives it
- [Compiler Pipeline](compiler_pipeline.md): from IR graph to native code
- [Optimizations](optimizations.md): what makes it fast, and how to measure it
- [Linearization](linearization.md): flat instruction programs for kernel analysis
- [GPU Backends](gpu_backends.md): CUDA, ROCm, Vulkan, WebGPU, Metal, OpenCL, Hexagon
- [BEAM Search](beam_search.md): OpenCL matmul tuning
- [Memory Management](memory_management.md): allocators and tensor ownership

## Reference

- [Kernel Studio](kernel_studio.md) and its [quick reference](kernel_studio_quickref.md): the `VIZ=1` dashboard
- [Environment Variables](env_vars.md): runtime flags
- [Benchmarks](benchmarks.md): timings against numpy, PyTorch and tinygrad
- [Architecture Review](architecture_review.md): December 2026 audit and known limitations
- [Miscellaneous](miscellaneous.md): sparse tensors, augmentation, symbolic shapes, disk tensors, linking from CMake
- [External Dependencies](EXTERNAL_DEPENDENCIES.md): what is required and what is optional

## Platforms

| Platform | Backends |
|----------|----------|
| Linux x86_64 | CPU, plus the GPU backends |
| macOS, Apple silicon and Intel | CPU, Metal |
| Windows, MinGW | CPU |

Most GPU backends have not been run on real hardware yet. The
[backend status table](https://github.com/jaywyawhare/C-ML#backend-status) says which have.

## License

[DBaJ-NC-CFL](../LICENSE.md), the "Don't Be a Jerk" non-commercial license.
