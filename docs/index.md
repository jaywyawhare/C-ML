<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="cml-banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="cml-banner-light.svg">
    <img alt="C-ML: machine learning in pure C" src="cml-banner-light.svg" width="100%">
  </picture>
</p>

# C-ML Documentation

**Version 0.0.3** | [GitHub](https://github.com/jaywyawhare/C-ML) | [Issues](https://github.com/jaywyawhare/C-ML/issues)


## Overview

C-ML is a production-ready machine learning library written in pure C, providing automatic differentiation, neural network layers, optimizers, and training utilities. This documentation covers all aspects of the library from basic usage to advanced features.

## Quick Navigation

### Getting Started

- **[Getting Started](getting_started.md)** - Quick start guide and installation

### Core Documentation

- **[API Reference](api_reference.md)** - Complete API documentation with examples
- **[Autograd](autograd.md)** - Automatic differentiation system
- **[Neural Network Layers](nn_layers.md)** - All 28 layers: linear, conv, recurrent, normalization, pooling, activations, utility
- **[Training](training.md)** - Training API and best practices
- **[Graph Mode](graph_mode.md)** - Lazy execution and optimization

### Advanced Features

- **[Advanced NN & LLM](advanced_nn.md)** - LoRA, QLoRA, Flash Attention, ALiBi, RoPE scaling, KV cache windows, Paged Attention, LLaMA, logits processors, Serving, Speculative Decoding
- **[Compiler Pipeline](compiler_pipeline.md)** - IR scheduling, linearization, code generation, AOT, Z3 verification
- **[GPU Backends](gpu_backends.md)** - CUDA, ROCm, Vulkan, WebGPU, Metal, OpenCL, Adreno, Hexagon
- **[Distributed Training](distributed.md)** - DDP, Pipeline Parallel, Tensor Parallel, ring attention, collective ops
- **[Model I/O](model_io.md)** - GGUF, SafeTensors, ONNX, PyTorch .pth, quantization
- **[Memory Management](memory_management.md)** - size-class allocator, TLSF allocator, safe wrappers
- **[IR Graph Management](ir_graph_management.md)** - Graph lifecycle, capture, versioning, and debugging hooks

### Reference

- **[Datasets](datasets.md)** - Built-in datasets and data loading
- **[Optimizations](optimizations.md)** - IR optimizations and SIMD
- **[Linearization](linearization.md)** - IR linearization details
- **[BEAM Search](beam_search.md)** - Opt-in OpenCL GEMM auto-tuning
- **[Speculative Decoding](speculative_decoding.md)** - Draft-verify generation
- **[Kernel Studio](kernel_studio.md)** - Visualization and debugging
- **[Kernel Studio Quick Reference](kernel_studio_quickref.md)** - Shortcuts and UI map
- **[Architecture Review](architecture_review.md)** - Subsystem audit, fixes, verification and known limitations
- **[Environment Variables](env_vars.md)** - Runtime flags: DEBUG, NOOPT, BEAM, WINO, JIT, and more
- **[Benchmarks](benchmarks.md)** - Performance benchmarks
- **[Examples](examples.md)** - `examples/` walkthrough and patterns
- **[Python Bindings](python_installation.md)** - CFFI install, NumPy, packaging
- **[Miscellaneous](miscellaneous.md)** - Sparse tensors, SIMD, Winograd, augmentation, symbolic, CMake integration
- **[External Dependencies](EXTERNAL_DEPENDENCIES.md)** - Build dependencies
- **[License](../LICENSE.md)** - DBaJ-NC-CFL, non-commercial

## Quick Start

### Installation

```bash
git clone https://github.com/jaywyawhare/C-ML.git
cd C-ML
make clean && make
```

### Basic Usage

```c
#include "cml.h"

int main() {
    cml_init();
    cml_seed(42);

    DeviceType device = cml_get_default_device();
    DType dtype = cml_get_default_dtype();

    Sequential* model = cml_nn_sequential();
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(2, 16, dtype, device, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(16, 1, dtype, device, true));

    Optimizer* optimizer = cml_optim_adam_for_model((Module*)model,
        0.001f, 0.0f, 0.9f, 0.999f, 1e-8f);

    Dataset* dataset = dataset_xor();
    Tensor* inputs = dataset->X;
    Tensor* targets = dataset->y;

    cml_nn_module_set_training((Module*)model, true);
    for (int epoch = 0; epoch < 100; epoch++) {
        cml_optim_zero_grad(optimizer);
        Tensor* outputs = cml_nn_module_forward((Module*)model, inputs);
        Tensor* loss = cml_nn_mse_loss(outputs, targets);
        cml_backward(loss, NULL, false, false);
        cml_optim_step(optimizer);

        tensor_free(loss);
        tensor_free(outputs);
    }

    optimizer_free(optimizer);
    module_free((Module*)model);
    dataset_free(dataset);
    cml_cleanup();
    return 0;
}
```

## Optimization Stack

```
User Code  (C or Python API)
     |
     v
IR Graph   pattern matching, DCE, operator fusion, constant folding, Z3 verification
     |
     v
Compiler   schedule -> linearize -> fused codegen -> kernel cache
           backends: C / PTX / SPIR-V / WGSL / MSL
           modes: AOT, LLVM JIT, TinyJIT replay
     |
     v
Runtime    SIMD (SSE/AVX/AVX-512/NEON), BLAS, threading, memory pools
     |
     v
Hardware   CPU, CUDA, ROCm, Vulkan, WebGPU, Metal, OpenCL, Adreno, Hexagon
```

## Examples

See the `examples/` directory for 29 complete working examples:

### Tutorials
- `hello_cml.c` - First program
- `simple_xor.c` - XOR classification
- `tensor_ops.c` - Tensor operations
- `linear_regression.c` - Linear regression
- `logistic_regression.c` - Logistic regression
- `mlp_classifier.c` - MLP classifier
- `autoencoder.c` - Autoencoder
- `conv_net.c` - Convolutional network
- `rnn_sequence.c` - RNN sequence modeling
- `lstm_timeseries.c` - LSTM time series
- `gru_classifier.c` - GRU classifier
- `embedding.c` - Embedding layers
- `gan.c` - Generative adversarial network
- `multi_task.c` - Multi-task learning
- `transformer.c` - Transformer model
- `lr_scheduler.c` - Learning rate scheduling
- `activations.c` - All activation functions

### Demos
- `autograd_example.c` - Gradient computation
- `auto_capture_example.c` - Graph capture
- `comprehensive_fusion_example.c` - Kernel fusion
- `dead_code_example.c` - Dead code elimination
- `early_stopping_lr_scheduler.c` - Early stopping
- `export_graph.c` - IR graph export
- `mnist_example.c` - MNIST digit recognition
- `print_kernels.c` - Kernel visualization
- `training_loop_example.c` - Full training pipeline
- `llama_inference.c` - LLaMA model inference

### Benchmarks
- `bench_forward.c` - Forward pass benchmarks
- `bench_gemm.c` - Matrix multiply benchmarks

## Platform Support

| Platform                    | Status          | Device Support  |
| --------------------------- | --------------- | --------------- |
| Linux (x86_64)              | Fully Supported | CPU, CUDA, ROCm |
| macOS (Intel/Apple Silicon) | Fully Supported | CPU, Metal      |
| Windows (MSVC/MinGW)        | Supported       | CPU             |

## Performance Tips

1. **Use appropriate data types**: Prefer `DTYPE_FLOAT32` unless precision requires `DTYPE_FLOAT64`
1. **Batch operations**: Process data in batches for better performance
1. **Memory management**: Use `CleanupContext` for automatic resource management
1. **Device selection**: Use GPU when available for large computations
1. **Graph mode**: Use lazy execution for inference workloads

## Error Handling

```c
Tensor* t = tensor_empty(shape, ndim, NULL);
if (!t && CML_HAS_ERRORS()) {
    const char* msg = CML_LAST_ERROR();
    int code = CML_LAST_ERROR_CODE();
    error_stack_print_all();
}

// Or use checked constructors
Tensor* t = CML_CHECK(tensor_empty(shape, ndim, NULL), "Failed to create tensor");
```

## Contributing

We welcome contributions! Please see the main [README](https://github.com/jaywyawhare/C-ML#readme) for contributing guidelines.

## License

[DBaJ-NC-CFL](../LICENSE.md), the "Don't Be a Jerk" non-commercial license.


**Need help?** Open an [issue](https://github.com/jaywyawhare/C-ML/issues) or check the [API Reference](api_reference.md).
