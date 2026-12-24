# Examples

Build from the repo root:

```bash
mkdir -p build && cd build
cmake -DBUILD_EXAMPLES=ON .. && make -j$(nproc)
./bin/hello_cml
```

Every C example ends up in `build/bin/` under the name of its source file. Airline and
Digits are built in. The other datasets are downloaded on the first run.

## Tutorials

Start with `hello_cml`, `tensor_ops` and `simple_xor`. The rest can be read in any order.

| Program | What it does | Data |
|---------|--------------|------|
| `hello_cml` | One forward pass through a linear layer | none |
| `tensor_ops` | Creating tensors, arithmetic, reductions, reshaping | none |
| `simple_xor` | Smallest full training loop | XOR |
| `linear_regression` | Regression with SGD, plus dataset loading, normalizing and splitting | Boston Housing |
| `logistic_regression` | Binary classification | Breast Cancer |
| `mlp_classifier` | Multi-class MLP | Iris |
| `autoencoder` | Encoder and decoder around a bottleneck | Digits 8x8 |
| `conv_net` | Digit classifier. Despite the name it is an MLP on raw pixels | Digits 8x8 |
| `rnn_sequence` | Time series with an RNN cell | Airline |
| `lstm_timeseries` | Same task with an LSTM cell | Airline |
| `gru_classifier` | Classification with a GRU cell, reading features as a sequence | Iris |
| `embedding` | Embedding lookup | none |
| `transformer` | Multi-head attention and an encoder layer | synthetic |
| `gan` | Generator and discriminator trained together | Digits 8x8 |
| `multi_task` | Shared layers with two output heads | Wine |
| `lr_scheduler` | Step, exponential, cosine and plateau schedules compared | Boston Housing |
| `activations` | Prints 10 activations, then trains with 5 of them | Breast Cancer |
| `torch_c_example` | Linear regression through the torch-style C API | Boston Housing |

## Demos

| Program | What it does |
|---------|--------------|
| `autograd_example` | Computing gradients |
| `training_loop_example` | Training loop with metrics and early stopping |
| `early_stopping_lr_scheduler` | Early stopping with an LR schedule |
| `mnist_cnn` | CNN on MNIST, downloads the data itself |
| `mnist_example` | MNIST from local IDX files: `./bin/mnist_example <dir>` |
| `auto_capture_example` | Automatic graph capture |
| `comprehensive_fusion_example` | Op fusion |
| `dead_code_example` | Dead code elimination |
| `export_graph` | Writes the computation graph to a JSON file |
| `print_kernels` | Prints the execution plan of a matmul as pseudocode: `./bin/print_kernels <size>` |

## Models

These build a model from the zoo with random weights. They show the API, not useful
predictions.

`bert`, `clip`, `convnext`, `efficientnet`, `gpt2`, `inception`, `mask_rcnn`, `resnet`,
`retinanet`, `rnnt`, `stable_diffusion`, `t5`, `unet`, `unet3d`, `vit`, `whisper`, `yolov8`

To run a real LLaMA model, pass a GGUF file:

```bash
./bin/llama_inference model.gguf -p "Once upon a time" -n 128
```

## Experiment tracking

`experiment_demo`, `sweep_runner` and `hyperband_sweep` are C programs that log runs to
the tracker. `bayes_sweep.py`, `launch_demo.py` and `weave_demo.py` do the same from
Python. Run them from the repo root, then open the UI with `python3 viz/serve.py`.

## Benchmarks

`bench_forward` times forward passes, `bench_gemm` times matrix multiply, and
`mlperf_resnet50` is a ResNet-50 training run in the MLPerf style.
