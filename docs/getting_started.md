# Getting Started with C-ML

How to build C-ML, link against it and train a first model.

## Prerequisites

- A C11 compiler (GCC, Clang or MinGW)
- CMake 3.16+
- Optional: OpenBLAS or MKL for faster matmul
- Optional: LLVM for the JIT

## Building

```bash
git clone https://github.com/jaywyawhare/C-ML.git
cd C-ML
mkdir -p build && cd build
cmake -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON ..
make -j$(nproc)
```

The library is in `build/lib/` (`libcml.a` and `libcml.so`). Examples and tests are in
`build/bin/`. Run the tests with `ctest` from `build/`.

## Your First Program

Create a file called `hello.c`:

```c
#include "cml.h"
#include <stdio.h>

int main(void) {
    cml_init();

    Sequential* model = cml_nn_sequential();
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(10, 5, DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(5, 2, DTYPE_FLOAT32, DEVICE_CPU, true));

    cml_summary((Module*)model);

    float input_data[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int shape[] = {1, 10};
    Tensor* input = cml_tensor(input_data, shape, 2, NULL);
    Tensor* output = cml_nn_sequential_forward(model, input);

    // Ops are lazy, this runs the graph
    tensor_ensure_executed(output);
    printf("Output: [%.4f, %.4f]\n",
           tensor_get_float(output, 0),
           tensor_get_float(output, 1));

    cml_cleanup();
    return 0;
}
```

Compile and run:

```bash
gcc -std=c11 -O2 hello.c -I./include -L./build/lib -lcml -lm -o hello
LD_LIBRARY_PATH=./build/lib ./hello
```

## Training a Model

This example trains a 3-class MLP classifier on the Iris dataset, which is downloaded on first use:

```c
#include "cml.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    cml_init();

    Dataset* ds = cml_dataset_load("iris");
    dataset_normalize(ds, "minmax");
    Dataset *train, *test;
    dataset_split(ds, 0.8f, &train, &test);

    int nc = ds->num_classes;  // 3

    // One-hot targets for the BCE loss
    int n_train = train->num_samples;
    float* train_y = (float*)tensor_data_ptr(train->y);
    float* onehot = calloc(n_train * nc, sizeof(float));
    for (int i = 0; i < n_train; i++) {
        int cls = (int)train_y[i];
        if (cls >= 0 && cls < nc)
            onehot[i * nc + cls] = 1.0f;
    }
    int y_shape[] = {n_train, nc};
    Tensor* y_oh = cml_tensor(onehot, y_shape, 2, NULL);

    Sequential* model = cml_nn_sequential();
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(train->input_size, 16,
                          DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(16, 8, DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_relu(false));
    cml_nn_sequential_add(model, (Module*)cml_nn_linear(8, nc, DTYPE_FLOAT32, DEVICE_CPU, true));
    cml_nn_sequential_add(model, (Module*)cml_nn_sigmoid());

    Optimizer* opt = cml_optim_adam_for_model((Module*)model, 0.01f, 0.0f, 0.9f, 0.999f, 1e-8f);

    for (int epoch = 1; epoch <= 100; epoch++) {
        Tensor* pred = cml_nn_sequential_forward(model, train->X);
        Tensor* loss = cml_nn_bce_loss(pred, y_oh);

        cml_optim_zero_grad(opt);
        cml_backward(loss, NULL, false, false);
        cml_optim_step(opt);

        if (epoch % 20 == 0)
            printf("Epoch %3d  Loss: %.6f\n", epoch, tensor_get_float(loss, 0));
    }

    Tensor* test_pred = cml_nn_sequential_forward(model, test->X);
    tensor_ensure_executed(test_pred);
    float* test_y = (float*)tensor_data_ptr(test->y);
    int correct = 0;
    for (int i = 0; i < test->num_samples; i++) {
        float best = -1e9f;
        int pred_cls = 0;
        for (int c = 0; c < nc; c++) {
            float v = tensor_get_float(test_pred, i * nc + c);
            if (v > best) { best = v; pred_cls = c; }
        }
        correct += (pred_cls == (int)test_y[i]);
    }
    printf("Test accuracy: %d/%d (%.1f%%)\n",
           correct, test->num_samples,
           correct / (float)test->num_samples * 100);

    free(onehot);
    cml_cleanup();
    return 0;
}
```

## Running Examples

```bash
./build/bin/tensor_ops
./build/bin/mlp_classifier
```

[Examples](examples.md) lists them all.

## Python Bindings

```bash
pip install ./python
python3 -c "import cml; cml.init(); print('ok'); cml.cleanup()"
```

See [Python Bindings](python_installation.md) for details.

## Next Steps

- [API Reference](api_reference.md)
- [Neural Network Layers](nn_layers.md)
- [Training](training.md)
- [Datasets](datasets.md)
