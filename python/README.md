# C-ML for Python

CFFI bindings for C-ML with an API close to PyTorch.

## Install

You need Python 3.8+, CMake and a C compiler. LLVM is optional and enables the JIT.
From the repo root:

```bash
mkdir -p build && cd build && cmake .. && make -j$(nproc)
cd ../python && pip install cffi && python3 cml/build_cffi.py && pip install -e .
python3 -c "import cml; cml.init(); print('ok'); cml.cleanup()"
```

[INSTALLATION.md](INSTALLATION.md) has platform notes.

## Training a model

```python
import numpy as np
import cml
import cml.nn as nn
import cml.optim as optim

cml.init()
cml.seed(42)

model = nn.Sequential()
model.add(nn.Linear(20, 32))
model.add(nn.ReLU())
model.add(nn.Linear(32, 3))

optimizer = optim.Adam(model, lr=0.01)

X = cml.randn([16, 20])
y = cml.Tensor.from_numpy(np.arange(16, dtype=np.int32) % 3)

model.set_training(True)
for epoch in range(10):
    optimizer.zero_grad()
    loss = cml.cross_entropy_loss(model(X), y)
    loss.backward()
    optimizer.step()

cml.cleanup()
```

`cross_entropy_loss` takes raw logits and a 1-D tensor of class indices. One-hot targets
raise a `RuntimeError`.

## Modules

| Module | Contents |
|--------|----------|
| `cml` | Tensors, autograd, devices, all losses, and the common layers and optimizers |
| `cml.nn` | All layers |
| `cml.optim` | Optimizers and LR schedulers |
| `cml.losses` | Losses |
| `cml.data` | `Dataset`, `DataLoader`, `train_test_split` |
| `cml.functional` | `EarlyStopping`, `MetricsTracker`, `TrainingContext` |
| `cml.distributed` | Multi-process training. Needs a build with `ENABLE_DISTRIBUTED` |

## Tensors

```python
x = cml.randn([10, 20])         # also zeros, arange, eye
x = cml.Tensor.from_numpy(arr)  # float32 numpy array

z = x + x                       # + - * / @ ** // %
z = x.relu()                    # sigmoid, tanh, softmax, exp, log, sqrt, clamp
z = x.sum(dim=0)                # mean, max, min, var, std, argmax
z = x.reshape([20, 10])         # transpose, squeeze, unsqueeze, flip

arr = z.numpy()                 # np.array(z) works too
```

After `loss.backward()`, gradients are in `param.grad`. Use `with cml.no_grad():` for
inference.

## Layers, optimizers and schedulers

- **Layers:** `Linear`, `Embedding`, `Conv1d/2d/3d`, `ConvTranspose1d`, `RNN`, `LSTM`,
  `GRU`, `MultiHeadAttention`, `TransformerEncoder`, batch, layer, group and instance norm,
  max and average pooling, `Dropout`, `Flatten`, `Upsample`, `PixelShuffle`
- **Optimizers:** `SGD`, `Adam`, `AdamW`, `RMSprop`, `AdaGrad`, `Adadelta`, `NAdam`,
  `Adamax`, `LAMB`, `LARS`, `Muon`
- **Schedulers:** `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`,
  `OneCycleLR`, `PolynomialLR`, `ReduceOnPlateau`, `WarmupLR`

## Devices

```python
if cml.is_device_available(cml.DEVICE_CUDA):
    cml.set_device(cml.DEVICE_CUDA)
```

The constants are `DEVICE_CPU`, `DEVICE_CUDA`, `DEVICE_METAL` and `DEVICE_ROCM`. Check the
[backend status](../README.md#backend-status) before relying on a GPU.

## Troubleshooting

- **`ImportError: CML bindings not found`**: run `python3 cml/build_cffi.py` in `python/`.
- **Version mismatch**: rebuild both parts, from `python/`:
  `cmake --build ../build --target cml_static && python3 cml/build_cffi.py`

More programs are in [python/examples](examples).

## License

[DBaJ-NC-CFL](../LICENSE.md)
