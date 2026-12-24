# Python Bindings

You need Python 3.8+, CMake 3.16+ and a C11 compiler. LLVM is optional and enables the JIT.

## Install

From the repo root:

```bash
pip install ./python
```

This builds the C library with CMake first if `build/lib/libcml.a` is missing. To work on
the bindings, build each part yourself:

```bash
mkdir -p build && cd build && cmake .. && make -j$(nproc)
cd ../python
pip install cffi
python3 cml/build_cffi.py
pip install -e ".[dev]"
```

Check that it works:

```bash
python3 -c "import cml; cml.init(); print(cml.randn([2, 2]).numpy()); cml.cleanup()"
```

The [Python README](https://github.com/jaywyawhare/C-ML/blob/master/python/README.md) shows
how to train a model.

## Platform notes

**Linux:** install the Python headers, `sudo apt install python3-dev` on Debian and Ubuntu.
On Arch they come with `python`.

**macOS:** if you use LLVM from Homebrew, point the build at it:

```bash
export LDFLAGS="-L$(brew --prefix llvm)/lib"
export CPPFLAGS="-I$(brew --prefix llvm)/include"
```

**Windows:** WSL2 is the easy route. CI also builds native wheels with MinGW.

## Troubleshooting

**`No module named 'cffi'`:** run `pip install cffi`.

**`CML bindings not found`:** run `python3 cml/build_cffi.py` in `python/`.

**Version mismatch, or a missing symbol after a pull:** the bindings and the library are out
of step. Rebuild both, from `python/`:

```bash
cmake --build ../build --target cml_static && python3 cml/build_cffi.py
```

**`externally-managed-environment`:** your system Python refuses installs. Use a virtual
environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

## Building a wheel

```bash
cd python
pip install build
python -m build
pip install dist/*.whl
```
