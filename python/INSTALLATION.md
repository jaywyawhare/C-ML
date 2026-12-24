# Installation

You need Python 3.8+, CMake 3.16+ and a C11 compiler. LLVM is optional and enables the JIT.
From the repo root:

```bash
mkdir -p build && cd build && cmake .. && make -j$(nproc)
cd ../python
pip install cffi
python3 cml/build_cffi.py
pip install -e .
python3 -c "import cml; cml.init(); print('ok'); cml.cleanup()"
```

## Platform notes

**Linux:** `sudo apt install python3-dev` on Debian and Ubuntu, `sudo pacman -S python` on Arch.

**macOS:** if you use LLVM from Homebrew, run `export LDFLAGS="-L$(brew --prefix llvm)/lib"` first.

**Windows:** use WSL2. CI also builds native wheels with MinGW.

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

Troubleshooting is in [docs/python_installation.md](../docs/python_installation.md).
