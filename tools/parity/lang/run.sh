#!/usr/bin/env bash
# Language zoo parity vs HF transformers (GPT-2, BERT, T5, Whisper, CLIP): builds the parity_lang
# driver and runs parity_lang.py. Needs a Python with torch + transformers + safetensors
# (CML_PARITY_PYTHON). Usage: tools/parity/lang/run.sh [model ...]   (default: every model)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BUILD=${CML_BUILD_DIR:-$ROOT/build}
PY=${CML_PARITY_PYTHON:-$HOME/.cache/cmlrev/venv/bin/python}
WORK=${CML_PARITY_DIR:-$HOME/.cache/cmlrev/parity}/lang
mkdir -p "$WORK"
if [ -n "${CML_BUILD_LOCK:-}" ]; then
    flock "$CML_BUILD_LOCK" cmake --build "$BUILD" -j3 --target parity_lang >"$WORK/build.log" 2>&1
else
    cmake --build "$BUILD" -j3 --target parity_lang >"$WORK/build.log" 2>&1
fi
exec "$PY" "$ROOT/tools/parity/lang/parity_lang.py" --binary "$BUILD/bin/parity_lang" \
    --workdir "$WORK" "$@"
