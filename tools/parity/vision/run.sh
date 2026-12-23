#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
BUILD=${CML_BUILD_DIR:-$ROOT/build}
PY=${CML_PARITY_PYTHON:-$HOME/.cache/cmlrev/venv/bin/python}
WORK=${CML_PARITY_DIR:-$HOME/.cache/cmlrev/parity}/vision
mkdir -p "$WORK"
if [ -n "${CML_BUILD_LOCK:-}" ]; then
    flock "$CML_BUILD_LOCK" cmake --build "$BUILD" -j3 --target cml_shared >"$WORK/build.log" 2>&1
else
    cmake --build "$BUILD" -j3 --target cml_shared >"$WORK/build.log" 2>&1
fi
${CC:-cc} -O2 -std=gnu11 -D_GNU_SOURCE -Wall -Wextra -Werror -ffp-contract=off -I"$ROOT/include" \
    "$ROOT/tools/parity/vision/parity_vision.c" -L"$BUILD/lib" -lcml -Wl,-rpath,"$BUILD/lib" -lm \
    -o "$WORK/parity_vision"
exec "$PY" "$ROOT/tools/parity/vision/parity_vision.py" "$WORK/parity_vision" "$WORK" "$@"
