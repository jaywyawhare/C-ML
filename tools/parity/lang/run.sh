#!/usr/bin/env bash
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
