#!/usr/bin/env bash
# Run every zoo parity suite (tools/parity/*/run.sh) against its Python reference; fails if any
# suite fails. Environment: CML_PARITY_PYTHON, CML_BUILD_DIR, CML_PARITY_DIR, CML_BUILD_LOCK.
set -uo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
rc=0
for suite in "$DIR"/*/run.sh; do
    echo "== $(basename "$(dirname "$suite")")"
    "$suite" || rc=1
done
exit $rc
