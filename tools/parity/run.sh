#!/usr/bin/env bash
set -uo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
rc=0
for suite in "$DIR"/*/run.sh; do
    echo "== $(basename "$(dirname "$suite")")"
    "$suite" || rc=1
done
exit $rc
