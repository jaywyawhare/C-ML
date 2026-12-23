#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath .githooks
chmod +x .githooks/* scripts/format.sh scripts/strict-build.sh 2>/dev/null || true
echo "hooks: core.hooksPath -> .githooks (pre-commit clang-format gate active)"
