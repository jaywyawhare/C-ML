#!/usr/bin/env bash
# Sovereign-stack guard: the core must stay dependency-free.
#
# tinygrad's identity is a self-contained stack -- no BLAS, no numpy, no Eigen.
# C-ML keeps the same invariant: everything under src/ computes correctly with
# only libc/libm/pthread/dl. Third-party math/runtime libraries are allowed ONLY
# inside explicitly backend-gated files (GPU drivers, the LLVM JIT), never in the
# portable path, so the library never silently grows a hard dependency an agent
# pulled in to make one kernel fast. Forbidden includes fail the commit; the
# per-subsystem line counts are a report (tracked, not capped).
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"

# Third-party headers that must never appear in the portable path. A new fast
# kernel reaches for one of these instead of generating code; that is the exact
# dependency creep this guard exists to stop.
forbidden='cblas\.h|mkl\.h|mkl_|openblas|Eigen/|eigen3|gsl/|<thrust/|cudnn\.h|cublas|cutlass|nccl\.h|onednn|dnnl\.h|<mpi\.h>'

# Files permitted their backend's own dependencies: GPU drivers/codegen, the
# LLVM JIT, and optional-backend bridges. The portable core is everything else.
allow='src/ops/ir/gpu/|src/ops/ir/llvm/|_backend\.|_backend\.m$|hcq_|src/distributed/.*_backend|src/backend/blas\.c|src/backend/opencl_backend\.c'

mapfile -t core < <(git ls-files 'src/**/*.c' 'src/**/*.h' 'src/*.c' 'src/*.h' 2>/dev/null |
    grep -Ev "$allow" || true)

violations=0
for f in "${core[@]}"; do
    [ -f "$f" ] || continue
    if grep -nEi "#[[:space:]]*include[[:space:]]*[<\"].*($forbidden)" "$f" >/dev/null 2>&1; then
        echo "SOVEREIGN VIOLATION: $f pulls in a third-party library:" >&2
        grep -nEi "#[[:space:]]*include[[:space:]]*[<\"].*($forbidden)" "$f" >&2
        violations=$((violations + 1))
    fi
done

echo "core subsystem line counts (portable path):"
for d in tensor ops nn core autograd backend optim; do
    if [ -d "src/$d" ]; then
        n=$(git ls-files "src/$d/**/*.c" "src/$d/**/*.h" "src/$d/*.c" "src/$d/*.h" 2>/dev/null |
            grep -Ev "$allow" | xargs -r wc -l 2>/dev/null | tail -1 | awk '{print $1}')
        printf "  %-10s %8s\n" "$d" "${n:-0}"
    fi
done

if [ "$violations" -gt 0 ]; then
    echo >&2
    echo "The portable core must compute with only libc/libm/pthread/dl." >&2
    echo "Put any backend-specific dependency behind a *_backend file or src/ops/ir/{gpu,llvm}/." >&2
    exit 1
fi
echo "sovereign check: clean ($(printf '%s\n' "${core[@]}" | grep -c . ) portable core files, 0 forbidden deps)"
