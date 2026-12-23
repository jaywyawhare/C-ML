#!/usr/bin/env bash
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"

forbidden='cblas\.h|mkl\.h|mkl_|openblas|Eigen/|eigen3|gsl/|<thrust/|cudnn\.h|cublas|cutlass|nccl\.h|onednn|dnnl\.h|<mpi\.h>'

allow='src/ops/ir/gpu/|src/ops/ir/llvm/|_backend\.|_backend\.m$|hcq_|src/distributed/.*_backend|src/backend/blas\.c'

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

build_forbidden='[Bb][Ll][Aa][Ss]|BLAS|mkl|MKL|cuDNN|CUDNN|cudnn|[Cc]utlass|CUTLASS|[Ee]igen|EIGEN|[Oo]pen[Bb]las|OpenBLAS|[Nn]ccl|NCCL|oneDNN|onednn|DNNL'
if [ -f CMakeLists.txt ]; then
    spec_hits="$(grep -nE 'find_package|find_library|pkg_check_modules|target_link_libraries' CMakeLists.txt |
        grep -E "$build_forbidden" || true)"
    if [ -n "$spec_hits" ]; then
        echo "SOVEREIGN VIOLATION: CMakeLists requests a forbidden dependency:" >&2
        echo "$spec_hits" >&2
        echo >&2
        echo "The build must not depend on a hand-tuned math library (BLAS/MKL/cuDNN/...)." >&2
        exit 1
    fi
    echo "sovereign check: build spec clean (no forbidden dependency requested)"
fi

echo "core subsystem line counts (portable path):"
for d in tensor ops nn core autograd backend optim; do
    if [ -d "src/$d" ]; then
        n=$(git ls-files "src/$d/**/*.c" "src/$d/**/*.h" "src/$d/*.c" "src/$d/*.h" 2>/dev/null |
            grep -Ev "$allow" | { xargs -r wc -l 2>/dev/null || true; } | tail -1 | awk '{print $1}')
        printf "  %-10s %8s\n" "$d" "${n:-0}"
    fi
done

if [ "$violations" -gt 0 ]; then
    echo >&2
    echo "The portable core must compute with only libc/libm/pthread/dl." >&2
    echo "Put any backend-specific dependency behind a *_backend file or src/ops/ir/{gpu,llvm}/." >&2
    exit 1
fi

allowed_needed='^ld-linux|^(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|'
allowed_needed+='libLLVM|libOpenCL|liburing|libgomp|libvulkan|libcuda|libcudart|'
allowed_needed+='libamdhip64|libOpenGL|libnuma|libz|libMetal|libFoundation)$'
lib=""
for cand in build/lib/libcml.so build/lib/libcml.so.* ; do
    [ -f "$cand" ] && lib="$cand" && break
done
if [ -n "$lib" ] && command -v readelf >/dev/null 2>&1; then
    bad_dep=0
    while read -r dep; do
        base="${dep%%.so*}"
        if ! printf '%s' "$base" | grep -Eq "$allowed_needed"; then
            echo "SOVEREIGN VIOLATION: $lib links a new runtime dependency: $dep" >&2
            bad_dep=$((bad_dep + 1))
        fi
    done < <(readelf -d "$lib" 2>/dev/null | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p')
    if [ "$bad_dep" -gt 0 ]; then
        echo >&2
        echo "A new library was linked into the whole of libcml. Gate it behind an" >&2
        echo "optional backend, or add it to the allowlist in scripts/check_sovereign.sh." >&2
        exit 1
    fi
    echo "sovereign check: link deps clean ($lib)"
fi
leaks=$(git ls-files 'include/*.h' 'include/**/*.h' |
    xargs grep -nE '#[[:space:]]*define[[:space:]]+_(POSIX_C|XOPEN|GNU|DEFAULT|BSD|DARWIN_C)_SOURCE' || true)
if [ -n "$leaks" ]; then
    echo "SOVEREIGN VIOLATION: a public header defines a feature-test macro:" >&2
    echo "$leaks" >&2
    echo "It leaks into every includer and hides BSD names such as INADDR_LOOPBACK on macOS." >&2
    echo "Define it at the top of the .c file that needs it instead." >&2
    exit 1
fi
echo "sovereign check: clean ($(printf '%s\n' "${core[@]}" | grep -c . ) portable core files, 0 forbidden deps)"
