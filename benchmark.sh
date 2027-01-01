#!/bin/bash
set -Eeuo pipefail
trap 'echo "ERROR: Command failed on line $LINENO: $BASH_COMMAND" >&2' ERR

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_PATH"

spack env activate thesis-sycl
source py/venv/bin/activate

GRID_SIZES=(16 32 64 128 256 512 1024)
FRAMEWORKS=(
    "cpp/build/thesis --framework cuda"
    "cpp/build/thesis --framework sycl"
    "python py/solver.py --framework cupy"
    "python py/solver.py --framework numba"
    "env -u LD_LIBRARY_PATH julia --threads=1,1 --project=julia julia/solver.jl"
)
HEAT_EQUATION_METHODS=("stencil" "spmv" "spectral")
SESSION="$(date -u +%Y%m%dT%H%M%S.%NZ)"

failed=0
measure() {
    if ! python py/benchmark.py --session "$SESSION" "$@"; then
        printf 'Benchmark failed: %s\n' "$*" >&2
        failed=1
    fi
}

for framework in "${FRAMEWORKS[@]}"; do
    read -r -a command <<< "$framework"

    for method in "${HEAT_EQUATION_METHODS[@]}"; do
        for size in "${GRID_SIZES[@]}" 2048; do
            measure "${command[@]}" --workload "$method" --grid-size "$size"
        done
    done

    for size in "${GRID_SIZES[@]}"; do
        measure "${command[@]}" --workload dcs --grid-size "$size"
    done

    "${command[@]}" --workload cg || failed=1
    measure "${command[@]}" --workload mc

done

(( failed == 0 )) || { echo "Benchmark completed with failures" >&2; exit 1; }
echo "Benchmark completed"
