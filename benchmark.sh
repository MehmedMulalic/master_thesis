#!/bin/bash
set -Eeuo pipefail
trap 'echo "ERROR: Command failed on line $LINENO: $BASH_COMMAND" >&2' ERR

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd $ROOT_PATH

spack env activate thesis-sycl
source py/venv/bin/activate

GRID_SIZES=(16 32 64 128 256 512 1024)
FRAMEWORKS=(
    "cpp/build/benchmark --framework cuda"
    "cpp/build/benchmark --framework sycl"
    "python py/solver.py --framework cupy"
    "python py/solver.py --framework numba"
    "julia --project="julia" solver.jl"
)
HEAT_EQUATION_METHODS=("stencil" "spmv" "spectral")

for framework in "${FRAMEWORKS[@]}"; do

    for method in "${HEAT_EQUATION_METHODS[@]}"; do
        for size in "${GRID_SIZES[@]}" 2048; do
            $framework --workload $method --grid-size $size
        done
    done

    for size in "${GRID_SIZES[@]}"; do
        $framework --workload dcs --grid-size $size
    done

    $framework --workload cg
    $framework --workload mc

done

echo "Benchmark completed"
