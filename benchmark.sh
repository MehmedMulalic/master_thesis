#!/bin/bash
set -Eeuo pipefail
trap 'echo "ERROR: Command failed on line $LINENO: $BASH_COMMAND" >&2' ERR

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_PATH"

source ./environment.sh
activate_toolchain
for executable in py/venv/bin/python cpp/build/thesis "$JULIA_BIN"; do
    [[ -x "$executable" ]] || { echo "Missing $executable. Run install.sh and cpp/compile.sh first." >&2; exit 1; }
done
source py/venv/bin/activate

INT_MAX=$(( (1 << 31) - 1 ))
GRID_SIZES=(16 32 64 128 256 512 1024)
FRAMEWORKS=(cuda sycl cupy numba julia)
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
    case "$framework" in
        cuda|sycl) command=(cpp/build/thesis --framework "$framework") ;;
        cupy|numba) command=(python py/solver.py --framework "$framework") ;;
        julia) command=(--framework julia env -u LD_LIBRARY_PATH "$JULIA_BIN" --threads=1,1 --project=julia julia/solver.jl) ;;
    esac

    for method in "${HEAT_EQUATION_METHODS[@]}"; do
        [[ "$framework" != sycl ]] || continue #TODO: Temporary, remove
        for size in "${GRID_SIZES[@]}" 2048; do
            if (( size**3 > INT_MAX )); then
                echo "Warning: Skipping $framework $method (grid-size=$size). Grid point count exceeds INT_MAX." >&2
                continue
            fi
            if [[ "$method" == spmv ]] && (( 7*size**3 - 6*size**2 > INT_MAX )); then
                echo "Warning: Skipping $framework $method (grid-size=$size). CSR nonzero count exceeds INT_MAX." >&2
                continue
            fi

            measure "${command[@]}" --workload "$method" --grid-size "$size"
        done
    done

    for size in "${GRID_SIZES[@]}"; do
        measure "${command[@]}" --workload dcs --grid-size "$size"
    done

    # measure "${command[@]}" --workload cg #TODO: Temporary, unfinished
    measure "${command[@]}" --workload mc

done

(( failed == 0 )) || { echo "Benchmark completed with failures" >&2; exit 1; }
echo "Benchmark completed"
