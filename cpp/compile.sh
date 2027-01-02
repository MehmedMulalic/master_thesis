#!/bin/bash
set -Eeuo pipefail
trap 'echo "Build failed on line $LINENO: $BASH_COMMAND" >&2' ERR

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ./environment.sh
activate_toolchain

acpp=$(spack location -i adaptivecpp 2>/dev/null || spack location -i hipsycl)
cmake -S . -B cpp/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DACPP_TARGETS="cuda:sm_80" \
    -DAdaptiveCpp_DIR="$acpp/lib/cmake/AdaptiveCpp"

cmake --build cpp/build --parallel "${JOBS:-8}"
