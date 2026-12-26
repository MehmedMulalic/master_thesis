#!/bin/bash
set -Eeuo pipefail
trap 'echo "ERROR: Command failed on line $LINENO: $BASH_COMMAND" >&2' ERR

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_PATH"

spack env activate thesis-sycl

cmake -S . -B cpp/build                 \
  -DCMAKE_BUILD_TYPE=Release            \
  -DCMAKE_CUDA_ARCHITECTURES=80         \
  -DCUDAToolkit_ROOT="$HOME/cuda-12.8"  \
  -DACPP_TARGETS="cuda:sm_80"           \
  -DAdaptiveCpp_DIR="$(spack location -i hipsycl)/lib/cmake/AdaptiveCpp"

cmake --build cpp/build -j 8
