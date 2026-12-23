#!/bin/bash
set -Eeuo pipefail
trap 'echo "ERROR: Command failed on line $LINENO: $BASH_COMMAND" >&2' ERR

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd $ROOT_PATH/cpp

spack env activate thesis-sycl

nvcc -arch=sm_80 -I"$ROOT_PATH/common" -c cuda/CudaMethods.cu -o build/cuda_methods.o
acpp -c sycl/SyclMethods.cpp -I"$ROOT_PATH/common" -I$(spack location -i hipsycl)/include/AdaptiveCpp/sycl -o build/sycl_methods.o
acpp -c -I"$ROOT_PATH/common" Solver.cpp -o build/solver.o
acpp build/solver.o build/sycl_methods.o build/cuda_methods.o -L/$HOME/cuda-12.8/lib64 -lnvidia-ml -lcufft -lcusparse -lcudart -o build/benchmark
