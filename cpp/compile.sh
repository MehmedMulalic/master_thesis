#!/bin/bash
set -euo pipefail

ROOT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

spack env activate thesis-sycl

nvcc -I"$ROOT_PATH/common" -c cuda/CudaMethods.cu -o build/cuda_methods.o
acpp -c sycl/SyclMethods.cpp -I"$ROOT_PATH/common" -I$(spack location -i hipsycl)/include/AdaptiveCpp/sycl -o build/sycl_methods.o
acpp -c Solver.cpp -o build/solver.o
acpp build/solver.o build/sycl_methods.o build/cuda_methods.o -L/$HOME/cuda-12.8/lib64 -lnvidia-ml -lcufft -lcusparse -lcudart -o build/benchmark
