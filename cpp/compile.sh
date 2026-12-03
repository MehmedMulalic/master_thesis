#!/bin/bash

#TODO if not activated, activate!
spack env activate thesis-sycl

#TODO add error checks
nvcc -I ../common -c cuda/CudaMethods.cu -o build/cuda_methods.o
acpp -c sycl/SyclMethods.cpp -I$(spack location -i hipsycl)/include/AdaptiveCpp/sycl -o build/sycl_methods.o
acpp -c Solver.cpp -o build/solver.o
acpp build/solver.o build/sycl_methods.o build/cuda_methods.o -L/$HOME/cuda-12.8/lib64 -lnvidia-ml -lcufft -lcusparse -lcudart -o build/benchmark
