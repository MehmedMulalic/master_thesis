/*
 * Taken inspiration from the following GitHub repository:
 * https://github.com/NVIDIA/CUDALibrarySamples/
 * 
 * Macro definitions are commonly used across many authors
 * which is why they are copied as-is from the repository.
*/

#include "CudaMethods.hpp"
#include "CudaMethods.cuh"
#include "ParsedArgs.hpp"
#include <iostream>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <nvtx3/nvToolsExt.h>
#include <cusparse.h>
#include <cufft.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdexcept>
#include <sstream>
#include <cmath>

// Performs sum reduction on the device and copies the result to the host.
float get_sum(float *d_in, int n) {
    float *d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
    
    float *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));
    CHECK_CUDA(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));

    float result = 0.0f;
    cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);
    
    CHECK_CUDA(cudaFree(d_temp_storage));
    CHECK_CUDA(cudaFree(d_out));
    return result;
}

// Performs all the necessary steps for DCT-II
void dctn(float* d_u0, float* d_orderedInput, cufftComplex* d_Y, cufftReal* d_C, cufftHandle &planR2C,
          int blocks, int n, int batch, int elementCount) {
    // Forward DCT
    // 1. Reorder data v(n)
    reordering_kernel<<<blocks, TPB>>>(d_u0, d_orderedInput, n, batch, elementCount);
    CHECK_CUDA_KERNEL();

    // 2. FFT V[k]
    CHECK_CUFFT(cufftExecR2C(planR2C, d_orderedInput, d_Y));

    // 3. Forward phase correction C[k]
    dct_phase_correction<<<blocks, TPB>>>(d_Y, d_C, n, elementCount);
    CHECK_CUDA_KERNEL();
}

// Performs all the necessary steps for iDCT
void idctn(float *d_u0, float *d_orderedInput, cufftReal *d_C, cufftComplex *d_V, cufftHandle &planC2R,
          int blocks, int blocks_fft, int n, int batch, int elementCount) {
    // iDCT
    // 1. Calculate V[k]
    idct_calc_vk<<<blocks_fft, TPB>>>(d_C, d_V, n, batch);
    CHECK_CUDA_KERNEL();
    
    // 2. iFFT
    CHECK_CUFFT(cufftExecC2R(planC2R, d_V, d_orderedInput));
    
    // 3. Normalization
    scaling_kernel<<<blocks, TPB>>>(d_orderedInput, elementCount, 1.0f/n);
    CHECK_CUDA_KERNEL();

    // 4. Undo reordering
    unreordering_kernel<<<blocks, TPB>>>(d_orderedInput, d_u0, n, batch, elementCount);
    CHECK_CUDA_KERNEL();
}

void switch_pointers(float* &a, float* &b) {
    // input, output = output, input
    float* temp = a;
    a = b;
    b = temp;
}

/*
 * Defines inital values for numerical methods which solve the heat equation.
 * Assumes x0 = y0 = z0.

 * Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
*/
HeatParams init_heat_equation(int grid_size, bool stability=true) {
    HeatParams params;
    
    float A = 100.0f;
    float sigma_initial = 0.2f;

    float x0 = 0.5f;
    float Lx = 1.0f;

    float dx = Lx / (grid_size-1);
    int t = round(60 * 5); //args.tfinal
    float num_steps = round(t / DT);

    printf("Simulation duration: %d seconds\n\n", t);

    // Stability
    float r = ALPHA * DT / (dx*dx);
    if (r > 1.0 / 6.0 && stability) {
        std::ostringstream msg;
        msg << "Unstable simulation; must be below 0.167. Current r: " << r;
        throw std::runtime_error(msg.str());
    }

    float* d_u0;
    CHECK_CUDA(cudaMalloc(&d_u0, sizeof(float) * grid_size));

    int total = grid_size*grid_size*grid_size;
    int blocks = GET_BLOCKS(total);

    params.num_steps = num_steps;
    params.dx = dx;
    params.d_u0 = d_u0;
    
    // Initial condition (Gaussian bump)
    init_u0<<<blocks, TPB>>>(d_u0, Lx, grid_size, A, x0, sigma_initial);
    CHECK_CUDA_KERNEL();

    return params;
}

double cuda_monte_carlo(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-MC: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-MC: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-MC: Main Kernel");
    nvtxRangePop();
    return 0;
}

double cuda_conjugate_gradient(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-CG: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Main Kernel");
    nvtxRangePop();
    return 0;
}

double cuda_dcs(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-DCS: Value Init");
        uint32_t result_size = args.grid_size * args.grid_size * args.grid_size;

        int atom_blocks = GET_BLOCKS(args.particle_count);
        int result_blocks = GET_BLOCKS(result_size);

        uint32_t k0 = args.seed & 0xFFFFFFFF;
        uint32_t k1 = args.seed >> 32;

        float *d_atoms, *d_results;
        CHECK_CUDA(cudaMalloc(&d_atoms,   sizeof(float) * 4 * args.particle_count));
        CHECK_CUDA(cudaMalloc(&d_results, sizeof(float) * result_size));

        fill_atoms<<<atom_blocks, TPB>>>(d_atoms, args.particle_count, args.grid_size, k0, k1);
        CHECK_CUDA_KERNEL();
    nvtxRangePop();

    nvtxRangePushA("CUDA-DCS: Warm-Up Kernel");
        dcs_kernel<<<result_blocks, TPB>>>(d_atoms, d_results, args.particle_count, args.grid_size);
        CHECK_CUDA_KERNEL();
    nvtxRangePop();

    nvtxRangePushA("CUDA-DCS: Main Kernel");
        dcs_kernel<<<result_blocks, TPB>>>(d_atoms, d_results, args.particle_count, args.grid_size);
        CHECK_CUDA_KERNEL();
    nvtxRangePop();
    
    float result = get_sum(d_results, result_size);
    
    cudaFree(d_atoms);
    cudaFree(d_results);

    return result;
}

/* NOTES
* potrebno je znati malo vise teorije zbog mallo
* generalno treba error checking jer su async funkcije,
* nesto sto dodje vec uz cupy
* oboje su generalno sitnice
*/
double cuda_spectral(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);
    
    nvtxRangePushA("CUDA-Spectral: Value Init");
        int n = args.grid_size;
        int batch = n*n;
        int elementCount = n*n*n; 
        
        HeatParams params = init_heat_equation(n);
        
        // FFT init
        cufftHandle planR2C, planC2R;
        CHECK_CUFFT(cufftPlan1d(&planR2C, n, CUFFT_R2C, batch));
        CHECK_CUFFT(cufftPlan1d(&planC2R, n, CUFFT_C2R, batch));
        
        cufftReal *d_orderedInput, *d_C;
        CHECK_CUDA(cudaMalloc(&d_orderedInput, sizeof(cufftReal) * elementCount));
        CHECK_CUDA(cudaMalloc(&d_C,            sizeof(cufftReal) * elementCount));
        
        cufftComplex *d_Y, *d_V;
        int fft_size = batch * ((n/2) + 1); // As per cuFFT's docs
        CHECK_CUDA(cudaMalloc(&d_Y, sizeof(cufftComplex) * fft_size));
        CHECK_CUDA(cudaMalloc(&d_V, sizeof(cufftComplex) * fft_size));
        
        int blocks = GET_BLOCKS(elementCount);
        int blocks_fft = GET_BLOCKS(fft_size);

        // //! DEBUG: occupancy test
        // int minGridSize, blockSize;
        // CHECK_CUDA(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, reordering_kernel, 0, 0));
        // printf("%d, %d\n", minGridSize, blockSize);
    nvtxRangePop();
        
    nvtxRangePushA("CUDA-Spectral: Warm-Up Kernel");
        dctn(params.d_u0, d_orderedInput, d_Y, d_C, planR2C, blocks, n, batch, elementCount);

        // Evolution calculation
        float coeff = ALPHA * DT * params.num_steps * 2.0f / (params.dx*params.dx);
        evolution_kernel<<<blocks, TPB>>>(d_C, coeff, n, elementCount);
        CHECK_CUDA_KERNEL();

        idctn(d_orderedInput, params.d_u0, d_C, d_V, planC2R, blocks, blocks_fft, n, batch, elementCount);
    nvtxRangePop();

    nvtxRangePushA("CUDA-Spectral: Main Kernel");
        dctn(params.d_u0, d_orderedInput, d_Y, d_C, planR2C, blocks, n, batch, elementCount);

        // Evolution calculation
        evolution_kernel<<<blocks, TPB>>>(d_C, coeff, n, elementCount);
        CHECK_CUDA_KERNEL();

        idctn(params.d_u0, d_orderedInput, d_C, d_V, planC2R, blocks, blocks_fft, n, batch, elementCount);
    nvtxRangePop();

    cudaDeviceSynchronize();
    float result = get_sum(params.d_u0, elementCount);
    
    CHECK_CUFFT(cufftDestroy(planR2C));
    CHECK_CUFFT(cufftDestroy(planC2R));
    CHECK_CUDA(cudaFree(params.d_u0));
    CHECK_CUDA(cudaFree(d_orderedInput));
    CHECK_CUDA(cudaFree(d_Y));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_V));

    return result;
}

/*
 * Calculates the heat equation through sparse matrix vector multiplication y = ax.
 * Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

 * The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
 * M = (I + alpha * delta t * laplacian) * u_n, where u_n is the flattened temperature field vector.

 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
*/
double cuda_spmv(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);

    nvtxRangePushA("CUDA-SpMV: Value Init");
        int n = args.grid_size;
        int N = n*n*n; 
        int nnz = N + 6*n*n*(n-1);

        HeatParams params = init_heat_equation(n);
        
        // CSR Init
        int *d_csrCount, *d_csrRowOffsets, *d_csrColInd;
        float* d_csrValues;
        CHECK_CUDA(cudaMalloc(&d_csrCount, sizeof(int) * N));
        CHECK_CUDA(cudaMalloc(&d_csrRowOffsets, sizeof(int) * (N+1)));
        CHECK_CUDA(cudaMalloc(&d_csrColInd, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_csrValues, sizeof(float) * nnz));

        // Define CSR indptr, indices, data
        int blocks = GET_BLOCKS(N);
        count_nnz_kernel<<<blocks, TPB>>>(n, d_csrCount);
        CHECK_CUDA_KERNEL();

        thrust::exclusive_scan(thrust::device, d_csrCount, d_csrCount + N, d_csrRowOffsets);
        cudaMemcpy(d_csrRowOffsets + N, &nnz, sizeof(int), cudaMemcpyHostToDevice);

        // M = I + (ALPHA * DT * L)
        float coeff = ALPHA * DT / (params.dx * params.dx);
        fill_csr_kernel<<<blocks, TPB>>>(n, coeff, d_csrRowOffsets, d_csrColInd, d_csrValues);
        CHECK_CUDA_KERNEL();

        // SpMV init
        cusparseHandle_t handle = NULL;
        CHECK_CUSPARSE(cusparseCreate(&handle));

        cusparseSpMatDescr_t matM;
        CHECK_CUSPARSE(cusparseCreateCsr(
            &matM, N, N, nnz,
            d_csrRowOffsets, d_csrColInd, d_csrValues,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F
        ));
        
        float *d_inX = params.d_u0;
        float *d_outY;
        CHECK_CUDA(cudaMalloc(&d_outY, sizeof(float) * N));
        
        cusparseDnVecDescr_t vecX;
        cusparseDnVecDescr_t vecY;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, N, d_inX, CUDA_R_32F));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, N, d_outY, CUDA_R_32F));
        
        // y = alpha*M*x + beta*y
        // This becomes y = M @ u0
        float alpha = 1.0f, beta = 0.0f;
        size_t bufferSize = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matM, vecX, &beta, vecY, CUDA_R_32F,
            CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize
        ));

        void* dBuffer = NULL;
        if (bufferSize > 0)
            CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));
    nvtxRangePop();

    nvtxRangePushA("CUDA-SpMV: Warm-Up Kernel");
        CHECK_CUSPARSE(cusparseSpMV(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matM, vecX, &beta, vecY, CUDA_R_32F,
            CUSPARSE_SPMV_ALG_DEFAULT, dBuffer
        ));
    nvtxRangePop();

    nvtxRangePushA("CUDA-SpMV: Main Kernel");
        for (int i = 0; i < params.num_steps; ++i) {
            CHECK_CUSPARSE(cusparseSpMV(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matM, vecX, &beta, vecY, CUDA_R_32F,
                CUSPARSE_SPMV_ALG_DEFAULT, dBuffer
            ));

            switch_pointers(d_inX, d_outY);
            CHECK_CUSPARSE(cusparseDnVecSetValues(vecX, d_inX));
            CHECK_CUSPARSE(cusparseDnVecSetValues(vecY, d_outY));
        }
    nvtxRangePop();

    float result = get_sum(d_inX, N);

    CHECK_CUSPARSE(cusparseDestroySpMat(matM));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
    CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));
    CHECK_CUSPARSE(cusparseDestroy(handle));
    CHECK_CUDA(cudaFree(d_outY));
    CHECK_CUDA(cudaFree(d_inX));
    CHECK_CUDA(cudaFree(d_csrCount));
    CHECK_CUDA(cudaFree(d_csrRowOffsets));
    CHECK_CUDA(cudaFree(d_csrColInd));
    CHECK_CUDA(cudaFree(d_csrValues));
    if (dBuffer) CHECK_CUDA(cudaFree(dBuffer));
    
    return result;
}

/*
 * Explicit 7-point stencil for the 3D heat equation.
 * Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.
 *
 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
 * Uses the 'reflect' mode as per defined Neumann boundary condition.
*/
double cuda_stencil(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);
    
    nvtxRangePushA("CUDA-Stencil: Value Init");
        int elementCount = args.grid_size*args.grid_size*args.grid_size;
        HeatParams params = init_heat_equation(args.grid_size);

        float coeff = ALPHA * DT / (params.dx*params.dx);
        dim3 blocks = GET_3D_BLOCKS(args.grid_size);
        
        float *dU_step;
        CHECK_CUDA(cudaMalloc(&dU_step, sizeof(float) * elementCount));

        float *dU_warmup;
        CHECK_CUDA(cudaMalloc(&dU_warmup, sizeof(float) * elementCount));
        CHECK_CUDA(cudaMemcpy(dU_warmup, params.d_u0, sizeof(float) * elementCount, cudaMemcpyDeviceToDevice));
    nvtxRangePop();
        
    nvtxRangePushA("CUDA-Stencil: Warm-Up Kernel");
        stencil_kernel<<<blocks, TPB_3D>>>(dU_warmup, dU_step, elementCount, coeff);
        CHECK_CUDA_KERNEL();
    nvtxRangePop();

    nvtxRangePushA("CUDA-Stencil: Main Kernel");
        for (int step = 0; step < params.num_steps; ++step) {
            stencil_kernel<<<blocks, TPB_3D>>>(params.d_u0, dU_step, elementCount, coeff);
            CHECK_CUDA_KERNEL();

            switch_pointers(params.d_u0, dU_step);
        }
    nvtxRangePop();

    float result = get_sum(params.d_u0, elementCount);

    CHECK_CUDA(cudaFree(params.d_u0));
    CHECK_CUDA(cudaFree(dU_step));
    CHECK_CUDA(cudaFree(dU_warmup));

    return result;
}
