/*
 * Taken inspiration from the following GitHub repository:
 * https://github.com/NVIDIA/CUDALibrarySamples/
 * 
 * Macro definitions are commonly used across many authors
 * which is why they are copied as-is from the repository.
*/

#include "HelperCuda.cuh"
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
#include <vector>
#include <cmath>

int get_blocks(int size) {
    return (size + TPB - 1) / TPB;
}

// Performs sum reduction on the device and copies the result to the host.
float get_sum(float *d_in, float *d_out, int n) {
    float *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));
    CHECK_CUDA(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));

    float result = 0.0f;
    cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);
    
    CHECK_CUDA(cudaFree(d_temp_storage));
    return result;
}

/*
 * Defines inital values for numerical methods which solve the heat equation.
 * Assumes x0 = y0 = z0.

 * Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
*/
int init_heat_equation(int n, float* d_u0, float &dx, int &num_steps, bool stability=true) {
    float A = 100.0f;
    float sigma_initial = 0.2f;

    float x0 = 0.5f;
    float Lx = 1.0f;

    dx = Lx / (n-1);
    int t = round(60 * 5); //args.tfinal
    num_steps = round(t / DT);

    printf("Simulation duration: %d seconds\n\n", t);

    // Stability
    float r = ALPHA * DT / (dx*dx);
    if (r > 1.0 / 6.0 && stability) {
        std::ostringstream msg;
        msg << "Unstable simulation; must be below 0.167. Current r: " << r;
        throw std::runtime_error(msg.str());
    }

    // Initial condition (Gaussian bump)
    int blocks = get_blocks(n*n*n);
    init_u0<<<blocks, TPB>>>(d_u0, Lx, n, A, x0, sigma_initial);
    CHECK_CUDA_KERNEL();

    return 0;
}

int cuda_monte_carlo(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-MC: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-MC: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-MC: Main Kernel");
    nvtxRangePop();
    return 0;
}

int cuda_conjugate_gradient(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-CG: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Main Kernel");
    nvtxRangePop();
    return 0;
}

int cuda_dcs(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-DCS: Value Init");
        uint32_t result_size = args.grid_size * args.grid_size * args.grid_size;

        int atom_blocks = get_blocks(args.particle_count);
        int result_blocks = get_blocks(result_size);

        uint32_t k0 = args.seed & 0xFFFFFFFF;
        uint32_t k1 = args.seed >> 32;

        float *d_atoms, *d_results, *d_sum;
        CHECK_CUDA(cudaMalloc(&d_atoms,   sizeof(float) * 4 * args.particle_count));
        CHECK_CUDA(cudaMalloc(&d_results, sizeof(float) * result_size));
        CHECK_CUDA(cudaMalloc(&d_sum,     sizeof(float)));
        CHECK_CUDA(cudaMemset( d_sum, 0, sizeof(float)));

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
    
    float h_sum = get_sum(d_results, d_sum, result_size);
    
    cudaFree(d_atoms);
    cudaFree(d_results);
    cudaFree(d_sum);

    return h_sum;
}

/* NOTES
* potrebno je znati malo vise teorije zbog mallo
* generalno treba error checking jer su async funkcije,
* nesto sto dodje vec uz cupy
* oboje su generalno sitnice
*/
int cuda_spectral(const ParsedArgs &args) {
    // const float A = 100.0f;               // Peak temperature (°C)
    // const float sigma_initial = 0.2f;     // Initial width (m)
    // const float alpha = 1.6563e-4;        // Thermal diffusivity of pure silver (99.9%) (m^2/s)

    // x0 = y0 = z0 = 0.5f              // Center
    // Lx = Ly = Lz = 1.0f              // Domain limit (metres)
    // nx = ny = nz = args.grid_size

    // dx = Lx / (nx - 1)              // x spacing
    // dy = Ly / (ny - 1)              // y spacing
    // dz = Lz / (nz - 1)              // z spacing
    // dt = 0.0003f                     // Time step (s)
    // t_final = 60                    // Final time step (s)
    // num_steps = round(t_final / dt)

    cufftHandle planR2C, planC2R;

    nvtxRangePushA("CUDA-Spectral: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-Spectral: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-Spectral: Main Kernel");
    nvtxRangePop();
    
    int Nx = 2;
    int Ny = 3;
    int Nz = 4;
    int fftSize = Ny;
    int batchSize = Nx*Nz;
    int elementCount = Nx * Ny * Nz;

    //! Custom matrix for testing purposes
    std::vector<cufftReal> input = {
        0.37454012f, 0.95071431f, 0.73199394f, 0.59865848f, 0.15601864f,
        0.15599452f, 0.05808361f, 0.86617615f, 0.60111501f, 0.70807258f,
        0.02058449f, 0.96990985f, 0.83244264f, 0.21233911f, 0.18182497f,
        0.18340451f, 0.30424224f, 0.52475643f, 0.43194502f, 0.29122914f,
        0.61185289f, 0.13949386f, 0.29214465f, 0.36636184f
    };
    std::vector<cufftReal> output(elementCount, 0);

    int threads = 256;
    int blocks = (elementCount + threads - 1) / threads; 

    cufftReal *d_originalInput, *d_input;
    cufftComplex *d_output;
    
    CHECK_CUFFT(cufftPlan1d(&planR2C, fftSize, CUFFT_R2C, batchSize));
    CHECK_CUFFT(cufftPlan1d(&planC2R, fftSize, CUFFT_C2R, batchSize));

    CHECK_CUDA(cudaMalloc((void**) &d_originalInput, sizeof(cufftReal) * input.size()));
    CHECK_CUDA(cudaMalloc((void**) &d_output, sizeof(cufftComplex) * output.size()));

    CHECK_CUDA(cudaMemcpy(d_originalInput, input.data(), sizeof(cufftReal) * input.size(), cudaMemcpyHostToDevice));

    // test
    int minGridSize, blockSize;
    CHECK_CUDA(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, reordering_kernel, 0, 0));
    printf("%d, %d\n", minGridSize, blockSize);

    // DCT attempt
    // 1. Reorder data
    reordering_kernel<<<blocks, threads>>>(d_originalInput, d_input, Ny, Nz, elementCount);
    CHECK_CUDA_KERNEL();

    // 2. Forward FFT
    CHECK_CUFFT(cufftExecR2C(planR2C, d_input, d_output));

    // 3. Phase correction
    cufftReal *d_dct;
    dct_phase_correction<<<blocks, threads>>>(d_output, d_dct, Ny, Nz, elementCount);
    CHECK_CUDA_KERNEL();

    // iDCT attempt
    // 1. Calculate V(k)
    cufftComplex *d_vk;
    idct_calc_vk<<<blocks, threads>>>(d_dct, d_vk, Ny, Nz, elementCount);
    CHECK_CUDA_KERNEL();
    
    // 2. Inverse FFT (backwards normalization)
    CHECK_CUFFT(cufftExecC2R(planC2R, d_output, d_input));
    
    scaling_kernel<<<blocks, threads>>>(d_input, elementCount, 1/elementCount);
    CHECK_CUDA_KERNEL();

    // 3. Reorder data
    unreordering_kernel<<<blocks, threads>>>(d_input, d_originalInput, Ny, Nz, elementCount);
    CHECK_CUDA_KERNEL();

    CHECK_CUDA(cudaMemcpy(output.data(), d_input, sizeof(cufftReal) * output.size(), cudaMemcpyDeviceToHost));

    // Check results
    bool is_close = allclose(input, output);
    printf("%d\n", is_close);

    CHECK_CUFFT(cufftDestroy(planR2C));
    CHECK_CUFFT(cufftDestroy(planC2R));
    return 0;
}

/*
 * Calculates the heat equation through sparse matrix vector multiplication y = ax.
 * Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

 * The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
 * M = (I + alpha * delta t * laplacian) * u_n, where u_n is the flattened temperature field vector.

 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
*/
int cuda_spmv(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);

    nvtxRangePushA("CUDA-SpMV: Value Init");
        int n = args.grid_size;
        int N = n*n*n; 
        int nnz = N + 6*n*n*(n-1);

        float dx;
        int num_steps;
        float* d_u0;
        CHECK_CUDA(cudaMalloc(&d_u0, sizeof(float) * N));
        init_heat_equation(n, d_u0, dx, num_steps);
        
        // CSR Init
        int *d_csrCount, *d_csrRowOffsets, *d_csrColInd;
        float* d_csrValues;
        CHECK_CUDA(cudaMalloc(&d_csrCount, sizeof(int) * N));
        CHECK_CUDA(cudaMalloc(&d_csrRowOffsets, sizeof(int) * (N+1)));
        CHECK_CUDA(cudaMalloc(&d_csrColInd, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_csrValues, sizeof(float) * nnz));

        // Define CSR indptr, indices, data
        int blocks = get_blocks(N);
        count_nnz_kernel<<<blocks, TPB>>>(n, d_csrCount);
        CHECK_CUDA_KERNEL();

        thrust::exclusive_scan(thrust::device, d_csrCount, d_csrCount + N, d_csrRowOffsets);
        cudaMemcpy(d_csrRowOffsets + N, &nnz, sizeof(int), cudaMemcpyHostToDevice);

        // M = I + (ALPHA * DT * L)
        fill_csr_kernel<<<blocks, TPB>>>(n, dx, ALPHA, DT, d_csrRowOffsets, d_csrColInd, d_csrValues);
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
        
        float *d_inX = d_u0, *d_outY;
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
        for (int i = 0; i < num_steps; ++i) {
            CHECK_CUSPARSE(cusparseSpMV(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matM, vecX, &beta, vecY, CUDA_R_32F,
                CUSPARSE_SPMV_ALG_DEFAULT, dBuffer
            ));

            // input, output = output, input
            float* temp = d_inX;
            d_inX = d_outY;
            d_outY = temp;

            CHECK_CUSPARSE(cusparseDnVecSetValues(vecX, d_inX));
            CHECK_CUSPARSE(cusparseDnVecSetValues(vecY, d_outY));
        }
    nvtxRangePop();

    float *d_sumResult;
    CHECK_CUDA(cudaMalloc(&d_sumResult, sizeof(float)));
    float result = get_sum(d_inX, d_sumResult, N);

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
 * This implementation utilizes CuPy's whole-array operations, meaning that the stencil is
 * calculated by convolving the heat matrix with the laplacian kernel.

 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
 * Uses the 'reflect' mode as per defined Neumann boundary condition.
*/
int cuda_stencil(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-Stencil: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-Stencil: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-Stencil: Main Kernel");
    nvtxRangePop();
    return 0;
}
