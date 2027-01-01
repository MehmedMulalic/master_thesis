/*
 * Taken inspiration from the following GitHub repository:
 * https://github.com/NVIDIA/CUDALibrarySamples/
 * 
 * Macro definitions are commonly used across many authors
 * which is why they are copied as-is from the repository.
*/

#include "Common.hpp"
#include "SolverMethods.hpp"
#include "CudaMethods.cuh"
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
#include <climits>
#include <utility>

// Performs sum reduction on the device and copies the result to the host.
double get_sum(double *d_in, int n) {
    double *d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(double)));
    
    double *d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));
    CHECK_CUDA(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    CHECK_CUDA(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n));

    double result = 0.0;
    CHECK_CUDA(cudaMemcpy(&result, d_out, sizeof(double), cudaMemcpyDeviceToHost));
    
    CHECK_CUDA(cudaFree(d_temp_storage));
    CHECK_CUDA(cudaFree(d_out));
    return result;
}

/*
* Performs all the necessary steps for 3D DCT-II.
* Y represents the complex FFT output
* C represents real DCT coefficients
* DCT_3D(u) = DCT_X( DCT_Y(DCT_Z(u)) )
*/
void dctn(const double* input, double* orderedInput, cufftDoubleComplex* Y, cufftDoubleReal* C,
          cufftHandle plan, int blocks, int n, int elementCount) {
    for (int axis = 0; axis < 3; ++axis) {
        // Forward DCT
        // 1. Reorder data v(n)
        reordering_kernel<<<blocks, TPB>>>(input, orderedInput, n, elementCount);
        CHECK_CUDA_KERNEL();

        // 2. FFT V[k]
        CHECK_CUFFT(cufftExecD2Z(plan, orderedInput, Y));

        // 3. Forward phase correction C[k]
        dct_phase_correction<<<blocks, TPB>>>(Y, C, n, elementCount);
        CHECK_CUDA_KERNEL();

        input = C;
    }
}

/*
* Performs all the necessary steps for 3D iDCT
* Y represents the complex FFT output
* C is overwritten with the spatial result
*/
void idctn(cufftDoubleReal* C, double* orderedInput, cufftDoubleComplex* Y,
           cufftHandle plan, int blocks, int blocks_fft, int n, int elementCount) {
    for (int axis = 0; axis < 3; ++axis) {
        // iDCT
        // 1. Calculate V[k]
        idct_calc_vk<<<blocks_fft, TPB>>>(C, Y, n, n*n);
        CHECK_CUDA_KERNEL();

        // 2. iFFT
        CHECK_CUFFT(cufftExecZ2D(plan, Y, orderedInput));

        // 3. Normalization
        scaling_kernel<<<blocks, TPB>>>(orderedInput, elementCount, 1.0 / n);
        CHECK_CUDA_KERNEL();

        // 4. Undo reordering
        unreordering_kernel<<<blocks, TPB>>>(orderedInput, C, n, elementCount);
        CHECK_CUDA_KERNEL();
    }
}

// Check if N^3 > INT_MAX === N^2 > INT_MAX/N
inline int grid_count(uint32_t n) {
    if (n < 2 || uint64_t(n) * n > INT_MAX / n)
        throw std::invalid_argument("Grid size must be >= 2 and its cube must fit a signed 32-bit index");
    return int(n * n * n);
}

/*
 * Defines inital values for numerical methods which solve the heat equation.
 * Assumes x0 = y0 = z0 and equal grid spacing dx = dy = dz.

 * Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
*/
HeatParams init_heat_equation(const ParsedArgs& args, bool stability=true) {
    const int total = grid_count(args.grid_size);
    HeatParams params;
    
    double A = 100.0;                       // Peak temperature (°C)
    double sigma_initial = 0.2;             // Initial width (metres)

    double x0 = 0.5;                        // Center
    double Lx = 1.0;                        // Domain limit (metres)

    double dx = Lx / (args.grid_size-1);    // Grid spacing
    double steps = 60.0 * args.t_final / DT;
    if (!(steps >= 0.5 && steps < 0x1.0p31 - 0.5))
        throw std::invalid_argument("--t-final must yield between 1 and 2147483647 time steps");

    const int num_steps = static_cast<int>(steps + 0.5);
    printf("Simulation duration: %g min (%d steps)\n\n", args.t_final, num_steps);

    // Stability
    double r = ALPHA * DT / (dx*dx);
    if (r > 1.0 / 6.0 && stability) {
        std::ostringstream msg;
        msg << "Unstable simulation; must be below 0.167. Current r: " << r;
        throw std::runtime_error(msg.str());
    }

    double *d_u0;
    CHECK_CUDA(cudaMalloc(&d_u0, sizeof(double) * total));

    int blocks = GET_BLOCKS(total);

    params.num_steps = num_steps;
    params.dx = dx;
    params.d_u0 = d_u0;
    
    // Initial condition (Gaussian bump)
    init_u0<<<blocks, TPB>>>(d_u0, Lx, args.grid_size, A, x0, sigma_initial);
    CHECK_CUDA_KERNEL();

    return params;
}

MethodResult cuda_monte_carlo(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-MC: Value Init");
        const int blocks = GET_BLOCKS(args.particle_count);
        unsigned long long host[4], *counts;
        CHECK_CUDA(cudaMalloc(&counts, sizeof(host)));

        cudaEvent_t start, end;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&end));
    nvtxRangePop();

    for (int run = 0; run < 2; ++run) {
        CHECK_CUDA(cudaMemset(counts, 0, sizeof(host)));
        nvtxRangePushA(run ? "CUDA-MC: Main Kernel" : "CUDA-MC: Warm-Up Kernel");
            if (run) {
                begin_measurement();
                CHECK_CUDA(cudaEventRecord(start));
            }
            neutron_kernel<<<blocks, TPB>>>(counts, args.particle_count, args.domain,
                                            args.p_scatter, args.sigma_t, args.seed);
            CHECK_CUDA_KERNEL();
            CHECK_CUDA(cudaEventRecord(end));
            CHECK_CUDA(cudaEventSynchronize(end));
        nvtxRangePop();
    }
    end_measurement();

    float elapsed_ms;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, end));
    CHECK_CUDA(cudaMemcpy(host, counts, sizeof(host), cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    CHECK_CUDA(cudaFree(counts));
    return {elapsed_ms, SlabResult{host[0], host[1], host[2], host[3]}};
}

MethodResult cuda_conjugate_gradient(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-CG: Value Init");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Warm-Up Kernel");
    nvtxRangePop();

    nvtxRangePushA("CUDA-CG: Main Kernel");
    nvtxRangePop();
    return 0;
}

MethodResult cuda_dcs(const ParsedArgs &args) {
    nvtxRangePushA("CUDA-DCS: Value Init");
        const int result_size = grid_count(args.grid_size);

        int atom_blocks = GET_BLOCKS(args.particle_count);
        int result_blocks = GET_BLOCKS(result_size);

        double *d_atoms, *d_results;
        CHECK_CUDA(cudaMalloc(&d_atoms,   sizeof(double) * 4 * args.particle_count));
        CHECK_CUDA(cudaMalloc(&d_results, sizeof(double) * result_size));

        fill_atoms<<<atom_blocks, TPB>>>(d_atoms, args.particle_count, args.grid_size, args.seed, 0);
        CHECK_CUDA_KERNEL();
    nvtxRangePop();

    nvtxRangePushA("CUDA-DCS: Warm-Up Kernel");
        dcs_kernel<<<result_blocks, TPB>>>(d_atoms, d_results, args.particle_count, args.grid_size);
        CHECK_CUDA_KERNEL();
        CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();

    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));

    nvtxRangePushA("CUDA-DCS: Main Kernel");
        begin_measurement();
        CHECK_CUDA(cudaEventRecord(start));
        dcs_kernel<<<result_blocks, TPB>>>(d_atoms, d_results, args.particle_count, args.grid_size);
        CHECK_CUDA_KERNEL();
        CHECK_CUDA(cudaEventRecord(end));
        CHECK_CUDA(cudaEventSynchronize(end));
        end_measurement();
    nvtxRangePop();

    float elapsed_ms;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, end));
    double result = get_sum(d_results, result_size);
    
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    CHECK_CUDA(cudaFree(d_atoms));
    CHECK_CUDA(cudaFree(d_results));

    return {elapsed_ms, result};
}

/* NOTES
* potrebno je znati malo vise teorije zbog mallo
* generalno treba error checking jer su async funkcije,
* nesto sto dodje vec uz cupy
* oboje su generalno sitnice
*/
MethodResult cuda_spectral(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);
    
    nvtxRangePushA("CUDA-Spectral: Value Init");
        HeatParams params = init_heat_equation(args, false);

        const int n = args.grid_size, batch = n*n;
        const int elementCount = grid_count(n);
        const double coeff = 2.0 * ALPHA * DT * params.num_steps / (params.dx * params.dx);

        // FFT init
        cufftHandle planR2C, planC2R;
        CHECK_CUFFT(cufftPlan1d(&planR2C, n, CUFFT_D2Z, batch));
        CHECK_CUFFT(cufftPlan1d(&planC2R, n, CUFFT_Z2D, batch));

        cufftDoubleReal *d_orderedInput, *d_C; // C holds the real DCT coefficients
        CHECK_CUDA(cudaMalloc(&d_orderedInput, sizeof(cufftDoubleReal) * elementCount));
        CHECK_CUDA(cudaMalloc(&d_C,            sizeof(cufftDoubleReal) * elementCount));

        cufftDoubleComplex *d_V;
        const int fft_size = batch * (n/2 + 1); // As per cuFFT's docs
        CHECK_CUDA(cudaMalloc(&d_V, sizeof(cufftDoubleComplex) * fft_size));

        const int blocks = GET_BLOCKS(elementCount);
        const int blocks_fft = GET_BLOCKS(fft_size);
    nvtxRangePop();
        
    auto solve = [&]() {
        dctn(params.d_u0, d_orderedInput, d_V, d_C, planR2C, blocks, n, elementCount);
        evolution_kernel<<<blocks, TPB>>>(d_C, coeff, n, elementCount);
        CHECK_CUDA_KERNEL();
        idctn(d_C, d_orderedInput, d_V, planC2R, blocks, blocks_fft, n, elementCount);
    };

    nvtxRangePushA("CUDA-Spectral: Warm-Up Kernel");
        solve();
        CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();

    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));
    nvtxRangePushA("CUDA-Spectral: Main Kernel");
        begin_measurement();
        CHECK_CUDA(cudaEventRecord(start));
        solve();
        CHECK_CUDA(cudaEventRecord(end));
        CHECK_CUDA(cudaEventSynchronize(end));
        end_measurement();
    nvtxRangePop();

    float elapsed_ms;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, end));
    double result = get_sum(d_C, elementCount);

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    CHECK_CUFFT(cufftDestroy(planR2C));
    CHECK_CUFFT(cufftDestroy(planC2R));
    CHECK_CUDA(cudaFree(params.d_u0));
    CHECK_CUDA(cudaFree(d_orderedInput));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaFree(d_V));

    return {elapsed_ms, result};
}

/*
 * Calculates the heat equation through sparse matrix vector multiplication y = ax.
 * Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

 * The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
 * M = (I + alpha * delta t * laplacian) * u_n, where u_n is the flattened temperature field vector.

 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
*/
MethodResult cuda_spmv(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);

    nvtxRangePushA("CUDA-SpMV: Value Init");
        const int N = grid_count(args.grid_size);
        const int n = args.grid_size;
        const int64_t entries = N + 6LL*n*n*(n-1);
        if (entries > INT_MAX) throw std::invalid_argument("SpMV grid exceeds 32-bit CSR offsets");
        const int nnz = static_cast<int>(entries);

        HeatParams params = init_heat_equation(args);
        
        // CSR Init
        int *d_csrCount, *d_csrRowOffsets, *d_csrColInd;
        double *d_csrValues;
        CHECK_CUDA(cudaMalloc(&d_csrCount, sizeof(int) * N));
        CHECK_CUDA(cudaMalloc(&d_csrRowOffsets, sizeof(int) * (N+1)));
        CHECK_CUDA(cudaMalloc(&d_csrColInd, sizeof(int) * nnz));
        CHECK_CUDA(cudaMalloc(&d_csrValues, sizeof(double) * nnz));

        // Define CSR indptr, indices, data
        int blocks = GET_BLOCKS(N);
        count_nnz_kernel<<<blocks, TPB>>>(n, d_csrCount);
        CHECK_CUDA_KERNEL();

        thrust::exclusive_scan(thrust::device, d_csrCount, d_csrCount + N, d_csrRowOffsets);
        CHECK_CUDA(cudaMemcpy(d_csrRowOffsets + N, &nnz, sizeof(int), cudaMemcpyHostToDevice));

        // M = I + (ALPHA * DT * L)
        double coeff = ALPHA * DT / (params.dx * params.dx);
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
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F
        ));
        
        double *d_inX = params.d_u0;
        double *d_outY;
        CHECK_CUDA(cudaMalloc(&d_outY, sizeof(double) * N));
        
        cusparseDnVecDescr_t vecX;
        cusparseDnVecDescr_t vecY;
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, N, d_inX, CUDA_R_64F));
        CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, N, d_outY, CUDA_R_64F));
        
        // y = alpha*M*x + beta*y
        // This becomes y = M @ u0
        double alpha = 1.0, beta = 0.0;
        size_t bufferSize = 0;
        CHECK_CUSPARSE(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matM, vecX, &beta, vecY, CUDA_R_64F,
            CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize
        ));

        void* dBuffer = NULL;
        if (bufferSize > 0)
            CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));
    nvtxRangePop();

    nvtxRangePushA("CUDA-SpMV: Warm-Up Kernel");
        CHECK_CUSPARSE(cusparseSpMV(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matM, vecX, &beta, vecY, CUDA_R_64F,
            CUSPARSE_SPMV_ALG_DEFAULT, dBuffer
        ));
        CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();

    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));
    nvtxRangePushA("CUDA-SpMV: Main Kernel");
        begin_measurement();
        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < params.num_steps; ++i) {
            CHECK_CUSPARSE(cusparseSpMV(
                handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                &alpha, matM, vecX, &beta, vecY, CUDA_R_64F,
                CUSPARSE_SPMV_ALG_DEFAULT, dBuffer
            ));

            // Each descriptor stays bound to its original allocation.
            std::swap(vecX, vecY);
            std::swap(d_inX, d_outY);
        }
        CHECK_CUDA(cudaEventRecord(end));
        CHECK_CUDA(cudaEventSynchronize(end));
        end_measurement();
    nvtxRangePop();

    float elapsed_ms;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, end));
    
    double result = get_sum(d_inX, N);
    
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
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
    
    return {elapsed_ms, result};
}

/*
 * Explicit 7-point stencil for the 3D heat equation.
 * Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.
 *
 * Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
 * Uses the 'reflect' mode as per defined Neumann boundary condition.
*/
MethodResult cuda_stencil(const ParsedArgs &args) {

    printf("\nGrid size:    [%d, %d, %d]\n\n", args.grid_size, args.grid_size, args.grid_size);
    
    nvtxRangePushA("CUDA-Stencil: Value Init");
        const int elementCount = grid_count(args.grid_size);
        HeatParams params = init_heat_equation(args);

        double coeff = ALPHA * DT / (params.dx*params.dx);
        dim3 blocks = get_3Dblocks(args.grid_size);
        
        double *dU_step;
        CHECK_CUDA(cudaMalloc(&dU_step, sizeof(double) * elementCount));

    nvtxRangePop();
        
    nvtxRangePushA("CUDA-Stencil: Warm-Up Kernel");
        stencil_kernel<<<blocks, TPB_3D>>>(params.d_u0, dU_step, args.grid_size, coeff);
        CHECK_CUDA_KERNEL();
        CHECK_CUDA(cudaDeviceSynchronize());
    nvtxRangePop();

    cudaEvent_t start, end;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&end));

    nvtxRangePushA("CUDA-Stencil: Main Kernel");
        begin_measurement();
        CHECK_CUDA(cudaEventRecord(start));
        for (int step = 0; step < params.num_steps; ++step) {
            stencil_kernel<<<blocks, TPB_3D>>>(params.d_u0, dU_step, args.grid_size, coeff);
            CHECK_CUDA_KERNEL();

            std::swap(params.d_u0, dU_step);
        }
        CHECK_CUDA(cudaEventRecord(end));
        CHECK_CUDA(cudaEventSynchronize(end));
        end_measurement();
    nvtxRangePop();

    float elapsed_ms;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, end));
    double result = get_sum(params.d_u0, elementCount);
    
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(end));
    CHECK_CUDA(cudaFree(params.d_u0));
    CHECK_CUDA(cudaFree(dU_step));

    return {elapsed_ms, result};
}
