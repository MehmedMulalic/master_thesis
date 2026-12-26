#ifndef CUDA_METHOD_CUH_H_
#define CUDA_METHOD_CUH_H_

#pragma once

#include <stdio.h>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>
#include "Philox.cuh"

#define TPB 256
#define TPB_3D dim3(4, 8, 8)

#define K_E   8.987551786214e9    // https://en.wikipedia.org/wiki/Coulomb%27s_law
#define ALPHA 1.6563e-4           // Thermal diffusivity of pure silver (99.9%) (m^2/s)
#define DT    0.0003              // Time step (s)

// Checks whether the last queued kernel returned any errors
#define CHECK_CUDA_KERNEL()                                                    \
{                                                                              \
    cudaError_t err = cudaGetLastError();                                      \
    if (err != cudaSuccess) {                                                  \
        printf("Launch error: %s\n", cudaGetErrorString(err));                 \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}                                                                              \

#define CHECK_CUDA(func)                                                       \
{                                                                              \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
        printf("CUDA API failed at line %d with error: %s (%d)\n",             \
               __LINE__, cudaGetErrorString(status), status);                  \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}

#define CHECK_CUSPARSE(func)                                                   \
{                                                                              \
    cusparseStatus_t status = (func);                                          \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
        printf("CUSPARSE API failed at line %d with error: %s (%d)\n",         \
               __LINE__, cusparseGetErrorString(status), status);              \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}

#define CHECK_CUFFT(func)                                                      \
{                                                                              \
    cufftResult_t status = (func);                                             \
    if (status != CUFFT_SUCCESS) {                                             \
        printf("CUFFT API failed at line %d with error code: %d\n",            \
               __LINE__, status);                                              \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
}

#define GET_BLOCKS(size) (((size) + TPB - 1) / TPB)
#define GET_3D_BLOCKS(grid_size)                                               \
    dim3(                                                                      \
        ((grid_size) + TPB - 1) / TPB,                                         \
        ((grid_size) + TPB - 1) / TPB,                                         \
        ((grid_size) + TPB - 1) / TPB                                          \
    )

#endif


__global__ void init_u0(double *u0, double Lx, int nx, double A, double x0, double sigma_initial) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int N = nx*nx*nx;

    if (idx >= N) return;
    
    int k = idx % nx;
    int j = (idx / nx) % nx;
    int i = idx / (nx*nx);
    
    double delta = Lx / (nx-1);
    double dx = i*delta - x0;
    double dy = j*delta - x0;
    double dz = k*delta - x0;
    
    u0[idx] = A * exp(
        -(dx*dx + dy*dy + dz*dz) /
        (2.0 * sigma_initial * sigma_initial)
    );
}

/*
* 1. Generate a uniformly distributed random number.
* 2. Take its logarithm.
* 3. Divide by the total macroscopic cross-section.
* 4. Obtain the distance the neutron travels before its next collision.
*/
__global__ void neutron_kernel(const double L, const double p_scatter, const double sigma_t, const uint64_t particle_count, const uint64_t seed,
                               uint64_t* __restrict__ tally, uint64_t* __restrict__ steps) {
    uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    const uint64_t stride = gridDim.x * blockDim.x;

    uint64_t n_absorption = 0, n_reflection = 0, n_transmission = 0; // fission is excluded
    uint64_t num_steps = 0;
    uint64_t k0 = seed & 0xFFFFFFFF;
    uint64_t k1 = seed >> 32;
    
    for (; tid < particle_count; tid += stride) {
        double x = 0.0;
        double mu = 1.0;

        for (uint32_t collision = 0; ; ++collision) {
            u4_32 result = philox4x64_10(tid, collision, 0u, 0u, k0, k1);

            // Free flight
            double s = -log(uniform64(result.x)) / sigma_t; // distance
            x += mu * s;
            ++num_steps;

            // Particle transmitted or reflected?
            if (x >= L)  { ++n_transmission; break; }
            if (x < 0.0) { ++n_reflection;   break; }

            // Particle absorbed or scattered?
            if (uniform64(result.y) > p_scatter) { ++n_absorption; break;}

            mu = 2.0*uniform64(result.z) - 1.0;
        }
    }

    atomicAdd(&tally[0], n_transmission);
    atomicAdd(&tally[1], n_reflection);
    atomicAdd(&tally[2], n_absorption);
    atomicAdd(steps, num_steps);
}

template <typename T>
__global__ void stencil_kernel(const T* __restrict__ u, T* __restrict__ u_step,
                               int N, T coeff) {
    const int k = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int i = threadIdx.z + blockIdx.z * blockDim.z;

    if (i >= N || j >= N || k >= N) return;

    // Neumann BC
    const int ip = (i < N-1) ? i+1 : i;
    const int jp = (j < N-1) ? j+1 : j;
    const int kp = (k < N-1) ? k+1 : k;
    const int im = (i > 0) ? i-1 : i;
    const int jm = (j > 0) ? j-1 : j;
    const int km = (k > 0) ? k-1 : k;

    auto at = [N](int a, int b, int c) { return N*(a*N + b) + c; };

    const T center    = u[at(i, j, k)];
    const T laplacian = u[at(ip, j, k)] + u[at(im, j, k)] + 
                        u[at(i, jp, k)] + u[at(i, jm, k)] + 
                        u[at(i, j, kp)] + u[at(i, j, km)] - 
                        T(6) * center;
    
    u_step[at(i, j, k)] = center + (coeff * laplacian);
}

/*
 * SPECTRAL METHOD *
 * From Makhoul, J.'s paper "A fast cosine transform in one and two dimensions",
 * DOI: 10.1109/TASSP.1980.1163351
 * 
 * C[k] represents DCT coefficients
 * V[k] represents DFT coefficients of v(n)
 * v(n) represents ordered y(n)
 * y(n) represents the extended input signal x(n)
*/
// Complex DFT X[k] and real DCT C[k]
__global__ void dct_phase_correction(const cufftDoubleComplex* __restrict__ V,
                                     cufftDoubleReal* __restrict__ C,
                                     int N, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= elementCount) return;

    int batch_idx = idx / N;
    int k = idx % N;
    int half = (N/2) + 1;

    int v_idx;
    bool use_conj = false;
    if (k <= N / 2) {
        v_idx = (batch_idx*half) + k;
    } else {
        // From (25)
        // V[n-k] = V*[k]
        v_idx = (batch_idx*half) + N - k;
        use_conj = true;
    }

    cufftDoubleComplex v = V[v_idx];
    if (use_conj) v.y = -v.y; // From (27)

    // From (19a)
    // W^{k}_{4N} = e^-jθ, where
    // θ = kπ/2N
    double s, c;
    sincospi(k / (2.0*N), &s, &c);

    C[idx] = 2.0 * (v.x * c + v.y * s); // C[k] = 2 * real part
}

__global__ void evolution_kernel(cufftDoubleReal* __restrict__ d_C, double coeff, int n, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= elementCount) return;

    int kx = idx % n;
    d_C[idx] *= exp(coeff * (cospi((double)kx / n) - 1.0));
}

__global__ void idct_calc_vk(const cufftDoubleReal* __restrict__ C,
                             cufftDoubleComplex* __restrict__ V,
                             int N, int batch_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    int half = (N/2) + 1;
    int max_idx = batch_size * half;
    if (idx >= max_idx) return;

    int batch_idx = idx / half;
    int k = idx % half;
    int base = batch_idx * N;

    // (C[k] - jC[N-k]) => (a - jb)
    double a = C[base + k]; // C[k]
    double b = (k == 0) ? 0.0 : C[base + (N - k)]; // C[N-k]
    
    // from (27)
    // W^{-k}_{4N} = e^jθ
    // θ = kπ/2N
    double s, c;
    sincospi(k / (2.0*N), &s, &c);

    // from (28)
    // V[k] = 1/2 e^jθ(a - jb) => 1/2(ac + bs + j(as - bc))
    double real = 0.5 * (a*c + b*s);
    double imag = 0.5 * (a*s - b*c);
    V[idx] = make_cuDoubleComplex(real, imag);
}

__global__ void reordering_kernel(const cufftDoubleReal* __restrict__ x,
                                 cufftDoubleReal* __restrict__ v,
                                 int N, int stride, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x; // idx = x*YZ + y*Z + z;
    if (idx >= elementCount) return;
    
    int n    = (idx / stride) % N; // n    = y
    int base = idx - (n * stride); // base = idx - y*Z = x*YZ + z
    int half = (N + 1) / 2;

    int src = (n < half) ? 2*n : 2*N - 2*n - 1;

    v[idx] = x[base + src*stride];
}

__global__ void scaling_kernel(double *data, int element_count, double scale) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;
    for (auto i = idx; i < element_count; i += stride) {
        data[i] *= scale;
    }
}

__global__ void unreordering_kernel(const cufftDoubleReal* __restrict__ v,
                                    cufftDoubleReal* __restrict__ x,
                                    int N, int stride, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= elementCount) return;

    int n    = (idx / stride) % N;
    int base = idx - (n * stride);

    int src = (n % 2 == 0) ? n/2 : N-1 - ((n-1) / 2);

    x[idx] = v[base + src*stride];
}

/*
 * SPARSE METHOD *
*/

//! ijk should be kji
__global__ void count_nnz_kernel(int n, int* d_count) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int N = n*n*n;
    if (idx < N) {
        int i = idx % n;
        int j = (idx / n) % n;
        int k = idx / (n*n);

        int count = 1;
        if (i > 0) count++;
        if (j > 0) count++;
        if (k > 0) count++;
        if (i < n-1) count++;
        if (j < n-1) count++;
        if (k < n-1) count++;

        d_count[idx] = count;
    }
}

__global__ void fill_csr_kernel(int n, double coeff, const int* d_rowOffsets, int* d_colInd, double *d_values) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int N = n*n*n;
    if (idx < N) {
        int k = idx % n;
        int j = (idx / n) % n;
        int i = idx / (n * n);
        
        int pos = d_rowOffsets[idx];
        
        #define WRITE_NEIGHBOR(ni, nj, nk, weight) \
            d_colInd[pos] = (ni)*n*n + (nj)*n + (nk); \
            d_values[pos] = weight * coeff; \
            pos++;

        if (i > 0) { double w = (i == n-1) ? 2.0 : 1.0; WRITE_NEIGHBOR(i-1, j, k, w); }
        if (j > 0) { double w = (j == n-1) ? 2.0 : 1.0; WRITE_NEIGHBOR(i, j-1, k, w); }
        if (k > 0) { double w = (k == n-1) ? 2.0 : 1.0; WRITE_NEIGHBOR(i, j, k-1, w); }
        
        // M = I + alpha*dt*L = 1 - 6*coeff.
        d_colInd[pos] = idx; 
        d_values[pos] = 1.0 - 6.0 * coeff;
        pos++;
        
        if (k < n-1) { double w = (k == 0) ? 2.0 : 1.0; WRITE_NEIGHBOR(i, j, k+1, w); }
        if (j < n-1) { double w = (j == 0) ? 2.0 : 1.0; WRITE_NEIGHBOR(i, j+1, k, w); }
        if (i < n-1) { double w = (i == 0) ? 2.0 : 1.0; WRITE_NEIGHBOR(i+1, j, k, w); }
        
        #undef WRITE_NEIGHBOR
    }
}

/*
 * DCS METHOD *
*/

__global__ void dcs_kernel(double *atoms, double *result, uint32_t particle_count, uint32_t grid_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int total = grid_size * grid_size * grid_size;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total; i += stride) {
        double gx = (double)(i % grid_size);
        double gy = (double)((i / grid_size) % grid_size);
        double gz = (double)(i / (grid_size*grid_size));

        double potential = 0.0;

        for (int p = 0; p < particle_count; ++p) {
            double dx = gx - atoms[4*p + 0];
            double dy = gy - atoms[4*p + 1];
            double dz = gz - atoms[4*p + 2];
    
            double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > 0.0) potential += atoms[4*p + 3] * rsqrt(r2);
        }

        result[i] = K_E * potential;
    }
}

__global__ void fill_atoms(double *atoms, uint64_t n, uint64_t grid_size, uint64_t k0, uint64_t k1) {
    const uint64_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    atom64_t a = philox_atom64(idx, grid_size, k0, k1);
    atoms[4*idx + 0] = a.x;
    atoms[4*idx + 1] = a.y;
    atoms[4*idx + 2] = a.z;
    atoms[4*idx + 3] = a.q;
}

/*
 * CG METHOD *
*/

__global__ void dot_kernel(const double *x, const double *y, double *out, int n) {
    __shared__ double sh[TPB];
    int tid    = threadIdx.x;
    int idx    = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    // Element wise multiplication
    double acc = 0.0;
    for (; idx < n; idx += stride) acc += x[idx] * y[idx];
    sh[tid] = acc;
    __syncthreads();

    // Sum reduction (tree-based approach)
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (tid < s)
            sh[tid] += sh[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        out[blockIdx.x] = sh[0];
}
