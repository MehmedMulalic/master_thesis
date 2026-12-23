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

#define K_E   8.987551786214e9f    // https://en.wikipedia.org/wiki/Coulomb%27s_law
#define ALPHA 1.6563e-4f           // Thermal diffusivity of pure silver (99.9%) (m^2/s)
#define DT    0.0003f              // Time step (s)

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


__global__ void init_u0(float* u0, float Lx, int nx, float A, float x0, float sigma_initial) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int N = nx*nx*nx;

    if (idx >= N) return;
    
    int k = idx % nx;
    int j = (idx / nx) % nx;
    int i = idx / (nx*nx);
    
    float delta = Lx / (nx-1);
    float dx = i*delta - x0;
    float dy = j*delta - x0;
    float dz = k*delta - x0;
    
    u0[idx] = A * expf(
        -(dx*dx + dy*dy + dz*dz) /
        (2.0f * sigma_initial * sigma_initial)
    );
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
__global__ void dct_phase_correction(const cufftComplex* __restrict__ V,
                                     cufftReal* __restrict__ C,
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

    cufftComplex v = V[v_idx];
    if (use_conj) v.y = -v.y; // From (27)

    // From (19a)
    // W^{k}_{4N} = e^-jθ, where
    // θ = kπ/2N
    float s, c;
    sincospif(k / (2.0f*N), &s, &c);

    C[idx] = 2.0f * (v.x * c + v.y * s); // C[k] = 2 * real part
}

__global__ void evolution_kernel(cufftReal* __restrict__ d_C, float coeff, int n, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= elementCount) return;

    int kx = idx % n;
    d_C[idx] *= expf(coeff * (cospif((float)kx / n) - 1.0f));
}

__global__ void idct_calc_vk(const cufftReal* __restrict__ C,
                             cufftComplex* __restrict__ V,
                             int N, int batch_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    int half = (N/2) + 1;
    int max_idx = batch_size * half;
    if (idx >= max_idx) return;

    int batch_idx = idx / half;
    int k = idx % half;
    int base = batch_idx * N;

    // (C[k] - jC[N-k]) => (a - jb)
    float a = C[base + k]; // C[k]
    float b = (k == 0) ? 0.0f : C[base + (N - k)]; // C[N-k]
    
    // from (27)
    // W^{-k}_{4N} = e^jθ
    // θ = kπ/2N
    float s, c;
    sincospif(k / (2.0f*N), &s, &c);

    // from (28)
    // V[k] = 1/2 e^jθ(a - jb) => 1/2(ac + bs + j(as - bc))
    float real = 0.5f * (a*c + b*s);
    float imag = 0.5f * (a*s - b*c);
    V[idx] = make_cuFloatComplex(real, imag);
}

__global__ void reordering_kernel(const cufftReal* __restrict__ x,
                                 cufftReal* __restrict__ v,
                                 int N, int stride, int elementCount) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x; // idx = x*YZ + y*Z + z;
    if (idx >= elementCount) return;
    
    int n    = (idx / stride) % N; // n    = y
    int base = idx - (n * stride); // base = idx - y*Z = x*YZ + z
    int half = (N + 1) / 2;

    int src = (n < half) ? 2*n : 2*N - 2*n - 1;

    v[idx] = x[base + src*stride];
}

__global__ void scaling_kernel(float* data, int element_count, float scale) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;
    for (auto i = idx; i < element_count; i += stride) {
        data[i] *= scale;
    }
}

__global__ void unreordering_kernel(const cufftReal* __restrict__ v,
                                    cufftReal* __restrict__ x,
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

__global__ void fill_csr_kernel(int n, float coeff, const int* d_rowOffsets, int* d_colInd, float* d_values) {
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

        if (i > 0) { float w = (i == n-1) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i-1, j, k, w); }
        if (j > 0) { float w = (j == n-1) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i, j-1, k, w); }
        if (k > 0) { float w = (k == n-1) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i, j, k-1, w); }
        
        // M = I + alpha*dt*L = 1 - 6*coeff.
        d_colInd[pos] = idx; 
        d_values[pos] = 1.0f - 6.0f * coeff;
        pos++;
        
        if (k < n-1) { float w = (k == 0) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i, j, k+1, w); }
        if (j < n-1) { float w = (j == 0) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i, j+1, k, w); }
        if (i < n-1) { float w = (i == 0) ? 2.0f : 1.0f; WRITE_NEIGHBOR(i+1, j, k, w); }
        
        #undef WRITE_NEIGHBOR
    }
}

/*
 * DCS METHOD *
*/

__global__ void dcs_kernel(float* atoms, float* result, uint32_t particle_count, uint32_t grid_size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int total = grid_size * grid_size * grid_size;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < total; i += stride) {
        float gx = (float)(i % grid_size);
        float gy = (float)((i / grid_size) % grid_size);
        float gz = (float)(i / (grid_size*grid_size));

        float potential = 0.0f;

        for (int p = 0; p < particle_count; ++p) {
            float dx = gx - atoms[4*p + 0];
            float dy = gy - atoms[4*p + 1];
            float dz = gz - atoms[4*p + 2];
    
            float r2 = dx*dx + dy*dy + dz*dz;
            if (r2 > 0.0f) potential += atoms[4*p + 3] * rsqrtf(r2);
        }

        result[i] = K_E * potential;
    }
}

__global__ void fill_atoms(float* atoms, uint32_t n, uint32_t grid_size, uint32_t k0, uint32_t k1) {
    const uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    atom32_t a = philox_atom32(idx, grid_size, k0, k1);
    atoms[4*idx + 0] = a.x;
    atoms[4*idx + 1] = a.y;
    atoms[4*idx + 2] = a.z;
    atoms[4*idx + 3] = a.q;
}

/*
 * CG METHOD *
*/

__global__ void dot_kernel(const float* x, const float* y, float* out, int n) {
    __shared__ float sh[TPB];
    int tid    = threadIdx.x;
    int idx    = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = gridDim.x * blockDim.x;

    // Element wise multiplication
    float acc = 0.0f;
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


bool allclose(const std::vector<float>& a, const std::vector<float>& b, 
              float rtol = 1e-05, float atol = 1e-08) {
    if (a.size() != b.size()) return false;

    return std::equal(a.begin(), a.end(), b.begin(),
        [rtol, atol](float x, float y) {
            return std::abs(x - y) <= atol + rtol * std::abs(y);
        }
    );
}
