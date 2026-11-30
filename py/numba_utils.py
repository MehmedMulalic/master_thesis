"""
This module is explicitly defined for single-point precision float32.
It defines functions to mimic NumPy's syntax.
"""

from numba import cuda, float32, float64
from numba.cuda.cudadrv.devicearray import DeviceNDArray
from scipy.sparse import dia_matrix
from numba_config import *
import numpy as np
import math

@cuda.jit
def arange_kernel(stop, out):
    i = cuda.grid(1) # type: ignore
    if i < stop:
        out[i] = i

@cuda.jit
def axpy_kernel(a, x, y, out):
    i = cuda.grid(1) # type: ignore
    if i < out.size:
        out[i] = a * x[i] + y[i]

@cuda.jit
def compute_k_squared_kernel(KX, KY, KZ, dx, out):
    i, j, k = cuda.grid(3) # type: ignore

    if i < out.shape[0] and j < out.shape[1] and k < out.shape[2]:
        out[i, j, k] = (
            float32(2.0) * (math.cos(KX[i, j, k]) - float32(1.0)) / (dx**2) +
            float32(2.0) * (math.cos(KY[i, j, k]) - float32(1.0)) / (dx**2) +
            float32(2.0) * (math.cos(KZ[i, j, k]) - float32(1.0)) / (dx**2)
        )

@cuda.jit
def dot_kernel32(x, y, out):
    sh     = cuda.shared.array(TPB, float32)
    tid    = cuda.threadIdx.x
    i      = cuda.grid(1) # type: ignore
    stride = cuda.gridsize(1)

    # Element wise multiplication
    acc = float32(0.0)
    while i < x.size:
        acc += x[i] * y[i]
        i += stride
    sh[tid] = acc
    cuda.syncthreads()

    # Sum reduction (tree-based approach)
    s = cuda.blockDim.x // 2
    while s > 0:
        if tid < s:
            sh[tid] += sh[tid + s]
        cuda.syncthreads()
        s //= 2

    if tid == 0:
        cuda.atomic.add(out, 0.0, sh[0])

@cuda.jit
def dot_kernel64(x, y, out):
    sh     = cuda.shared.array(TPB, float64)
    tid    = cuda.threadIdx.x
    i      = cuda.grid(1) # type: ignore
    stride = cuda.gridsize(1)

    # Element wise multiplication
    acc = 0.0
    while i < x.size:
        acc += x[i] * y[i]
        i += stride
    sh[tid] = acc
    cuda.syncthreads()

    # Sum reduction (tree-based approach)
    s = cuda.blockDim.x // 2
    while s > 0:
        if tid < s:
            sh[tid] += sh[tid + s]
        cuda.syncthreads()
        s //= 2

    if tid == 0:
        cuda.atomic.add(out, 0.0, sh[0])

@cuda.jit
def fused_arange_scaled_kernel(N, scale, out):
    i = cuda.grid(1) # type: ignore
    if i < N:
        out[i] = i * scale   

@cuda.jit
def init_gaussian_kernel(X, Y, Z, u0, A, x0, sigma_initial):
    i, j, k = cuda.grid(3) # type: ignore
    if i < X.shape[0] and j < X.shape[1] and k < X.shape[2]:
        dx = X[i, j, k] - x0
        dy = Y[i, j, k] - x0
        dz = Z[i, j, k] - x0

        u0[i, j, k] = A * math.exp( -(dx**2 + dy**2 + dz**2) / (float32(2.0) * sigma_initial**2))    

@cuda.jit
def linspace_kernel(start, stop, num, out):
    i = cuda.grid(1) # type: ignore
    if i < num:
        delta = (stop - start) / (num-1)
        out[i] = start + (delta*i)

@cuda.jit
def meshgrid_3d_kernel(x, y, z, X, Y, Z):
    i, j, k = cuda.grid(3) # type: ignore
    if i < x.size and j < y.size and k < z.size:
        X[i, j, k] = x[i]
        Y[i, j, k] = y[j]
        Z[i, j, k] = z[k]

@cuda.jit
def spmv_csr(indptr, indices, data, x, y):
    i = cuda.grid(1) # type: ignore
    if i < y.size:
        acc = 0.0
        for j in range(indptr[i], indptr[i + 1]):
            acc += data[j] * x[indices[j]]

        y[i] = acc


def calculate_bpg(
    shape: int | tuple[int, ...],
    tpb: int | tuple[int, ...]
) -> tuple[int, ...]:
    if isinstance(shape, int):
        shape = (shape,)

    if isinstance(tpb, int):
        tpb = (tpb,)

    return tuple(math.ceil(s / t) for s, t in zip(shape, tpb))

def arange(stop):
    d_out = cuda.device_array(stop, dtype=np.float32)
    bpg = calculate_bpg(stop, TPB)
    arange_kernel[bpg, TPB](stop, d_out)

    return d_out

def axpy(a: float, x, y, dtype):
    x_out = cuda.to_device(x)
    y_out = cuda.to_device(y)
    d_out = cuda.device_array(y.size, dtype=dtype)
    
    bpg = calculate_bpg(y.shape, TPB)
    axpy_kernel[bpg, TPB](a, x_out, y_out, d_out)

    return d_out.copy_to_host()

def compute_k_squared(KX, KY, KZ, dx):
    d_out = cuda.device_array(KX.shape, dtype=np.float32)
    bpg = calculate_bpg(KX.shape, TPB_3D)
    compute_k_squared_kernel[bpg, TPB_3D](KX, KY, KZ, dx, d_out)

    return d_out

def dot(A, B, dtype):
    """
    The dot product can be defined naively through two kernels:
        1. Element multiplication kernel. O(3N) : out[i] = a[i] * b[i]; 0 <= i < N.
        2. Sum reduction. O(N): sum += out[i]; 0 <= i < N.

    The naive kernel would be O(4N) which can be reduced to O(2N) by fusing both steps,
    element multiplication is accumulated instead of written to global memory.

    Further utilizations:
        1. Grid-strided loop.
        2. Tree reduction in shared memory.
        3. One atomic add per block.
    
    The dot product kernel took inspiration from the following websites [Access date: 18.11.2026]:
    https://doc.sling.si/en/workshops/programming-gpu-cuda/04-programming/03-dotprod/#dot-product-optimized-usage-of-shared-memory-and-reduction
    https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
    """

    A_out = cuda.to_device(A.reshape(-1))
    B_out = cuda.to_device(B.reshape(-1))
    d_out = cuda.to_device(np.zeros(1, dtype=dtype))
    
    bpg = calculate_bpg(A.shape, TPB)
    if dtype == np.float32: dot_kernel32[bpg, TPB](A_out, B_out, d_out)
    elif dtype == np.float64: dot_kernel64[bpg, TPB](A_out, B_out, d_out)
    else: return TypeError("Unknown data type. Please retry with either np.float32 or np.float64")

    return d_out.copy_to_host()[0]

def fused_arange_scaled(N, scale):
    """Fused function which mimics `np.arange(N) * scale` on the GPU."""
    
    d_out = cuda.device_array(N, dtype=np.float32)
    bpg = calculate_bpg(N, TPB)
    fused_arange_scaled_kernel[bpg, TPB](N, scale, d_out)
    
    return d_out

def init_gaussian(X, Y, Z, A, x0, sigma_initial):
    """Defines the Gaussian initial condition u0. Assumes x0 = y0 = z0"""
    
    u0 = cuda.device_array(X.shape, dtype=np.float32)
    bpg = calculate_bpg(X.shape, TPB_3D)
    init_gaussian_kernel[bpg, TPB_3D](X, Y, Z, u0, A, x0, sigma_initial)

    return u0

def linspace(start, stop, num):
    """ nesto ovako
    Pure Numba essentially creates kernels to replace CuPy, meaning that for simple constructs
    like linspace or arrange, Numba has to define kernels to replace CuPy.
    The most optimal scenario here is to use both Numba and CuPy to allow lower-level management
    alongside simplified functions for defining device-side data.
    """

    d_out = cuda.device_array(num, dtype=np.float32)
    bpg = calculate_bpg(num, TPB)
    linspace_kernel[bpg, TPB](start, stop, num, d_out)
    
    return d_out

def meshgrid_3d(x, y, z):
    output_shape = (x.size, y.size, z.size)
    X_out = cuda.device_array(output_shape, dtype=np.float32)
    Y_out = cuda.device_array(output_shape, dtype=np.float32)
    Z_out = cuda.device_array(output_shape, dtype=np.float32)

    bpg = calculate_bpg(output_shape, TPB_3D)
    meshgrid_3d_kernel[bpg, TPB_3D](x, y, z, X_out, Y_out, Z_out)

    return X_out, Y_out, Z_out

def spmv(A: dia_matrix, x, dtype):
    indptr = cuda.to_device(A.indptr)
    indices = cuda.to_device(A.indices)
    data = cuda.to_device(A.data)
    x_out = cuda.to_device(x)
    d_out = cuda.device_array(A.shape[0], dtype=dtype)
    
    bpg = calculate_bpg(A.shape, TPB)
    spmv_csr[bpg, TPB](indptr, indices, data, x_out, d_out)

    return d_out.copy_to_host()

# def init_sparse_laplacian_array(n: int, dx: float, tpb: tuple[int, ...]):
#     @cuda.jit("void(float32[:]), void(float32[:]), void(float32[:])")
#     def kernel(lower, middle, upper):
#         i = cuda.grid(1) # type: ignore

#         if i < middle.size:
#             middle[i] = float32(-2.0)

#         if i < lower.size:
#             lower[i]  = float32(1.0)
#             upper[i]  = float32(1.0)

#         if i == lower.size-1:
#             lower[i] = float32(2.0)

#         if i == 0:
#             upper[i] = float32(2.0)
        
        
#     lower  = cuda.device_array(n-1, dtype=np.float32)
#     middle = cuda.device_array(n, dtype=np.float32)
#     upper  = cuda.device_array(n-1, dtype=np.float32)

#     bpg = calculate_bpg()
#     kernel[bpg, tpb](lower, middle, upper)
        
#     return 0