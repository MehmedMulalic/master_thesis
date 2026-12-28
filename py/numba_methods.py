#TODO: ispricaj kako je pegla debugging raditi u numba jer nema dobar type hinting
import os
os.environ["NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS"] = "0"

import warnings
from numba.core.errors import NumbaPerformanceWarning
warnings.simplefilter("ignore", category=NumbaPerformanceWarning)

from numba import cuda
from numba.cuda.cudadrv.devicearray import DeviceNDArray
from exceptions import StabilityException, ConvergenceException
from numba_config import *
import numpy as np
import cupy as cp
import math
import nvtx
import numba_utils as nu

INTEGER_TYPE_ALIAS = np.int64
K_E    = 8.987551786214e9   # https://en.wikipedia.org/wiki/Coulomb%27s_law
ALPHA  = 1.6563e-4          # Thermal diffusivity of pure silver (99.9%) (m^2/s)
DT     = 0.0003             # Time step (s)

@cuda.jit(device=True, inline=True)
def mul_high(a: np.uint64, b: np.uint64):
    MASK = np.uint64(0xFFFFFFFF)
    al, ah = a & MASK, a >> 32
    bl, bh = b & MASK, b >> 32
    t = ah * bl + ((al * bl) >> 32)
    return ah * bh + (t >> 32) + ((al * bh + (t & MASK)) >> 32)

@cuda.jit(device=True)
def philox4x64_10(c0: np.uint64, c1: np.uint64, c2: np.uint64, c3: np.uint64, seed: np.uint64):
    M0, M1 = np.uint64(0xD2E7470EE14C6C93), np.uint64(0xCA5A826395121157)
    W0, W1 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBB67AE8584CAA73B)
    k0, k1 = seed, np.uint64(0)

    for _ in range(10):
        c0, c1, c2, c3 = (mul_high(M1, c2) ^ c1 ^ k0, M1 * c2,
                          mul_high(M0, c0) ^ c3 ^ k1, M0 * c0)
        k0 += W0
        k1 += W1
        
    return c0, c1, c2, c3

@cuda.jit(device=True, inline=True)
def uniform64(x: np.uint64):
    return np.float64(x >> 11) * 2.0**-53

@cuda.jit
def fill_atoms(atoms, n, grid_size, seed: np.uint64):
    i = cuda.grid(1)
    if i < n:
        a, b, c, d = philox4x64_10(np.uint64(i), np.uint64(0), np.uint64(0), np.uint64(0), seed)
        range = np.uint64(grid_size + 1)

        atoms[i, 0] = mul_high(a, range)
        atoms[i, 1] = mul_high(b, range)
        atoms[i, 2] = mul_high(c, range)
        atoms[i, 3] = uniform64(d)*1e-5 - 5e-6

def get_blocks(N):
    return (N + TPB - 1) // TPB

def init_heat_equation(args, stability=True) -> tuple[DeviceNDArray, float, int]:
    """
    Defines inital values for numerical methods which solve the heat equation.
    Assumes x0 = y0 = z0 and equal grid spacing dx = dy = dz.

    Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
    """
    A = 100.0                       # Peak temperature (°C)
    sigma_initial = 0.2             # Initial width (metres)

    x0 = 0.5                        # Center
    Lx = Ly = Lz = 1.0              # Domain limit (metres)
    nx = ny = nz = args.grid_size

    dx = Lx / (nx - 1)              # Grid spacing
    steps = 60.0 * args.t_final / DT
    if not 0.5 <= steps < 2**31 - 0.5:
        raise ValueError("--t-final must yield between 1 and 2147483647 time steps")

    num_steps = int(steps + 0.5)
    print(f"Simulation duration: {args.t_final} min ({num_steps} steps)\n")

    # Stability
    r = ALPHA * DT / dx**2
    if (r > 1/6) and stability:
        raise StabilityException(f"Unstable simulation; must be below 0.167. Current r: {r}")

    x = nu.linspace(0.0, Lx, nx)
    y = nu.linspace(0.0, Ly, ny)
    z = nu.linspace(0.0, Lz, nz)
    X, Y, Z = nu.meshgrid_3d(x, y, z)

    # Initial condition (Gaussian bump)
    u0 = nu.init_gaussian(X, Y, Z, A, x0, sigma_initial)

    return u0, dx, num_steps


def numba_monte_carlo(args, kernel_start_event):
    """
    Monte Carlo
    """

    print()
    
    @cuda.jit
    def kernel(tally, steps, n, width, scatter, sigma_t, seed):
        tid = cuda.grid(1) # type: ignore
        stride = cuda.gridDim.x * cuda.blockDim.x
        n_transmission = n_reflection = n_absorption = num_steps = np.uint64(0) # fission is excluded

        while tid < n:
            x, mu = 0.0, 1.0
            collision = np.uint64(0)

            while True:
                a, b, c, _ = philox4x64_10(np.uint64(tid), collision, 0, 0, seed)

                # Free flight
                s = (-math.log(1.0 - uniform64(a)) / sigma_t)
                x += mu * s
                num_steps += 1

                # Particle transmitted or reflected?
                if x >= width:
                    n_transmission =+ 1
                    break
                elif x < 0.0:
                    n_reflection += 1
                    break

                # Particle absorbed or scattered?
                elif uniform64(b) >= scatter:
                    n_absorption += 1
                    break

                mu = 2.0 * uniform64(c) - 1.0
                collision += 1
            tid += stride
                
        cuda.atomic.add(tally, 0, n_transmission)
        cuda.atomic.add(tally, 1, n_reflection)
        cuda.atomic.add(tally, 2, n_absorption)
        cuda.atomic.add(steps, 0, num_steps)

    n = args.particle_count
    zeros = np.zeros(3, dtype=np.uint64)
    tally = cuda.to_device(zeros)
    steps = cuda.to_device(np.array(0, dtype=np.uint64))
    params = tally, steps, n, args.domain, args.p_scatter, args.sigma_t, np.uint64(args.seed)
    blocks = get_blocks(n)

    with nvtx.annotate("Numba-MC: Warm-Up Kernel"):
        kernel[blocks, TPB](*params)
    tally.copy_to_device(zeros)
    steps.copy_to_device(np.array(0, dtype=np.uint64))

    start, end = cuda.event(), cuda.event()    
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-MC: Main Kernel"):
        kernel[blocks, TPB](*params)

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = tally.copy_to_host()

    return elapsed, sum_total

def numba_conjugate_gradient(args, kernel_start_event):
    """
    Implementation which uses Conjugate Gradient to solve -d^2u/dx^2 = sin(pi * x) with
    Dirichlet boundary conditions, u(0) = u(1) = 0, whose exact solution is known to be u = sin(pi*x) / pi**2.

    The CG algorithm is queued by the host to be computed on the GPU through smaller mathematical kernels
    such as axpy, spmv, and dot product. The host defines initial values and calculates the actual
    CG algorithm but the internal computation (dot product, GEMM/GEMV) is done by the GPU.
    
    The algorithm utilizes SciPy's sparse matrices.
    
    Initial x is set exclusively to 0. Uses double precision float64 in order to achieve convergence tolerance.
    The algorithm is defined through the following steps:
    1. Build the sparse Laplacian matrix A
    2. Calculate the right-hand-side vector b = sin(pi * x)
    3. Apply CG to solve A*x = b until convergence
    """

    from scipy.sparse import diags as sparse_diags

    print("")
    print(f"Problem size N           :    {args.N:>10,}")
    print(f"Maximum iteration count  :    {args.maxiter:>10,}")
    print(f"Problem tolerance        :    {args.tol:>10g}\n")

    def cg(A, b, rtol=1e-10, atol=0., maxiter=200, warmup=False):
        b_squared = nu.dot(b, b)
        x = np.zeros_like(b)

        r = b - (nu.spmv(A, x))
        p = np.copy(r)

        r_old = nu.dot(r, r)

        # |r| <= max(rtol * |b|, atol) === |r|^2 <= max(rtol^2 * |b|^2, atol)
        threshold = max(rtol**2 * b_squared, atol**2)
        if r_old <= threshold:
            return x

        for _ in range(maxiter):
            Ap = nu.spmv(A, p)
            direction = nu.dot(p, Ap)
            if not np.isfinite(direction) or direction <= 0:
                raise ConvergenceException("Invalid CG search direction")
            alpha = r_old / direction

            x = nu.axpy(alpha, p, x)
            r = nu.axpy(-alpha, Ap, r)

            r_new = nu.dot(r, r)
            if r_new <= threshold:
                return x

            beta = r_new / r_old
            p = nu.axpy(beta, p, r)

            r_old = r_new

        if warmup:
            return x
        raise ConvergenceException(f"CG did not converge after {maxiter} iterations")

    # Laplacian representation with spacing h
    # -d^2u/dx^2 = -u[i-1] + 2u[i] - u[i+1], thus off-diagonals are -1 and diagonals are 2
    h = 1.0 / (args.N + 1)
    main_diag = 2.0 * np.ones(args.N)
    off_diag = -1.0 * np.ones(args.N - 1)
    
    # A = -d^2/dx^2; Au = -d^2u/dx^2
    A = sparse_diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csr")
    A /= (h**2)

    # Grid skips the 0 boundary values
    # Au = sin(pi * x); b = sin(pi * x); Au = b
    grid = np.linspace(0.0, 1.0, args.N + 2)[1:-1]
    b = np.sin(np.pi * grid)

    with nvtx.annotate("Numba-CG: Warm-Up Kernel"):
        _ = cg(A, b, rtol=args.tol, maxiter=1, warmup=True)

    start, end = cuda.event(), cuda.event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-CG: Main Kernel"):
        u = cg(A, b, rtol=args.tol, maxiter=args.maxiter)
    
    end.record()
    end.synchronize()

    residual = np.linalg.norm(b - A@u) / np.linalg.norm(b)
    if not np.isfinite(residual) or residual > args.tol:
        raise ConvergenceException(f"CG relative residual {residual} exceeds tolerance {args.tol}")

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(cp.asarray(u)).item()

    return elapsed, sum_total

def numba_dcs(args, kernel_start_event):
    """
    Implementation of the Direct Coulomb Summation.

    Defines atoms as an array of [x, y, z, q] where x, y, z are the position and q is the charge.
    1. Sample random atom values
    2. Calculate U = k_e * (Ei qi/ri)
    """

    print("")
    print(f"Grid size:              [{args.grid_size}, {args.grid_size}, {args.grid_size}]")
    print(f"Amount of particles:    {args.particle_count}")
    
    @cuda.jit
    def kernel(d_atoms, result, particle_count, grid_size, k_e):
        idx = cuda.grid(1) # type: ignore
        if idx >= result.size: return

        gx = idx % grid_size
        gy = (idx // grid_size) % grid_size
        gz = idx // (grid_size * grid_size)

        potential = 0.0

        for i in range(particle_count):
            dx = gx - d_atoms[i, 0]
            dy = gy - d_atoms[i, 1]
            dz = gz - d_atoms[i, 2]

            r2 = dx*dx + dy*dy + dz*dz
            if r2 > 0.0:
                r = math.sqrt(r2)
                potential += d_atoms[i, 3] / r

        result[idx] = k_e * potential


    with nvtx.annotate("Numba-DCS: Value Init"):
        d_atoms = cuda.device_array((args.particle_count, 4), dtype=FLOAT_TYPE_ALIAS)
        d_output = cuda.device_array(args.grid_size**3, dtype=FLOAT_TYPE_ALIAS)
        blocks = get_blocks(args.grid_size**3)
        fill_atoms[get_blocks(args.particle_count), TPB](d_atoms, args.particle_count, args.grid_size, np.uint64(args.seed))

    with nvtx.annotate("Numba-DCS: Warm-Up Kernel"):
        kernel[blocks, TPB](d_atoms, d_output, args.particle_count, args.grid_size, K_E)
        cuda.synchronize()

    start, end = cuda.event(), cuda.event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-DCS: Main Kernel"):
        kernel[blocks, TPB](d_atoms, d_output, args.particle_count, args.grid_size, K_E)

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(cp.asarray(d_output)).item()

    return elapsed, sum_total

def numba_spectral(args, kernel_start_event): #* DONE
    """
    Solve the 3D heat equation using spectral evolution.
    Uses DCT-II for Neumann boundary conditions.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    Stability is unconditionally stable for this numerical method.

    1. Transform the initial temperature field to frequency space
    2. Evolve the frequency modes over time
    3. Transform back to the spatial domain
    """

    from cupyx.scipy.fft import dctn, idctn

    print("")
    print(f"Grid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    @cuda.jit
    def compute_evolution_operator(k_squared, evolution_operator, alpha, t):
        i, j, k = cuda.grid(3) # type: ignore

        if (i < k_squared.shape[0] and
            j < k_squared.shape[1] and
            k < k_squared.shape[2]):

            evolution_operator[i, j, k] = math.exp(alpha * k_squared[i, j, k] * t)

    @cuda.jit
    def evolve_kernel(u_hat, evolution_operator):
        i = cuda.grid(1) # type: ignore
        if i < u_hat.size:
            u_hat[i] *= evolution_operator[i]

    def kernel(u, k_squared, num_steps, bpg_3d):
        u_hat = dctn(u)
        evolution_operator = cuda.device_array(k_squared.shape, dtype=FLOAT_TYPE_ALIAS)
        compute_evolution_operator[bpg_3d, TPB_3D](k_squared, evolution_operator, ALPHA, DT*num_steps)

        u_hat_flat = u_hat.ravel()
        evolution_flat = evolution_operator.ravel()

        bpg = nu.calculate_bpg(u_hat_flat.size, TPB)
        evolve_kernel[bpg, TPB](u_hat_flat, evolution_flat)

        return idctn(u_hat).real


    with nvtx.annotate("Numba-Spectral: Value Init"):
        u0, dx, num_steps = init_heat_equation(args, stability=False)
        u0 = cp.asarray(u0)
        N = args.grid_size

        # Frequency grid
        kx = nu.fused_arange_scaled(N, np.pi / N)
        ky = nu.fused_arange_scaled(N, np.pi / N)
        kz = nu.fused_arange_scaled(N, np.pi / N)
        KX, KY, KZ = nu.meshgrid_3d(kx, ky, kz)
        
        # Eigenvalues for Neumann BC
        k_squared = nu.compute_k_squared(KX, KY, KZ, dx)
        bpg_3d = nu.calculate_bpg(k_squared.shape, TPB_3D)

    with nvtx.annotate("Numba-Spectral: Warm-Up Kernel"):
        kernel(u0, k_squared, 1, bpg_3d)

    start, end = cuda.event(), cuda.event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-Spectral: Main Kernel"):
        u_final = kernel(u0, k_squared, num_steps, bpg_3d)

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(u_final).item()

    return elapsed, sum_total

def numba_spmv(args, kernel_start_event):
    """
    Calculates the heat equation via CSR sparse matrix vector multiplication y = ax.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
    M = I + (alpha * delta t * laplacian.)

    Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
    """

    print(f"\nGrid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]")

    @cuda.jit
    def count_nnz_kernel(n, d_counts):
        idx = cuda.grid(1) # type: ignore
        N = n*n*n
        if idx < N:
            k = idx % n
            j = (idx // n) % n
            i = idx // (n*n)

            count = 1 # diagonal
            if i > 0: count += 1
            if j > 0: count += 1
            if k > 0: count += 1
            if (i < n-1): count += 1
            if (j < n-1): count += 1
            if (k < n-1): count += 1

            d_counts[idx] = count

    @cuda.jit
    def fill_csr_kernel(n, d_rowOffsets, d_colInd, d_values, coeff):
        idx = cuda.grid(1) # type: ignore
        N = n*n*n
        if idx < N:
            k = idx % n
            j = (idx // n) % n
            i = idx // (n*n)

            pos = d_rowOffsets[idx]

            if i > 0:
                d_colInd[pos] = idx - (n*n) # (ni-1)n^2 + njn + nk = idx - n^2
                d_values[pos] = (2.0 if i == n-1 else 1.0) * coeff
                pos += 1
            if j > 0:
                d_colInd[pos] = idx - n
                d_values[pos] = (2.0 if j == n-1 else 1.0) * coeff
                pos += 1
            if k > 0:
                d_colInd[pos] = idx - 1
                d_values[pos] = (2.0 if k == n-1 else 1.0) * coeff
                pos += 1

            d_colInd[pos] = idx
            d_values[pos] = 1.0 - 6.0*coeff
            pos += 1

            if k < n-1:
                d_colInd[pos] = idx + 1
                d_values[pos] = (2.0 if k == 0 else 1.0) * coeff
                pos += 1
            if j < n-1:
                d_colInd[pos] = idx + n
                d_values[pos] = (2.0 if j == 0 else 1.0) * coeff
                pos += 1
            if i < n-1:
                d_colInd[pos] = idx + (n*n)
                d_values[pos] = (2.0 if i == 0 else 1.0) * coeff
                pos += 1

    def init_sparse_laplacian_array(n, coeff):
        """M = I + alpha*dt*L"""
        N = n**3
        blocks = get_blocks(N)

        d_counts = cuda.device_array(N, dtype=np.int32)
        count_nnz_kernel[blocks, TPB](n, d_counts)
        d_counts = cp.asarray(d_counts)

        d_rowOffset = cp.zeros(N+1, dtype=np.int32)
        cp.cumsum(d_counts, dtype=np.int32, out=d_rowOffset[1:])
        nnz = int(d_rowOffset[-1])
        d_rowOffset = cuda.as_cuda_array(d_rowOffset)

        d_colInd = cuda.device_array(nnz, dtype=np.int32)
        d_values = cuda.device_array(nnz, dtype=FLOAT_TYPE_ALIAS)
        fill_csr_kernel[blocks, TPB](n, d_rowOffset, d_colInd, d_values, coeff)

        return d_values, d_colInd, d_rowOffset

    @cuda.jit
    def kernel(d_values, d_colInd, d_rowOffset, x, y):
        i = cuda.grid(1) # type: ignore
        if i < y.shape[0]:
            acc = 0.0
            for j in range(d_rowOffset[i], d_rowOffset[i+1]):
                acc += d_values[j] * x[d_colInd[j]]

            y[i] = acc


    with nvtx.annotate("Numba-SpMV: Value Init"):
        n = args.grid_size
        if n**3 + 6 * n**2 * (n - 1) > np.iinfo(np.int32).max:
            raise ValueError("SpMV grid exceeds 32-bit CSR offsets")

        u0, dx, num_steps = init_heat_equation(args)
        coeff = ALPHA*DT / dx**2
        d_values, d_colInd, d_rowOffset = init_sparse_laplacian_array(n, coeff)

        a = u0.reshape(u0.size)
        b = cuda.device_array_like(a)
        blocks = get_blocks(a.size)

    with nvtx.annotate("Numba-SpMV: Warm-Up Kernel"):
        kernel[blocks, TPB](d_values, d_colInd, d_rowOffset, a, b)
        cuda.synchronize()

    start, end = cuda.event(), cuda.event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-SpMV: Main Kernel"):
        for _ in range(num_steps):
            kernel[blocks, TPB](d_values, d_colInd, d_rowOffset, a, b)
            a, b = b, a

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(cp.asarray(a)).item()

    return elapsed, sum_total

def numba_stencil(args, kernel_start_event):
    """
    Explicit 7-point stencil for the 3D heat equation.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    This implementation defines an explicit stencil kernel instead of defining a laplacian kernel and
    convolving the heat matrix. This is possible due to Numba's access to thread-level management.

    Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
    Uses the 'reflect' mode as per defined Neumann boundary condition.
    """

    print("")
    print(f"Grid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    @cuda.jit
    def kernel(u, u_step, N, coeff):
        k, j, i = cuda.grid(3) # type: ignore

        if i >= N or j >= N or k >= N: return

        # Neumann BC
        ip = i+1 if i < N-1 else i
        jp = j+1 if j < N-1 else j
        kp = k+1 if k < N-1 else k
        im = i-1 if i > 0 else i
        jm = j-1 if j > 0 else j
        km = k-1 if k > 0 else k

        center = u[i, j, k]
        laplacian = (u[ip, j, k] + u[im, j, k] +
                     u[i, jp, k] + u[i, jm, k] +
                     u[i, j, kp] + u[i, j, km] - 6.0 * center)
        
        u_step[i, j, k] = center + coeff*laplacian


    with nvtx.annotate("Numba-Stencil: Value Init"):
        u, dx, num_steps = init_heat_equation(args)
        N = u.shape[0]
        coeff = ALPHA * DT / (dx**2)
        u_step = cuda.device_array(u.shape, dtype=u.dtype)
        bpg = nu.calculate_bpg(u.shape, TPB_3D)

    with nvtx.annotate("Numba-Stencil: Warm-Up Kernel"):
        kernel[bpg, TPB_3D](u, u_step, N, coeff)
        cuda.synchronize()

    start, end = cuda.event(), cuda.event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-Stencil: Main Kernel"):
        for _ in range(num_steps):
            kernel[bpg, TPB_3D](u, u_step, N, coeff)
            u, u_step = u_step, u

    end.record()
    end.synchronize()

    cp_u = cp.asarray(u)
    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(cp_u).item()

    return elapsed, sum_total


if __name__ == "__main__":
    raise SystemExit(
        "ERROR: this module is not intended to be executed directly.\n"
        "Please run solver.py instead."
    )
