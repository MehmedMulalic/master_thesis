#TODO: ispricaj kako je pegla debugging raditi u numba jer nema dobar type hinting
import os
os.environ["NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS"] = "0"

import warnings
from numba.core.errors import NumbaPerformanceWarning
warnings.simplefilter("ignore", category=NumbaPerformanceWarning)

from numba import cuda, float32
from numba.cuda.cudadrv.devicearray import DeviceNDArray
from exceptions import StabilityException, ConvergenceException
from numba_config import *
import numpy as np
import cupy as cp
import math
import nvtx
import numba_utils as nu

TYPE_ALIAS = np.float32
CG_TYPE_ALIAS = np.float64

INTEGER_TYPE = {
    np.float16: np.int16,
    np.float32: np.int32,
    np.float64: np.int64
}[TYPE_ALIAS]

SIZEOF_TYPE = {
    np.float32: 4,
    np.float64: 8
}[TYPE_ALIAS]

K_E    = 8.987551786214e9   # https://en.wikipedia.org/wiki/Coulomb%27s_law
ALPHA  = 1.6563e-4          # Thermal diffusivity of pure silver (99.9%) (m^2/s)
DT     = 0.0003             # Time step (s)

def _init_heat_equation(args, stability=True) -> tuple[DeviceNDArray, float, int]:
    """
    Defines inital values for numerical methods which solve the heat equation.
    Assumes x0 = y0 = z0.

    Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
    """
    A = 100.0                       # Peak temperature (°C)
    sigma_initial = 0.2             # Initial width (m)

    x0 = 0.5                        # Center
    Lx = Ly = Lz = 1.0              # Domain limit (metres)
    nx = ny = nz = args.grid_size

    dx = Lx / (nx - 1)              # x spacing (we assume dx=dy=dz in this case)
    t = round(60 * args.t_final)    # Final time step (s)
    num_steps = round(t / DT)

    print(f"Simulation duration : {t} seconds\n")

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
    Monte Carlo integration of the Gaussian integral.
    The theoretical value should converge to pi ** (d / 2) as N approaches infinity.

    1. Draw samples
    2. Normalization
    3. Evaluate f(x_i)
    4. MC estimator through the following steps:
        - atomic reduction of the sum of f(x_i),
        - D2H transfer of the sum
        - dividing by N on the host to get the mean
    """
    from numba.cuda.random import (
        create_xoroshiro128p_states,
        xoroshiro128p_uniform_float32
    )

    @cuda.jit
    def kernel(rng_states, bound, N, total):
        tid = cuda.grid(1)
        acc = 0.0
        for _ in range(tid, N, cuda.gridsize(1)):
            sq = 0.0
            for _ in range(d):
                # Bound from [-bound, bound)
                # defined as x * (up - lb) + lb
                x = xoroshiro128p_uniform_float32(rng_states, tid)
                x = x * (2 * bound) - bound
                sq += x * x

            acc += math.exp(-sq)
        cuda.atomic.add(total, 0, acc)

    rng_states = create_xoroshiro128p_states(BPG*TPB, seed=42)
    f_vals_sum = cuda.to_device(np.zeros(1, dtype=np.float32))

    # Warm up
    kernel[BPG, TPB](rng_states, args.bound, args.N, f_vals_sum)
    f_vals_sum = cuda.to_device(np.zeros(1, dtype=np.float32))

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    kernel[BPG, TPB](rng_states, args.bound, args.N, f_vals_sum)
    volume = (2 * args.bound) ** args.d
    I_estimate = volume * f_vals_sum.copy_to_host() / args.N

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)

    return elapsed, I_estimate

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
    print(f"Problem tolerance        :    {args.tol:>10f}\n")

    def cg(A, b, rtol=1e-10, atol=0., maxiter=200):
        b_squared = nu.dot(b, b, dtype=CG_TYPE_ALIAS)
        x = np.zeros_like(b)

        r = b - (nu.spmv(A, x, dtype=CG_TYPE_ALIAS))
        p = np.copy(r)

        r_old = nu.dot(r, r, dtype=CG_TYPE_ALIAS)

        for _ in range(maxiter):
            # |r| <= max(rtol * |b|, atol) === |r|^2 <= max(rtol^2 * |b|^2, atol)
            if r_old <= max(rtol**2 * b_squared, atol):
                return x

            Ap = nu.spmv(A, p, dtype=CG_TYPE_ALIAS)
            alpha = r_old / nu.dot(p, Ap, dtype=CG_TYPE_ALIAS)

            x = nu.axpy(alpha, p, x, dtype=CG_TYPE_ALIAS)
            r = nu.axpy(-alpha, Ap, r, dtype=CG_TYPE_ALIAS)

            r_new = nu.dot(r, r, dtype=CG_TYPE_ALIAS)

            beta = r_new / r_old
            p = nu.axpy(beta, p, r, dtype=CG_TYPE_ALIAS)

            r_old = r_new

        raise ConvergenceException(f"ERROR: Convergence to tolerance not achieved. Squared tolerance achieved: {r_old}")


    # Laplacian representation with spacing h
    # -d^2u/dx^2 = -u[i-1] + 2u[i] - u[i+1], thus off-diagonals are -1 and diagonals are 2
    h = 1.0 / (args.N + 1)
    main_diag = 2.0 * np.ones(args.N, dtype=CG_TYPE_ALIAS)
    off_diag = -1.0 * np.ones(args.N - 1, dtype=CG_TYPE_ALIAS)
    
    # A = -d^2/dx^2; Au = -d^2u/dx^2
    A = sparse_diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csr")
    A /= (h**2)

    # Grid skips the 0 boundary values
    # Au = sin(pi * x); b = sin(pi * x); Au = b
    grid = np.linspace(0.0, 1.0, args.N + 2, dtype=CG_TYPE_ALIAS)[1:-1]
    b = np.sin(np.pi * grid)

    # Kernel
    with nvtx.annotate("CG: Warm-Up Kernel"):
        _ = cg(A, b, rtol=args.tol, maxiter=1)

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CG: Main Kernel"):
        u = cg(A, b, rtol=args.tol, maxiter=args.maxiter)
    
    end.record()
    end.synchronize()

    residual = np.linalg.norm(b - A@u) / np.linalg.norm(b)
    if residual > 1e-4:
        print("")
        print(f"Warning: Residual is {residual}, consider increasing maxiter or using float64")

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

    print(f"\nGrid size:              [{args.grid_size}, {args.grid_size}, {args.grid_size}]")
    print(f"Amount of particles:    {args.particle_count}")
    
    @cuda.jit
    def kernel():
        tid = cuda.grid(1)

    rng = np.random.default_rng(42)

    atoms = np.empty((args.particle_count, 4), dtype=np.float32)
    atoms[:, :3] = rng.integers(0, args.grid_size, size=(args.particle_count, 3), endpoint=True)
    atoms[:, 3] = rng.uniform(-5e-6, 5e-6, size=args.particle_count)

    d_atoms = cuda.to_device(atoms)
    d_output = cuda.to_device(np.zeros_like(atoms))

    # Warm up
    kernel[BPG, TPB](d_atoms, d_output) #! pretjerano velik array
    d_output = cuda.to_device(np.zeros_like(atoms))

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    kernel[BPG, TPB](d_atoms, d_output)

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = d_output.copy_to_host().sum().item()

    return elapsed, sum_total

def numba_spectral(args, kernel_start_event):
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

            evolution_operator[i, j, k] = math.exp(float32(alpha) * k_squared[i, j, k] * float32(t))

    @cuda.jit
    def evolve_kernel(u_hat, evolution_operator):
        i = cuda.grid(1) # type: ignore
        if i < u_hat.size:
            u_hat[i] *= evolution_operator[i]

    def kernel(u, k_squared, num_steps, bpg_3d):
        u_hat = dctn(u)
        evolution_operator = cuda.device_array(k_squared.shape, dtype=TYPE_ALIAS)
        compute_evolution_operator[bpg_3d, TPB_3D](k_squared, evolution_operator, ALPHA, DT*num_steps)

        u_hat_flat = u_hat.ravel()
        evolution_flat = evolution_operator.ravel()

        bpg = nu.calculate_bpg(u_hat_flat.size, TPB)
        evolve_kernel[bpg, TPB](u_hat_flat, evolution_flat)

        return idctn(u_hat).real


    with nvtx.annotate("Numba-Spectral: Value Init"):
        u0, dx, num_steps = _init_heat_equation(args, stability=False)
        u0 = cp.asarray(u0)
        N = args.grid_size

        # Frequency grid
        kx = nu.fused_arange_scaled(N, PI / N)
        ky = nu.fused_arange_scaled(N, PI / N)
        kz = nu.fused_arange_scaled(N, PI / N)
        KX, KY, KZ = nu.meshgrid_3d(kx, ky, kz)
        
        # Eigenvalues for Neumann BC
        k_squared = nu.compute_k_squared(KX, KY, KZ, dx)
        bpg_3d = nu.calculate_bpg(k_squared.shape, TPB_3D)

    # Kernel
    with nvtx.annotate("Numba-Spectral: Warm-Up Kernel"):
        cuda.synchronize()
        kernel(u0, k_squared, 1, bpg_3d)
        cuda.synchronize()

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-Spectral: Main Kernel"):
        u_final = kernel(u0, k_squared, num_steps, bpg_3d)
        cuda.synchronize()

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    sum_total = cp.sum(u_final).item()

    return elapsed, sum_total

def numba_spmv(args, kernel_start_event):
    """
    Calculates the sparse matrix vector multiplication y = Ax.

    The kernel utilizes power iteration to increase its duration.
    """

    @cuda.jit
    def kernel():
        row = cuda.grid(1)

    # Warm up
    # kernel[]()

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    # kernel[]()

    end.record()
    end.synchronize()

    elapsed = cuda.event_elapsed_time(start, end)
    # sum_total = .sum().item()

    return elapsed, sum_total

def numba_stencil(args, kernel_start_event):
    """
    Explicit 7-point stencil for the 3D heat equation.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    This implementation deefines an explicit stencil kernel instead of defining a laplacian kernel and
    convolving the heat matrix. This is possible due to Numba's access to thread-level management.

    Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
    Uses the 'reflect' mode as per defined Neumann boundary condition.
    """

    print("")
    print(f"Grid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    @cuda.jit
    def kernel(u, u_step, N, dx, alpha, dt):
        i, j, k = cuda.grid(3) # type: ignore

        if i >= N or j >= N or k >= N:
            return

        # Neumann BC
        i_plone = i+1 if i < N-1 else i
        i_mione = i-1 if i > 0 else i
        j_plone = j+1 if j < N-1 else j
        j_mione = j-1 if j > 0 else j
        k_plone = k+1 if k < N-1 else k
        k_mione = k-1 if k > 0 else k

        center = u[i, j, k]
        laplacian = (u[i_plone, j, k] + u[i_mione, j, k] +
                     u[i, j_plone, k] + u[i, j_mione, k] +
                     u[i, j, k_plone] + u[i, j, k_mione] - 6*center) / dx**2
        
        u_step[i, j, k] = u[i, j, k] + (alpha * dt * laplacian)


    with nvtx.annotate("Numba-Stencil: Value Init"):
        u, dx, num_steps = _init_heat_equation(args)
        N = u.shape[0]
        u_step = cuda.device_array(u.shape, dtype=u.dtype)
        bpg = nu.calculate_bpg(u.shape, TPB_3D)

    # Kernel
    with nvtx.annotate("Numba-Stencil: Warm-Up Kernel"):
        cuda.synchronize()
        kernel[bpg, TPB_3D](u, u_step, N, dx, ALPHA, DT)
        cuda.synchronize()

    start = cuda.event()
    end = cuda.event()

    kernel_start_event.set()
    start.record()

    with nvtx.annotate("Numba-Stencil: Main Kernel"):
        for _ in range(num_steps):
            kernel[bpg, TPB_3D](u, u_step, N, dx, ALPHA, DT)
            u, u_step = u_step, u

        cuda.synchronize()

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
