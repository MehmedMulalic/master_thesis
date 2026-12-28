import nvtx
import cupy as cp
import numpy as np
from pathlib import Path
from exceptions import StabilityException, ConvergenceException

BATCH = 1 << 26
FLOAT_TYPE_ALIAS = cp.float64

K_E   = 8.987551786214e9    # https://en.wikipedia.org/wiki/Coulomb%27s_law
ALPHA = 1.6563e-4           # Thermal diffusivity of pure silver (99.9%) (m^2/s)
DT    = 0.0003              # Time step (s)

PHILOX = (Path(__file__).parent.parent / "common" / "Philox.cuh").read_text()
FILL_KERNEL = r'''
extern "C"
__global__ void fill_atoms(double *atoms, uint64_t n, uint64_t grid_size, uint64_t k0, uint64_t k1) {
    uint64_t i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
    
    atom64_t a = philox_atom64(i, grid_size, k0, k1);
    atoms[4*i + 0] = a.x;
    atoms[4*i + 1] = a.y;
    atoms[4*i + 2] = a.z;
    atoms[4*i + 3] = a.q;
}
'''
fill = cp.RawKernel(PHILOX + FILL_KERNEL, "fill_atoms")

def _init_heat_equation(args, stability=True):
    """
    Defines inital values for numerical methods which solve the heat equation.
    Assumes x0 = y0 = z0 and equal grid spacing dx = dy = dz.

    Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
    """
    A = 100.0                       # Peak temperature (°C)
    sigma_initial = 0.2             # Initial width (metres)

    x0 = y0 = z0 = 0.5              # Center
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

    x = cp.linspace(0.0, Lx, nx, dtype=FLOAT_TYPE_ALIAS)
    y = cp.linspace(0.0, Ly, ny, dtype=FLOAT_TYPE_ALIAS)
    z = cp.linspace(0.0, Lz, nz, dtype=FLOAT_TYPE_ALIAS)
    X = x[:, None, None] # type: ignore
    Y = y[None, :, None] # type: ignore
    Z = z[None, None, :] # type: ignore

    # Initial condition (Gaussian bump)
    u0 = A * cp.exp( -((X - x0)**2 + (Y - y0)**2 + (Z - z0)**2) / (2.0 * sigma_initial**2) , dtype=FLOAT_TYPE_ALIAS)

    return u0, dx, num_steps

def _philox(c0: cp.uint32, c1: cp.uint32, c2: cp.uint32, c3: cp.uint32, k0: cp.uint32, k1: cp.uint32):
    MASK = np.uint64(0xFFFFFFFF)
    M0 = np.uint64(0xD2511F53)
    M1 = np.uint64(0xCD9E8D57)
    W0 = 0x9E3779B9
    W1 = 0xBB67AE85
    
    for _ in range(10):
        p0 = c0.astype(cp.uint64) * M0
        p1 = c2.astype(cp.uint64) * M1

        hi0 = (p0 >> 32).astype(cp.uint32)
        hi1 = (p1 >> 32).astype(cp.uint32)
        lo0 = (p0 & MASK).astype(cp.uint32)
        lo1 = (p1 & MASK).astype(cp.uint32)

        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 += W0
        k1 += W1

    return c0, c1, c2, c3

def _get_uniform(counter):
    return ((counter >> 8) + 1) * 2.0**-24

def cupy_monte_carlo(args, kernel_start_event):
    """
    
    """

    print("")
    print(f"Particle count  :    {args.particle_count:>10,}")

    def kernel(particle_count, p_scatter, L, seed):
        k0, k1 = args.seed & 0xFFFFFFFF, args.seed >> 32

        tally = cp.zeros(3)
        steps = cp.zeros(1)

        for start in range(0, particle_count, BATCH):
            chunk = min(BATCH, particle_count - start)
            idx = cp.arange(start, start + chunk, dtype=cp.uint32)
            x = cp.zeros(chunk)
            mu = cp.ones(chunk)
            collision = 0

            while idx.size > 0:
                n = idx.size
                r0, r1, r2, _ = _philox(idx, cp.full(n, collision), cp.zeros(n), cp.zeros(n), k0, k1)

                # Free flight
                s = -cp.log(_get_uniform(r0)) / args.sigma_t
                x += mu*s
                steps += n

                # Particle transmitted or reflected?
                transmission = x >= L
                reflection   = x < 0.0

                # Particle transmitted or reflected?
                out_of_bounds = transmission | reflection
                absorption = ~out_of_bounds & (_get_uniform(r1) > p_scatter)
                
                tally[0] += transmission.sum()
                tally[1] += reflection.sum()
                tally[2] += absorption.sum()

                alive = ~(out_of_bounds | absorption)
                mu = (2.0*_get_uniform(r2) - 1.0)[alive]
                x = x[alive]
                idx = idx[alive]
                collision += 1

        return tally, steps

    with nvtx.annotate("CuPy-MC: Warm-Up Kernel"):
        kernel()
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-MC: Main Kernel"):
        tally, steps = kernel(args.particle_count, args.p_scatter, args.domain, args.seed)

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    h_tally, h_steps = tally.get(), steps.get()[0]
    results = {
        "transmitted"   : h_tally[0] / N,
        "reflected"     : h_tally[1] / N,
        "absorbed"      : h_tally[2] / N,
        "steps"         : h_steps
    }

    return elapsed, results

def cupy_conjugate_gradient(args, kernel_start_event):
    """
    Implementation which uses Conjugate Gradient to solve -d^2u/dx^2 = sin(pi * x) with
    Dirichlet boundary conditions, u(0) = u(1) = 0, whose exact solution is known to be u = sin(pi*x) / pi**2.
    
    Initial x is set exclusively to 0. Uses double precision float64 in order to achieve convergence tolerance.
    1. Build the sparse Laplacian matrix A
    2. Calculate the right-hand-side vector b = sin(pi * x)
    3. Apply CG to solve A*x = b until convergence
    """

    from cupyx.scipy.sparse import diags as sparse_diags
    from cupyx.scipy.sparse.linalg import cg

    print("")
    print(f"Problem size N           :    {args.N:>10,}")
    print(f"Maximum iteration count  :    {args.maxiter:>10,}")
    print(f"Problem tolerance        :    {args.tol:>10g}\n")

    with nvtx.annotate("CuPy-CG: Value Init"):
        # Laplacian representation with spacing h
        # -d^2u/dx^2 = -u[i-1] + 2u[i] - u[i+1], thus off-diagonals are -1 and diagonals are 2
        h         = 1.0 / (args.N + 1)
        main_diag = 2.0 * cp.ones(args.N, dtype=FLOAT_TYPE_ALIAS)
        off_diag  = -1.0 * cp.ones(args.N - 1, dtype=FLOAT_TYPE_ALIAS)

        # A = -d^2/dx^2; Au = -d^2u/dx^2
        A = sparse_diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csr")
        A /= (h ** 2)

        # Grid skips the 0 boundary values
        # Au = sin(pi * x); b = sin(pi * x); Au = b
        grid = cp.linspace(0, 1, args.N + 2, dtype=FLOAT_TYPE_ALIAS)[1:-1]
        b = cp.sin(cp.pi * grid)

    with nvtx.annotate("CuPy-CG: Warm-Up Kernel"):
        cg(A, b, rtol=args.tol, maxiter=1)
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-CG: Main Kernel"):
        u, info = cg(A, b, rtol=args.tol, maxiter=args.maxiter)
    
    end.record()
    end.synchronize()

    if info != 0: raise ConvergenceException(f"CG did not converge (info={info})")
    residual = float(cp.linalg.norm(b - A@u) / cp.linalg.norm(b))
    if not np.isfinite(residual) or residual > args.tol:
        raise ConvergenceException(f"CG relative residual {residual} exceeds tolerance {args.tol}")

    elapsed = cp.cuda.get_elapsed_time(start, end)
    total_sum = cp.sum(u).item()

    return elapsed, total_sum

def cupy_dcs(args, kernel_start_event):
    """
    Implementation of the Direct Coulomb Summation.
    Implements batched processing with a limit of 256MiB.
    Atoms are defined as an array [x, y, z, q] where x, y, z represent the position and q is the charge.

    The implementation uses a device-side Philox4x64-10 RNG
    to generate deterministic atom positions and charges.

    The algorithm is defined with the following steps:
    1. Sample random atom values
    2. Calculate U = k_e * (∑_i q_i / r_i)
    """

    print("")
    print(f"Grid size            :    [{args.grid_size}, {args.grid_size}, {args.grid_size}]")
    print(f"Number of particles  :    {args.particle_count:,}\n")

    def make_atoms(n, grid_size, seed):
        """
        Utilizes the Philox4x64-10 RNG to define seeded deterministic values directly on the device.
        Returns the device pointer.
        """
        d_atoms = cp.empty((n, 4), dtype=FLOAT_TYPE_ALIAS)

        tpb = 256
        bpg = (n + tpb - 1) // tpb
        fill((bpg,), (tpb,), (d_atoms, np.uint64(n), np.uint64(grid_size), np.uint64(seed), np.uint64(0)))

        return d_atoms

    def kernel(atoms, result, n):
        # Limit the batch to 65,536 * 512 * 8B = 256MiB
        atom_chunk = min(len(atoms), 1 << 16)
        grid_chunk = min(1 << 16, (1 << 25) // atom_chunk)

        for start in range(0, result.size, grid_chunk): # Grid loop
            stop = min(start + grid_chunk, result.size)
            idx = cp.arange(start, stop, dtype=cp.int64)
            x = (idx % n).astype(FLOAT_TYPE_ALIAS)[:, None]
            y = ((idx // n) % n).astype(FLOAT_TYPE_ALIAS)[:, None]
            z = (idx // (n * n)).astype(FLOAT_TYPE_ALIAS)[:, None]
            potential = cp.zeros(stop - start, dtype=FLOAT_TYPE_ALIAS)

            for first in range(0, len(atoms), atom_chunk):  # Atom loop
                a = atoms[first:first + atom_chunk]

                # Broadcasting: (grid_chunk, 1) - (atom_chunk, )
                px, py, pz, q = [a[:, i] for i in range(4)]
                r2 = (x - px)**2 + (y - py)**2 + (z - pz)**2

                cp.sqrt(r2, out=r2)
                r2[r2 == 0.0] = cp.inf  # Validity
                cp.divide(q, r2, out=r2)
                potential += r2.sum(axis=1)

            result[start:stop] = K_E * potential

    with nvtx.annotate("CuPy-DCS: Value Init"):
        U = cp.empty(args.grid_size**3, dtype=FLOAT_TYPE_ALIAS)
        d_atoms = make_atoms(args.particle_count, args.grid_size, args.seed)

    with nvtx.annotate("CuPy-DCS: Warm-Up Kernel"):
        kernel(d_atoms, U, args.grid_size)
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-DCS: Main Kernel"):
        kernel(d_atoms, U, args.grid_size)

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    sum_total = cp.sum(U).item()

    return elapsed, sum_total

def cupy_spectral(args, kernel_start_event):
    """
    Solve the 3D heat equation using spectral evolution.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    Stability is unconditionally stable for this numerical method.

    1. Transform the initial temperature field to frequency space
    2. Evolve the frequency modes over time
    3. Transform back to the spatial domain
    """

    from cupyx.scipy.fft import dctn, idctn

    print("")
    print(f"Grid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    def kernel(u0, k_squared, num_steps, alpha, dt):
        u_hat = dctn(u0)
        evolution_operator = cp.exp(alpha * k_squared * dt * num_steps)
        
        u_hat = cp.multiply(u_hat, evolution_operator, out=u_hat)
        
        u_final = idctn(u_hat).real
        return u_final

    with nvtx.annotate("CuPy-Spectral: Value Init"):
        u0, dx, num_steps = _init_heat_equation(args, stability=False)
        dz = dy = dx
        N = args.grid_size

        # Frequency grid
        kx = cp.pi * cp.arange(N, dtype=FLOAT_TYPE_ALIAS) / N
        ky = cp.pi * cp.arange(N, dtype=FLOAT_TYPE_ALIAS) / N
        kz = cp.pi * cp.arange(N, dtype=FLOAT_TYPE_ALIAS) / N
        KX = kx[:, None, None] # type: ignore
        KY = ky[None, :, None] # type: ignore
        KZ = kz[None, None, :] # type: ignore
        
        # Eigenvalues for Neumann BC
        k_squared = (
            2.0 * (cp.cos(KX) - 1) / dx**2 +
            2.0 * (cp.cos(KY) - 1) / dy**2 +
            2.0 * (cp.cos(KZ) - 1) / dz**2
        )

    with nvtx.annotate("CuPy-Spectral: Warm-Up Kernel"):
        kernel(u0, k_squared, 1, ALPHA, DT)
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-Spectral: Main Kernel"):
        u_final = kernel(u0, k_squared, num_steps, ALPHA, DT)

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    sum_total = cp.sum(u_final).item()

    return elapsed, sum_total

def cupy_spmv(args, kernel_start_event):
    """
    Calculates the heat equation through sparse matrix vector multiplication y = ax.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
    M = I + (alpha * delta t * laplacian).

    Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
    """

    from cupyx.scipy.sparse import diags, identity, kron

    print(f"\nGrid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    def init_sparse_laplacian_array(n):
        lower  = cp.ones(n-1, dtype=FLOAT_TYPE_ALIAS)
        middle = cp.full(n, -2.0, dtype=FLOAT_TYPE_ALIAS)
        upper  = cp.ones(n-1, dtype=FLOAT_TYPE_ALIAS)

        # Neumann BC
        lower[-1] = 2.0
        upper[0]  = 2.0
        
        D = diags([lower, middle, upper], [-1, 0, 1], shape=(n, n), format="csr", dtype=FLOAT_TYPE_ALIAS)
        I = identity(n, format="csr", dtype=FLOAT_TYPE_ALIAS)

        L = (
            kron(kron(D, I), I, format="csr") +
            kron(kron(I, D), I, format="csr") +
            kron(kron(I, I), D, format="csr")
        )
        return L

    def kernel(u, M, num_steps):
        for _ in range(num_steps):
            u = M @ u

        return u

    with nvtx.annotate("CuPy-SpMV: Value Init"):
        n = args.grid_size
        if n**3 + 6 * n**2 * (n - 1) > np.iinfo(np.int32).max:
            raise ValueError("SpMV grid exceeds 32-bit CSR offsets")

        u0, dx, num_steps = _init_heat_equation(args)
        L = init_sparse_laplacian_array(n)
        N = u0.size

    with nvtx.annotate("CuPy-SpMV: Matrix-Vector Calculations"):
        u0 = cp.ravel(u0)
        I = identity(N, format="csr", dtype=FLOAT_TYPE_ALIAS)
        coeff = ALPHA * DT / (dx**2)
        L.data *= coeff
        M = (I + L).tocsr()
        del I, L
    
    with nvtx.annotate("CuPy-SpMV: Warm-Up Kernel"):
        kernel(u0, M, 1)
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-SpMV: Main Kernel"):
        y = kernel(u0, M, num_steps)

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    sum_total = cp.sum(y).item()

    return elapsed, sum_total

def cupy_stencil(args, kernel_start_event):
    """
    Explicit 7-point stencil for the 3D heat equation.
    Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

    This implementation utilizes CuPy's whole-array operations, meaning that the stencil is
    calculated by convolving the heat matrix with the laplacian kernel.

    Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
    Uses the 'reflect' mode as per defined Neumann boundary condition.
    """

    from cupyx.scipy.ndimage import convolve

    print("")
    print(f"Grid size:    [{args.grid_size}, {args.grid_size}, {args.grid_size}]\n")

    def init_laplacian_array():
        kernel_array = cp.zeros((3, 3, 3), dtype=FLOAT_TYPE_ALIAS)

        # Above, below (z-axis)
        kernel_array[0, 1, 1] = 1.0
        kernel_array[2, 1, 1] = 1.0

        # Up, down (y-axis)
        kernel_array[1, 0, 1] = 1.0
        kernel_array[1, 2, 1] = 1.0

        # Left, right (x-axis)
        kernel_array[1, 1, 0] = 1.0
        kernel_array[1, 1, 2] = 1.0

        # Center
        kernel_array[1, 1, 1] = -6.0

        return kernel_array

    def kernel(u, kernel_array, laplacian, coeff, num_steps):
        for _ in range(num_steps):
            convolve(u, kernel_array, output=laplacian, mode="reflect")
            laplacian *= coeff
            u += laplacian

        return u

    with nvtx.annotate("CuPy-Stencil: Value Init"):
        u0, dx, num_steps = _init_heat_equation(args)
        kernel_array = init_laplacian_array()
        coeff = ALPHA * DT / (dx**2)
        laplacian = cp.empty_like(u0)

    with nvtx.annotate("CuPy-Stencil: Warm-Up Kernel"):
        kernel(u0.copy(), kernel_array, laplacian, coeff, 1)
        cp.cuda.get_current_stream().synchronize()

    start, end = cp.cuda.Event(), cp.cuda.Event()
    kernel_start_event.set()
    start.record()

    with nvtx.annotate("CuPy-Stencil: Main Kernel"):
        u = kernel(u0, kernel_array, laplacian, coeff, num_steps)

    end.record()
    end.synchronize()

    elapsed = cp.cuda.get_elapsed_time(start, end)
    sum_total = cp.sum(u).item()

    return elapsed, sum_total


if __name__ == "__main__":
    raise SystemExit(
        "ERROR: this module is not intended to be executed directly.\n"
        "Please run solver.py instead."
    )
