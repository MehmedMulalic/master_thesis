module JuliaMethods

using LinearAlgebra, SparseArrays
using NVTX, CUDA, CUDA.CUSPARSE
using Statistics
using Printf
using FFTW, Krylov

export julia_monte_carlo, julia_conjugate_gradient, julia_dcs
export julia_spectral, julia_spmv, julia_stencil

const TypeAlias = Float32
const CGTypeAlias = Float64
const IntegerTypeAlias = Int32

const K_E   = 8.987551786214f9    # https://en.wikipedia.org/wiki/Coulomb%27s_law
const ALPHA = 1.6563f-4
const DT    = 0.0003f0
const PI    = Float32(pi)

@inline function philox4x32_10(c0::UInt32, c1::UInt32, c2::UInt32, c3::UInt32,
                               k0::UInt32, k1::UInt32)
    M0 = UInt64(0xD2511F53)
    M1 = UInt64(0xCD9E8D57)
    W0 = UInt64(0x9E3779B9)
    W1 = UInt64(0xBB67AE85)
                               
    for _ in 1:10
        p0 = M0 * UInt64(c0)
        p0 = M1 * UInt64(c2)

        hi0 = (p0 >> 32) % UInt32; lo0 = p0 % UInt32
        hi1 = (p1 >> 32) % UInt32; lo1 = p1 % Uint32

        c0, c2 = hi1 ^ c1 ^ k0, hi0 ^ c3 ^ k1
        c1, c3 = lo1, lo0

        k0 += W0
        k1 += W1
    end

    return c0, c1, c2, c3
end

function fill_atoms(n::UInt32, grid_size::UInt32, seed::Int64)
    d_atoms = CuArray{TypeAlias}(undef, n, 4)
    seed_lo = UInt32(seed & 0xFFFFFFFF)
    seed_hi = UInt32(seed >> 32)
    
    idx = threadIdx().x + (blockIdx().x -1) * blockDim.x
    if idx <= n
        result = philox4x32_10(UInt32(idx-1), 0x00000000, 0x00000000, 0x00000000, seed_lo, seed_hi)
        range = UInt64(grid_size) + 1 # [0, grid_size]

        atoms[1, i] = (UInt64(result[1]) * range) >> 32
        atoms[2, i] = (UInt64(result[2]) * range) >> 32
        atoms[3, i] = (UInt64(result[3]) * range) >> 32

        uniform = Float32(r[4] >> 8) * Float32(2^-24)
        atoms[4, i] = 1.0f-5 * uniform - 5.0f-6 # [-5e-6, 5e-6]
    end
    
    return d_atoms
end

"""
Defines inital values for numerical methods which solve the heat equation.
Assumes x0 = y0 = z0.

Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
"""
@inline function init_heat_equation(args, stability=true)
    A = 100.0f0                             # Peak temperature (°C)
    sigma_initial = 0.2f0                   # Initial width (m)
    alpha = 1.6563f-4                       # Thermal diffusivity of pure silver (99.9%) (m^2/s)

    x0 = y0 = z0 = 0.5f0                    # Center
    Lx = Ly = Lz = 1.0f0                    # Domain limit (metres)
    nx = ny = nz = args["grid-size"]

    dx = Lx / (nx - 1)                      # x spacing
    t = round(Int32, 60 * args["t_final"])  # Final time step (s)
    num_steps = round(Int32, t / DT)

    # Stability
    r = alpha * DT / (dx^2)
    if r > 1/6 && stability
        throw(StabilityError("Unstable simulation; must be below 0.167. Current r: $(r)"))
    end

    d_x = CuArray{TypeAlias}(undef, nx)
    d_y = CuArray{TypeAlias}(undef, ny)
    d_z = CuArray{TypeAlias}(undef, nz)
    d_x .= range(0.0f0, Lx, nx)
    d_y .= range(0.0f0, Ly, ny)
    d_z .= range(0.0f0, Lz, nz)
    X = reshape(d_x, :, 1, 1)
    Y = reshape(d_y, 1, :, 1)
    Z = reshape(d_z, 1, 1, :)

    # Initial condition (Gaussian bump)
    u0 = A .* exp.(
        -(
            (X .- x0).^2 .+
            (Y .- y0).^2 .+
            (Z .- z0).^2
        ) ./ (2.0f0 * sigma_initial^2)
    )

    return u0, dx, num_steps
end

#TODO: this needs to be changed; too simple
"""
Monte Carlo integration of the Gaussian integral.
The theoretical value should converge to pi ** (d / 2) as N approaches infinity.

1. Draw samples
2. Normalization
3. Evaluate f(x_i)
4. MC estimator
"""
function julia_monte_carlo(args, seed::Int64=0)
    @printf("\n")
    @printf("Problem size N:    %d\n", args["N"])
    @printf("Dimension d:       %d\n\n", args["d"])
    
    if seed != 0
        CUDA.seed!(seed)
    end

    # Random array with bounds [-bound, bound),
    # defined as lb + (up - lb) * A
    X = -args["bound"] .+ (2*args["bound"]) .* CUDA.rand(TypeAlias, (args["N"], args["d"]))
    sq_norms = sum(X.^2, dims=2)
    f_vals = exp.(-sq_norms)
    
    volume = (2*args["bound"])^args["d"]
    I_estimate = volume * mean(f_vals)

    @NVTX.range "Julia-MC: Value Init" begin
    end
    
    @NVTX.range "Julia-MC: Warm-Up Kernel" begin
    end

    @NVTX.range "Julia-MC: Main Kernel" begin
    end
    
    return
end

"""
Implementation which uses Conjugate Gradient to solve -d^2u/dx^2 = sin(PI * x) with
Dirichlet boundary conditions, u(0) = u(1) = 0, whose exact solution is known to be u = sin(PI*x) / PI**2.

Initial x is set exclusively to 0. Uses double precision float64 in order to achieve convergence tolerance.
1. Build the sparse Laplacian matrix A
2. Calculate the right-hand-side vector b = sin(PI * x)
3. Apply CG to solve A*x = b until convergence
"""
function julia_conjugate_gradient(args)

    @printf("\n")
    @printf("Problem size N           :    %d\n", args["N"])
    @printf("Maximum iteration count  :    %d\n", args["maxiter"])
    @printf("Problem tolerance        :    %d\n\n", args["tol"])

    # Laplacian representation with spacing h
    # -d^2u/dx^2 = -u[i-1] + 2u[i] - u[i+1], thus off-diagonals are -1 and diagonals are 2
    @NVTX.range "Julia-CG: Value Init" begin
        h         = 1.0 / (args["N"] + 1)
        main_diag = fill(2.0, args["N"])
        off_diag  = fill(-1.0, args["N"]-1)

        # A = -d^2/dx^2; Au = -d^2u/dx^2
        A = spdiagm(-1 => off_diag, 0 => main_diag, 1 => off_diag)
        A ./= (h^2)

        # Grid skips the 0 boundary values
        # Au = sin(PI * x); b = sin(PI * x); Au = b
        grid = CuArray{CGTypeAlias}(undef, args["N"+2])
        grid = range(0.0, 1.0, length=args["N"]+2)[2:end-1]
        d_b = cu(sin.(pi .* grid))

        d_A = CUDA.CuSparseMatrixCSR{CGTypeAlias}(A)
    end
    
    @NVTX.range "Julia-CG: Warm-Up Kernel" begin
        _ = Krylov.cg(d_A, d_b; rtol=1e-10, itmax=args["maxiter"])
    end

    @NVTX.range "Julia-CG: Main Kernel" begin
        u, stats = Krylov.cg(d_A, d_b; rtol=1e-10, itmax=args["maxiter"])
    end

    residual = norm(b - d_A*u) / norm(b)
    if residual > 1e-4
        @printf("\nWarning: Residual is %f, consider increasing maxiter\n", residual)
    end
    
    return sum(u)
end

"""
Implementation of the Direct Coulomb Summation.
Due to a large 3D grid, batch processing is required with a default batch size of 65,536.
Atoms are defined as an array [x, y, z, q] where x, y, z represent the position and q is the charge.

The implementation uses a device-side Philox4x32-10 RNG with a seed of 42
to generate deteministic atom positions and charges.

The algorithm is defined with the following steps:
1. Sample random atom values
2. Calculate U = k_e * (∑_i q_i / r_i)
"""
function julia_dcs(args)

    @printf("\n")
    @printf("Grid size:              [%d, %d, %d]\n", args["grid-size"], args["grid-size"], args["grid-size"])
    @printf("Amount of particles:    %d\n\n", args["particle-count"])

    function kernel(atoms; chunk::Int64=1 << 16)
        nx = ny = nz = args["grid-size"]
        total = nx * ny * nz

        result = CuArray{TypeAlias}(undef, total)
        pos = @view atoms[:, 1:3]
        q = @view atoms[:, 4]

        for start in 1:chunk:total
            stop = min(start + chunk, total)
            idx = CuArray{IntegerTypeAlias}(start:stop)

            gx = Float32.(idx .% nx)
            gy = Float32.((idx .// nx) % ny)
            gz = Float32.(idx .// (nx * ny))

            # Broadcasting: shape (chunk_size, 1) - shape (1, particle_count)
            # shape (chunk_size, particle_count)
            dx = reshape(gx, :, 1) .- reshape(pos, 1, :, 1)
            dy = reshape(gy, :, 1) .- reshape(pos, 1, :, 2)
            dz = reshape(gz, :, 1) .- reshape(pos, 1, :, 3)

            r = sqrt.(dx.^2 .+ dy.^2 .+ dz.^2)
            r = ifelse.(r .> 0, r, 1f0) # Avoid division by zero

            contrib = ifelse.(
                r .> 0,
                reshape(q, 1, :) ./ r,
                0f0
            )
            result[start:start + length(idx)] .= K_E .* vec(sum(contrib, dims=2))
        end
        
        return reshape(result, nz, ny, nx)
    end
    
   
    NVTX.@range "Julia-DCS: Value Init" begin
        d_atoms = fill_atoms(args["particle-count"], args["grid-size"], 42)
    end

    NVTX.@range "Julia-DCS: Warm-Up Kernel" begin
        _ = kernel(d_atoms, result)
    end

    NVTX.@range "Julia-DCS: Main Kernel" begin
        d_q = kernel(d_atoms, result)
    end

    return sum(d_q)
end

"""
Solve the 3D heat equation using spectral evolution.
Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

Stability is unconditionally stable for this numerical method.

1. Transform the initial temperature field to frequency space
2. Evolve the frequency modes over time
3. Transform back to the spatial domain
"""
function julia_spectral(args)
    @printf("\nGrid size:    [%d, %d, %d]\n\n", args["grid-size"], args["grid-size"], args["grid-size"])

    function kernel(u0, k_squared, num_steps, alpha, dt)
        u_hat = dct(u0, (1, 2, 3))
        evolution_operator = exp.(alpha .* k_squared .* dt)

        for _ in 1:num_steps
            u_hat .*= evolution_operator
        end
        
        u_final = idct(u_hat, (1, 2, 3))
        return real.(u_final)
    end


    @NVTX.range "Julia-Spectral: Value Init" begin
        u0, dx, num_steps = init_heat_equation(args, stability=false)
        N = size(u0, 1)

        # Frequency grid
        kx = PI .* (0:N-1) ./ N
        ky = PI .* (0:N-1) ./ N
        kz = PI .* (0:N-1) ./ N
        KX = reshape(kx, :, 1, 1)
        KY = reshape(ky, 1, :, 1)
        KZ = reshape(kz, 1, 1, :)
        
        # Eigenvalues for Neumann BC
        k_squared = (
            2 .* (cos.(KX) .- 1) ./ dx^2 .+
            2 .* (cos.(KY) .- 1) ./ dy^2 .+
            2 .* (cos.(KZ) .- 1) ./ dz^2
        )
    end
    
    @NVTX.range "Julia-Spectral: Warm-Up Kernel" begin
        _ = kernel(u0, k_squared, 1, ALPHA, DT)
    end

    @NVTX.range "Julia-Spectral: Main Kernel" begin
        u_final = kernel(u0, k_squared, num_steps, ALPHA, DT)
    end
    
    return
end

"""
Calculates the heat equation through sparse matrix vector multiplication y = ax.
Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
M = (I + alpha * delta t * laplacian) * u_n, where u_n is the flattened temperature field vector.

Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
"""
function julia_spmv(args)

    @printf("\n")
    @printf("Grid size             :    [%d, %d, %d]\n", args["grid-size"], args["grid-size"], args["grid-size"])
    @printf("Amount of iterations  :    %d\n\n", args["iterations"])

    function init_sparse_laplacian_array(n, dx::Float32)
        lower  = ones(n-1)
        middle = fill(-2.0f0, n)
        upper  = ones(n-1)

        # Neumann BC
        lower[end] = 2.0f0
        upper[1]   = 2.0f0
        
        D = spdiagm(-1 => lower, 0 => middle, 1 => upper)
        I = sparse(I, n, n)

        L = (
            kron(kron(D, I), I) +
            kron(kron(I, D), I) +
            kron(kron(I, I), D)
        ) / dx^2

        return L
    end

    function kernel(u, M, num_steps)
        for _ in 1:num_steps
            u = M * u
        end

        return u
    end
    
    
    @NVTX.range "Julia-SpMV: Value Init" begin
        u0, dx, num_steps = init_heat_equation(args)
        L = init_sparse_laplacian_array(args.grid_size, dx)
        N = length(u0)

        u0 = vec(u)
        I = sparse(I, N, N)
        M = I + (ALPHA * DT * L)
    end

    @NVTX.range "Julia-SpMV: H2D Communicatin" begin
        d_M = CUDA.CuSparseArrayCSR{TypeAlias}(M)
    end

    @NVTX.range "Julia-SpMV: Warm-Up Kernel" begin
        _ = kernel(u0, d_M, 1)
    end

    @NVTX.range "Julia-SpMV: Main Kernel" begin
        u = kernel(u0, d_M, num_steps)
    end

    return
end

"""
Explicit 7-point stencil for the 3D heat equation.
Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.

The stencil is calculated by convolving the laplacian kernel.
Uses the 'reflect' mode as per defined Neumann boundary condition.
"""
function julia_stencil(args)
    A = 100.0f0                     # Peak temperature (°C)
    sigma_initial = 0.2f            # Initial width (m)
    alpha = 1.6563f-4               # Thermal diffusivity of pure silver (99.9%) (m^2/s)

    x0 = y0 = z0 = 0.5f             # Center
    Lx = Ly = Lz = 1.0f0            # Domain limit (metres)
    nx = ny = nz = args["grid-size"]

    dx = Lx / (nx - 1)              # x spacing
    dy = Ly / (ny - 1)              # y spacing
    dz = Lz / (nz - 1)              # z spacing
    dt = 3f-4                       # Time step (s)
    t_final = 60                    # Final time step (s)
    num_steps = round(Int32, t_final / dt)

    # Stability
    r = alpha * dt / (dx^2)
    if r > 1/6
        throw(StabilityError("Unstable simulation; must be below 0.167. Current r: $(r)"))
    end

    devx = CuArray{TypeAlias}(undef, nx)
    devy = CuArray{TypeAlias}(undef, ny)
    devz = CuArray{TypeAlias}(undef, nz)
    devx .= range(0.0f0, Lx, nx)
    devy .= range(0.0f0, Ly, ny)
    devz .= range(0.0f0, Lz, nz)
    
    # NumPy's meshgrid equates to Julia's reshaping which is
    # automatically broadcasted during u0 and frequency grid calculations.
    X = reshape(devx, :, 1, 1)
    Y = reshape(devy, 1, :, 1)
    Z = reshape(devz, 1, 1, :)

    # Laplacian kernel
    kernel_array = CUDA.zeros(TypeAlias, 3, 3, 3)

    # Above, below (z-axis)
    kernel_array[0, 1, 1] = 1.0f0
    kernel_array[2, 1, 1] = 1.0f0

    # Up, down (y-axis)
    kernel_array[1, 0, 1] = 1.0f0
    kernel_array[1, 2, 1] = 1.0f0

    # Left, right (x-axis)
    kernel_array[1, 1, 0] = 1.0f0
    kernel_array[1, 1, 2] = 1.0f0

    # Center
    kernel_array[1, 1, 1] = -6.0f0
    kernel_array ./= dx^2

    # Initial condition (Gaussian bump)
    u0 = A .* exp.(
        -(
            (X .- x0).^2 .+
            (Y .- y0).^2 .+
            (Z .- z0).^2
        ) ./ (2 * sigma_initial^2)
    )

    # Kernel
    _ = kernel(u0, alpha, kernel_array, dt, num_steps)
    u = kernel(u0, alpha, kernel_array, dt, num_steps)
    
    return
end

if abspath(PROGRAM_FILE) == @__FILE__
    error("""
    ERROR: this module is not intended to be executed directly.
    Please run solver.jl instead.
    """)
end

end
