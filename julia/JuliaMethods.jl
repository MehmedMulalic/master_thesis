module JuliaMethods

using LinearAlgebra, SparseArrays
using NVTX, CUDA, CUDA.cuSPARSE: CuSparseMatrixCSR
using Statistics
using Printf
using FFTW, Krylov
include("StabilityError.jl")

export julia_monte_carlo, julia_conjugate_gradient, julia_dcs
export julia_spectral, julia_spmv, julia_stencil

const FloatTypeAlias = Float64
const IntegerTypeAlias = Int32

const TPB = 256
const TPB_3D = (4, 8, 8)

const K_E   = 8.987551786214e9    # https://en.wikipedia.org/wiki/Coulomb%27s_law
const ALPHA = 1.6563e-4           # Thermal diffusivity of pure silver (99.9%) (m^2/s)
const DT    = 0.0003              # Time step (s)

"""
Defines inital values for numerical methods which solve the heat equation.
Assumes x0 = y0 = z0 and equal grid spacing dx = dy = dz.

Returns the initial condition u0 stored on the device, spacing Δx, and the number of steps.
"""
@inline function init_heat_equation(args; stability=true)
    A = 100.0                             # Peak temperature (°C)
    sigma_initial = 0.2                   # Initial width (metres)

    x0 = y0 = z0 = 0.5                    # Center
    Lx = Ly = Lz = 1.0                    # Domain limit (metres)
    nx = ny = nz = args["grid-size"]

    dx = Lx / (nx - 1)                    # Grid spacing
    steps = 60.0 * args["t-final"] / DT
    0.5 <= steps < typemax(Int32) + 0.5 ||
        throw(ArgumentError("--t-final must yield between 1 and 2147483647 time steps"))
        
    num_steps = floor(Int, steps + 0.5)
    @printf("Simulation duration: %g min (%d steps)\n\n", args["t-final"], num_steps)

    # Stability
    r = ALPHA * DT / (dx^2)
    if r > 1/6 && stability
        throw(StabilityError("Unstable simulation; must be below 0.167. Current r: $(r)"))
    end

    d_x = CuArray{FloatTypeAlias}(undef, nx)
    d_y = CuArray{FloatTypeAlias}(undef, ny)
    d_z = CuArray{FloatTypeAlias}(undef, nz)
    d_x .= range(0.0, Lx, nx)
    d_y .= range(0.0, Ly, ny)
    d_z .= range(0.0, Lz, nz)
    X = reshape(d_x, :, 1, 1)
    Y = reshape(d_y, 1, :, 1)
    Z = reshape(d_z, 1, 1, :)

    # Initial condition (Gaussian bump)
    u0 = A .* exp.(
        -(
            (X .- x0).^2 .+
            (Y .- y0).^2 .+
            (Z .- z0).^2
        ) ./ (2.0 * sigma_initial^2)
    )
    return u0, dx, num_steps
end

@inline function mul_high(a::UInt64, b::UInt64)
    MASK = UInt64(0xFFFFFFFF)
    al, ah = a & MASK, a >> 32
    bl, bh = b & MASK, b >> 32
    t = ah * bl + ((al * bl) >> 32)
    return ah * bh + (t >> 32) + ((al * bh + (t & MASK)) >> 32)
end

@inline function philox4x64_10(c0::UInt64, c1::UInt64, c2::UInt64, c3::UInt64, seed::UInt64)
    M0, M1 = 0xD2E7470EE14C6C93, 0xCA5A826395121157
    W0, W1 = 0x9E3779B97F4A7C15, 0xBB67AE8584CAA73B
    k0, k1 = seed, UInt64(0)
    for _ in 1:10
        c0, c1, c2, c3 = (mul_high(M1, c2) ⊻ c1 ⊻ k0, M1 * c2,
                          mul_high(M0, c0) ⊻ c3 ⊻ k1, M0 * c0)
        k0 += W0
        k1 += W1
    end
    return c0, c1, c2, c3
end

@inline uniform64(x) = FloatTypeAlias(x >> 11) * 0x1.0p-53

function neutron!(tally, steps, n, domain, scatter, sigma_t, seed)
    tid = UInt64((blockIdx().x - 1)*blockDim().x + threadIdx().x - 1)
    stride = UInt64(gridDim().x * blockDim().x)
    n_transmission = n_reflection = n_absorption = num_steps = UInt64(0) # fission is excluded

    while tid < n
        x, mu = 0.0, 1.0
        collision = UInt64(0)

        while true
            a, b, c, d = philox4x64_10(tid, collision, UInt64(0), UInt64(0), seed)

            # Free flight
            s = -log(1.0 - uniform64(a)) / sigma_t
            x += mu * s
            num_steps += 1

            # Particle transmitted or reflected?
            if x >= domain
                n_transmission += 1
                break
            elseif x < 0.0
                n_reflection += 1
                break

            # Particle absorbed or scattered?
            elseif uniform64(b) >= scatter
                n_absorption += 1
                break
            end

            mu = 2.0*uniform64(c) - 1.0
            collision += 1
        end

        tid += stride
    end

    CUDA.@atomic tally[1] += n_transmission
    CUDA.@atomic tally[2] += n_reflection
    CUDA.@atomic tally[3] += n_absorption
    CUDA.@atomic steps[1] += num_steps
    return nothing
end

function julia_monte_carlo(args)
    """

    """

    @printf()
    
    n = args["particle-count"]
    d_tally = CUDA.zeros(UInt64, 3)
    d_steps = CUDA.zeros(UInt64, 1)
    params = (d_tally, d_steps, n, args["domain"], args["p-scatter"], args["sigma-t"], args["seed"])

    NVTX.@range "Julia-MC: Warm-Up Kernel" begin
        CUDA.@sync @cuda threads=TPB blocks=cld(n, TPB) neutron!(params...)
    end
    fill!(d_tally, UInt64(0))
    fill!(d_steps, UInt64(0))

    NVTX.@range "Julia-MC: Main Kernel" begin
        CUDA.@sync @cuda threads=TPB blocks=cld(n, TPB) neutron!(params...)
    end

    t, r, a = Array(d_tally)
    steps = only(Array(d_steps))
    (t + r + a == n && steps >= n) || error("Invalid slab tallies")
    println("transmitted=$t reflected=$r absorbed=$a steps=$steps")
    return t / n
end

"""
Implementation which uses Conjugate Gradient to solve -d^2u/dx^2 = sin(pi * x) with
Dirichlet boundary conditions, u(0) = u(1) = 0, whose exact solution is known to be u = sin(pi*x) / pi**2.

Initial x is set exclusively to 0. Uses double precision float64 in order to achieve convergence tolerance.
1. Build the sparse Laplacian matrix A
2. Calculate the right-hand-side vector b = sin(pi * x)
3. Apply CG to solve A*x = b until convergence
"""
function julia_conjugate_gradient(args)

    @printf("\n")
    @printf("Problem size N           :    %d\n", args["N"])
    @printf("Maximum iteration count  :    %d\n", args["maxiter"])
    @printf("Problem tolerance        :    %g\n\n", args["tol"])

    # Laplacian representation with spacing h
    # -d^2u/dx^2 = -u[i-1] + 2u[i] - u[i+1], thus off-diagonals are -1 and diagonals are 2
    local d_A, d_b, u, stats
    NVTX.@range "Julia-CG: Value Init" begin
        h         = 1.0 / (args["N"] + 1)
        main_diag = fill(2.0, args["N"])
        off_diag  = fill(-1.0, args["N"]-1)

        # A = -d^2/dx^2; Au = -d^2u/dx^2
        A = spdiagm(-1 => off_diag, 0 => main_diag, 1 => off_diag)
        A ./= (h^2)

        # Grid skips the 0 boundary values
        # Au = sin(pi * x); b = sin(pi * x); Au = b
        grid = range(0.0, 1.0, length=args["N"]+2)[2:end-1]
        d_b = CuArray{FloatTypeAlias}(sin.(pi .* grid))

        d_A = CuSparseMatrixCSR(A)
    end
    
    NVTX.@range "Julia-CG: Warm-Up Kernel" begin
        _ = Krylov.cg(d_A, d_b; rtol=args["tol"], itmax=args["maxiter"])
    end

    NVTX.@range "Julia-CG: Main Kernel" begin
        u, stats = Krylov.cg(d_A, d_b; rtol=args["tol"], itmax=args["maxiter"])
    end

    stats.solved || error("CG did not converge: $(stats.status)")
    residual = norm(d_b - d_A*u) / norm(d_b)
    isfinite(residual) && residual <= args["tol"] ||
        error("CG relative residual $residual exceeds tolerance $(args["tol"])")

    return sum(u)
end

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
function julia_dcs(args)

    @printf("\n")
    @printf("Grid size:              [%d, %d, %d]\n", args["grid-size"], args["grid-size"], args["grid-size"])
    @printf("Amount of particles:    %d\n\n", args["particle-count"])

    function fill_atoms!(atoms, grid_size, seed)
        tid = UInt64(blockIdx().x - 1) * UInt64(blockDim().x) + UInt64(threadIdx().x - 1)
        tid >= size(atoms, 1) && return nothing

        i = Int(tid) + 1
        a, b, c, d = philox4x64_10(tid, UInt64(0), UInt64(0), UInt64(0), seed)
        range = UInt64(grid_size + 1)

        @inbounds begin
            atoms[i, 1] = mul_high(a, range)
            atoms[i, 2] = mul_high(b, range)
            atoms[i, 3] = mul_high(c, range)
            atoms[i, 4] = uniform64(d)*1e-5 - 5e-6
        end
        return nothing
    end

    function kernel!(atoms, result, n)
        # Limit the batch to 65,536 * 512 * 8B = 256 MiB
        atom_chunk = min(size(atoms, 1), 1 << 16)
        grid_chunk = min(1 << 16, (1 << 25) ÷ atom_chunk)

        for start in 1:grid_chunk:length(result) # Grid loop
            stop = min(start + grid_chunk - 1, length(result))
            idx = CuArray{Int64}(undef, stop - start + 1)
            idx .= (start - 1):(stop - 1)

            x = FloatTypeAlias.(idx .% n)
            y = FloatTypeAlias.((idx .÷ n) .% n)
            z = FloatTypeAlias.(idx .÷ (n * n))
            potential = CUDA.zeros(FloatTypeAlias, stop - start + 1)

            for first in 1:atom_chunk:size(atoms, 1) # Atom loop
                last = min(first + atom_chunk - 1, size(atoms, 1))
                a = @view atoms[first:last, :]

                # Broadcasting: (grid_chunk,) - (1, atom_chunk)
                px, py, pz, q = (reshape(view(atoms, rows, j), 1, :) for j in 1:4)
                r2 = (x .- px).^2 .+ (y .- py).^2 .+ (z .- pz).^2

                r2 .= q ./ sqrt.(ifelse.(r2 .> 0.0, r2, Inf)) # Validity
                potential .+= vec(sum(r2, dims=2))
            end

            result[start:stop] .= K_E .* potential
        end
        return nothing
    end

    n, particles = args["grid-size"], args["particle-count"]
    total = Base.Checked.checked_mul(Base.Checked.checked_mul(n, n), n)

    local U, d_atoms
    NVTX.@range "Julia-DCS: Value Init" begin
        U = CuArray{FloatTypeAlias}(undef, total)
        d_atoms = CuArray{FloatTypeAlias}(undef, particles, 4)
        @cuda threads=TPB blocks=cld(particles, TPB) fill_atoms!(d_atoms, n, args["seed"])
    end

    NVTX.@range "Julia-DCS: Warm-Up Kernel" begin
        CUDA.@sync kernel!(d_atoms, U, n)
    end

    NVTX.@range "Julia-DCS: Main Kernel" begin
        elapsed = CUDA.@elapsed kernel!(d_atoms, U, n)
        @printf("Runtime: %.3f ms\n", 1000 * elapsed)
    end

    return sum(U)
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


    NVTX.@range "Julia-Spectral: Value Init" begin
        u0, dx, num_steps = init_heat_equation(args, stability=false)
        N = size(u0, 1)

        # Frequency grid
        kx = pi .* (0:N-1) ./ N
        ky = pi .* (0:N-1) ./ N
        kz = pi .* (0:N-1) ./ N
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

    NVTX.@range "Julia-Spectral: Warm-Up Kernel" begin
        _ = kernel(u0, k_squared, 1, ALPHA, DT)
    end
    
    NVTX.@range "Julia-Spectral: Main Kernel" begin
        u_final = kernel(u0, k_squared, num_steps, ALPHA, DT)
    end

    return sum(u_final)
end

"""
Calculates the heat equation through sparse matrix vector multiplication y = ax.
Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

The equation is defined as u_{n+1} = M * u_{n} where M is the sparse matrix defined as
M = I + (alpha * delta t * laplacian).

Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
"""
function julia_spmv(args)

    @printf("\n")
    @printf("Grid size             :    [%d, %d, %d]\n", args["grid-size"], args["grid-size"], args["grid-size"])

    function init_sparse_laplacian_array(n)
        lower  = ones(n-1)
        middle = fill(-2.0, n)
        upper  = ones(n-1)

        # Neumann BC
        lower[end] = 2.0
        upper[1]   = 2.0
        
        D = spdiagm(-1 => lower, 0 => middle, 1 => upper)
        eye = sparse(1.0I, n, n)

        L = (
            kron(kron(D, eye), eye) +
            kron(kron(eye, D), eye) +
            kron(kron(eye, eye), D)
        )
        return L
    end

    function kernel(u, M, num_steps)
        for _ in 1:num_steps
            u = M * u
        end
        return u
    end
    
    
    local u0, num_steps, M, d_M, u
    NVTX.@range "Julia-SpMV: Value Init" begin
        n = args["grid-size"]
        7 * Int128(n)^3 - 6 * Int128(n)^2 < typemax(Int32) ||
            throw(ArgumentError("SpMV grid exceeds 32-bit CSR offsets"))

        u0, dx, num_steps = init_heat_equation(args)
        L = init_sparse_laplacian_array(n)
        N = length(u0)

        u0 = vec(u0)
        coeff = ALPHA * DT / dx^2
        nonzeros(L) .*= coeff
        M = sparse(1.0I, N, N) + L
    end

    NVTX.@range "Julia-SpMV: H2D Communication" begin
        d_M = CuSparseMatrixCSR(M)
    end

    NVTX.@range "Julia-SpMV: Warm-Up Kernel" begin
        CUDA.@sync kernel(u0, d_M, 1)
    end

    NVTX.@range "Julia-SpMV: Main Kernel" begin
        elapsed = CUDA.@elapsed begin
            u = kernel(u0, d_M, num_steps)
        end
        @printf("Runtime: %.3f ms\n", 1000 * elapsed)
    end

    return sum(u)
end

"""
Explicit 7-point stencil for the 3D heat equation.
Assumes equal spacing in all three dimensions (dx=dy=dz). Will not work for unequal spacing.

This implementation defines an explicit stencil kernel instead of defining a laplacian kernel and
convolving the heat matrix.

Stability, for equal spacing, is defined as r = alpha*dt / spacing^2 for which, in 3D, must be r <= 1/6.
Uses the 'reflect' mode as per defined Neumann boundary condition.
"""
function julia_stencil(args)

    @printf("\nGrid size:    [%d, %d, %d]\n\n", args["grid-size"], args["grid-size"], args["grid-size"])

    function stencil_kernel!(u, u_step, N, coeff)
        i = threadIdx().x + (blockIdx().x - 1)*blockDim().x
        j = threadIdx().y + (blockIdx().y - 1)*blockDim().y
        k = threadIdx().z + (blockIdx().z - 1)*blockDim().z

        if i <= N && j <= N && k <= N
            # Neumann BC
            ip = (i < N) ? i+1 : i
            jp = (j < N) ? j+1 : j
            kp = (k < N) ? k+1 : k
            im = (i > 1) ? i-1 : i
            jm = (j > 1) ? j-1 : j
            km = (k > 1) ? k-1 : k

            @inbounds begin
                center    = u[i, j, k]
                laplacian = u[ip, j, k] + u[im, j, k] + 
                            u[i, jp, k] + u[i, jm, k] + 
                            u[i, j, kp] + u[i, j, km] - 
                            6.0 * center;

                u_step[i, j, k] = center + (coeff * laplacian)
            end
        end
        return nothing
    end


    local u, u_step, N, blocks, coeff, num_steps
    NVTX.@range "Julia-Stencil: Value Init" begin
        u, dx, num_steps = init_heat_equation(args)
        N = args["grid-size"]
        u_step = similar(u)
        coeff = ALPHA * DT / dx^2
        blocks = cld.(N, TPB_3D)
    end

    NVTX.@range "Julia-Stencil: Warm-Up Kernel" begin
        CUDA.@sync @cuda threads=TPB_3D blocks=blocks stencil_kernel!(u, u_step, N, coeff)
    end

    NVTX.@range "Julia-Stencil: Main Kernel" begin
        elapsed = CUDA.@elapsed begin
            for _ in 1:num_steps
                @cuda threads=TPB_3D blocks=blocks stencil_kernel!(u, u_step, N, coeff)
                u, u_step = u_step, u
            end
        end
        @printf("Runtime: %.3f ms\n", 1000 * elapsed)
    end
    
    return sum(u)
end


if abspath(PROGRAM_FILE) == @__FILE__
    error("""
    ERROR: this module is not intended to be executed directly.
    Please run solver.jl instead.
    """)
end

end
