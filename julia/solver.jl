# Run with the following: env -u LD_LIBRARY_PATH julia --project=. solver.jl --workload X
include("JuliaMethods.jl")

using .JuliaMethods
using BenchmarkTools
using CUDA
using Random
using ArgParse

const SAMPLES = 10

const NUM_METHOD = Dict(
    "mc"        => "Monte Carlo",
    "cg"        => "Conjugate Gradient",
    "dcs"       => "Direct Coulomb Summation",
    "spectral"  => "Spectral",
    "spmv"      => "Sparse Matrix-Vector Multiplication",
    "stencil"   => "Stencil",
)

const workload_map = Dict(
    "mc"        => julia_monte_carlo,
    "cg"        => julia_conjugate_gradient,
    "dcs"       => julia_dcs,
    "spectral"  => julia_spectral,
    "spmv"      => julia_spmv,
    "stencil"   => julia_stencil,
)

function parse_cli()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--workload"
            range_tester = x -> x in ["mc", "cg", "dcs", "spectral", "spmv", "stencil"]
            arg_type = String
            required = true
            help = "Numerical method to calculate: " *
                "Monte Carlo, Conjugate Gradient, Direct Coulomb Simulation, " *
                "Spectral, Sparse Matrix Vector, Stencil."

        # "--validate"
        #     action = "store_true"
        #     help = "Run a CPU reference calculation and compare the result. BROKEN"

        ### Workload specific arguments

        "--seed"
            arg_type = UInt64
            default = UInt64(42)
        "--slab-width"
            arg_type = Float64
            default = 1.0
        "--p-scatter"
            arg_type = Float64
            default = 0.8
        "--sigma-t"
            arg_type = Float64
            default = 1.0
        "--N"
            arg_type = Int
            default = 100
            help = "CG problem size"

        # Conjugate Gradient
        "--maxiter"
            arg_type = Int
            default = 1000
            help = "Maximum number of iterations for the Conjugate Gradient. " *
                "Default is 1000."

        "--tol"
            arg_type = Float64
            default = 1e-10
            help = "Convergence tolerance for the Conjugate Gradient. Default is 1e-10."

        # DCS
        "--particle-count"
            arg_type = Int
            default = 5000
            help = "Number of particles for DCS and MC"

        # Heat Equation
        "--grid-size"
            arg_type = Int
            help = "Number of grid points along each spatial dimension needed to solve the Heat Equation."

        "--iterations"
            arg_type = Int
            default = 200
            help = "Amount of iterations for Sparse Matrix-Vector Multiplication. " *
                "Default is 200."
    end

    args = parse_args(s)

    if args["workload"] in ["dcs", "spectral", "stencil"]
        if isnothing(args["grid-size"]) || args["grid-size"] <= 0
            error("Grid size must be a positive integer.")
        end
    end

    1 <= args["particle-count"] <= typemax(UInt32) || error("Invalid particle count")
    0 < args["slab-width"] < Inf || error("Invalid slab width")
    0 < args["sigma-t"] < Inf || error("Invalid cross section")
    0 <= args["p-scatter"] <= 1 || error("Invalid scattering probability")
    return args
end

Random.seed!()
CUDA.allowscalar(false)
args = parse_cli()

implementation = workload_map[args["workload"]]
implementation(args)
# warm up runs
# CUDA.@sync implementation(args)
# _ = @benchmark CUDA.@sync(implementation($args)) samples=SAMPLES evals=1

# results = @benchmark CUDA.@sync(implementation($args)) samples=SAMPLES evals=1
# CUDA.synchronize()
# profile = CUDA.@profile implementation(args)

# display(results)
# display(profile)
