# Run with the following: env -u LD_LIBRARY_PATH julia --project=. solver.jl --workload X
include("JuliaMethods.jl")

using .JuliaMethods
using BenchmarkTools
using CUDA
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
const WORKLOAD_MAP = Dict(
    "mc"        => julia_monte_carlo,
    "cg"        => julia_conjugate_gradient,
    "dcs"       => julia_dcs,
    "spectral"  => julia_spectral,
    "spmv"      => julia_spmv,
    "stencil"   => julia_stencil,
)

function parse_cli(argv=ARGS)
    s = ArgParseSettings(description="Run a GPU workload.")
    @add_arg_table! s begin
        "--workload"
            arg_type = String
            required = true
            range_tester = x -> haskey(NUM_METHOD, x)
        "--seed"
            arg_type = UInt64
            default = UInt64(42)
            help = "Unsigned 64-bit Philox seed."

        "--N"
            arg_type = Int
            default = 100
            range_tester = x -> 1 <= x <= typemax(Int32)
            help = "CG problem size."
        "--maxiter"
            arg_type = Int
            default = 5000
            range_tester = x -> 1 <= x <= typemax(UInt32)
            help = "CG iteration limit."
        "--tol"
            arg_type = Float64
            default = 1e-10
            range_tester = x -> 0 < x < Inf
            help = "CG relative tolerance."

        "--grid-size"
            arg_type = Int
            range_tester = x -> 1 <= x <= typemax(UInt32)
            help = "Points per axis for DCS or heat."
        "--t-final"
            arg_type = Float64
            default = 5.0
            range_tester = x -> 0 < x < Inf
            help = "Heat simulation duration in minutes."

        "--particle-count"
            arg_type = Int
            default = 5000
            range_tester = x -> 1 <= x <= typemax(UInt32)
            help = "Particles for MC or DCS."
        "--domain"
            arg_type = Float64
            default = 1.0
            range_tester = x -> 0 < x < Inf
            help = "MC domain."
        "--sigma-t"
            arg_type = Float64
            default = 1.0
            range_tester = x -> 0 < x < Inf
            help = "MC total cross section."
        "--p-scatter"
            arg_type = Float64
            default = 0.8
            range_tester = x -> 0 <= x <= 1
            help = "MC scattering probability."
    end

    args = parse_args(argv, s)
    workload = args["workload"]
    if workload in ("dcs", "stencil", "spmv", "spectral") && something(args["grid-size"], 0) < 2
        println(stderr, "--grid-size must be at least 2")
        exit(2)
    end

    return args
end

report_result(result::Number, args) = println("Result: ", result)
function report_result(slab::NamedTuple, args)
    (; transmitted, reflected, absorbed, steps, runtime_ms) = slab
    n = args["particle-count"]
    (transmitted + reflected + absorbed == n && steps >= n) || error("Invalid slab tallies")
    println("Runtime: $runtime_ms ms")
    println("transmitted=$transmitted reflected=$reflected absorbed=$absorbed steps=$steps")
    println("Result (transmission probability): ", transmitted / n)
end

CUDA.allowscalar(false)
args = parse_cli()

implementation = WORKLOAD_MAP[args["workload"]]
report_result(implementation(args), args)
# warm up runs
# CUDA.@sync implementation(args)
# _ = @benchmark CUDA.@sync(implementation($args)) samples=SAMPLES evals=1

# results = @benchmark CUDA.@sync(implementation($args)) samples=SAMPLES evals=1
# CUDA.synchronize()
# profile = CUDA.@profile implementation(args)

# display(results)
# display(profile)
