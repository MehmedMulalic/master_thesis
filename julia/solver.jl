# Run with the following: env -u LD_LIBRARY_PATH julia --project=. solver.jl --workload X
include("JuliaMethods.jl")
using .JuliaMethods
using CUDA
using ArgParse: ArgParseSettings, @add_arg_table!
import ArgParse
using Dates: now, format
using Printf: @sprintf

const LOG_FILE = joinpath(@__DIR__, "JuliaSolver.log")
const MONITOR_INTERVAL = 0.01

const NUM_METHOD = Dict(
    "mc"        => "Monte Carlo",
    "cg"        => "Conjugate Gradient",
    "dcs"       => "Direct Coulomb Summation",
    "spectral"  => "Spectral",
    "spmv"      => "Sparse Matrix-Vector Multiplication",
    "stencil"   => "Stencil",
)

function log_message(message)
    timestamp = format(now(), "yyyy-mm-dd HH:MM:SS")
    msg = "$timestamp - $message"
    println(msg)
    flush(stdout)
    open(LOG_FILE, "a") do io
        println(io, msg)
    end
end

function parse_args(argv=ARGS)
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
            default = 2.0
            range_tester = x -> 0 < x < Inf
            help = "Heat simulation duration in minutes."

        "--particle-count"
            arg_type = Int
            range_tester = x -> 1 <= x <= typemax(UInt32)
            help = "Particles (MC 16,777,216; DCS 16,384)."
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

    args = ArgParse.parse_args(argv, s)
    workload = args["workload"]
    if isnothing(args["particle-count"])
        args["particle-count"] = workload == "mc" ? 2^24 : 2^14
    end
    if workload in ("dcs", "stencil", "spmv", "spectral") && something(args["grid-size"], 0) < 2
        println(stderr, "--grid-size must be at least 2")
        exit(2)
    end

    return args
end

function framework_implementation(args)
    workload_map = Dict(
        "mc"        => julia_monte_carlo,
        "cg"        => julia_conjugate_gradient,
        "dcs"       => julia_dcs,
        "spectral"  => julia_spectral,
        "spmv"      => julia_spmv,
        "stencil"   => julia_stencil,
    )
    return workload_map[args["workload"]]
end

function workload(args)
    implementation = framework_implementation(args)
    runtime_ms, result = implementation(args)
    return (; runtime_ms, particle_count=args["particle-count"], result)
end

function monitor(device, ready_event, kernel_start_event)
    log_message("GPU name        : $(CUDA.NVML.name(device))")
    log_message("Driver version  : $(CUDA.NVML.driver_version())")
    return monitor_gpu(device, ready_event, kernel_start_event)
end

function sample_gpu(device)
    util = CUDA.NVML.utilization_rates(device)
    mem = CUDA.NVML.memory_info(device)
    power = CUDA.NVML.power_usage(device)
    return (; gpu=100 * util.compute, mem_util=100 * util.memory, power,
            mem_used=mem.used, mem_total=mem.total)
end

function monitor_gpu(device, ready_event, kernel_start_event)
    # Warm-up run
    sample_gpu(device)
    put!(ready_event, nothing)

    # Wait until kernel starts then gather samples
    wait(kernel_start_event)
    count = 0
    totals = maxima = (0.0, 0.0, 0.0)
    while JuliaMethods.measuring[]
        sample = sample_gpu(device)
        JuliaMethods.measuring[] || break

        values = (sample.gpu, sample.mem_util, sample.power)
        totals = totals .+ values
        maxima = max.(maxima, values)
        count += 1
        print_gpu(sample)
        sleep(MONITOR_INTERVAL)
    end
    return (; num_samples=count, totals, maxima)
end

function print_gpu(message)
    mem_used_gb = message.mem_used / 1024^3
    mem_total_gb = message.mem_total / 1024^3
    mem_percent = message.mem_used / message.mem_total * 100
    print(@sprintf("\rGPU: %3.1f%% | VRAM: %.2f/%.2f GB (%.1f%%)",
                   message.gpu, mem_used_gb, mem_total_gb, mem_percent))
    flush(stdout)
end

function print_summary(message)
    log_message("GPU Summary ($(message.num_samples) samples)")
    message.num_samples == 0 && return

    gpu_max, mem_util_max, power_max = message.maxima
    gpu_avg, mem_util_avg, power_avg = message.totals ./ message.num_samples
    log_message("")
    log_message(@sprintf("Max GPU Utilization     :    %.2f%%", gpu_max))
    log_message(@sprintf("Avg GPU Utilization     :    %.2f%%", gpu_avg))
    log_message(@sprintf("Max Memory Utilization  :    %.2f%%", mem_util_max))
    log_message(@sprintf("Avg Memory Utilization  :    %.2f%%", mem_util_avg))
    log_message(@sprintf("Max Power               :    %.2f W", power_max))
    log_message(@sprintf("Avg Power               :    %.2f W", power_avg))
end

function print_workload(message)
    print("\r", " "^100, "\r")
    log_message("")

    runtime = message.runtime_ms
    isfinite(runtime) && runtime >= 0 || error("Invalid GPU runtime")
    log_message(@sprintf("  * Runtime: %.17g ms", runtime))

    result = message.result
    if result isa NamedTuple
        (; transmitted, reflected, absorbed, steps) = result
        n = message.particle_count
        transmitted + reflected + absorbed == n && steps >= n || error("Invalid slab tallies")
        log_message("transmitted=$transmitted reflected=$reflected absorbed=$absorbed steps=$steps")
        log_message(@sprintf("Result (transmission probability): %.17g", transmitted / n))
    else
        isfinite(result) || error("Non-finite result")
        log_message(@sprintf("  * Result: %.17g", result))
    end
    log_message("")
end

function cleanup_monitor(monitor_process, kernel_start_event)
    JuliaMethods.measuring[] = false
    notify(kernel_start_event)  # Also wake the sampler if warm-up failed.
    timedwait(() -> istaskdone(monitor_process), 30) == :timed_out &&
        error("GPU monitor failed to stop")
    return fetch(monitor_process)
end

function main()
    args = parse_args()
    CUDA.allowscalar(false)

    log_message("")
    log_message("#"^40)
    log_message("Framework       : Julia")
    log_message("Workload        : $(NUM_METHOD[args["workload"]])\n")
    log_message("Parameters: $args")

    device = CUDA.NVML.Device(CUDA.parent_uuid(CUDA.device()))
    ready_event = Channel{Nothing}(1)
    kernel_start_event = JuliaMethods.measurement_started
    monitor_process = Threads.@spawn :default monitor(device, ready_event, kernel_start_event)
    status = timedwait(() -> isready(ready_event) || istaskdone(monitor_process), 30)
    if status == :timed_out
        notify(kernel_start_event)
        error("GPU monitor failed to initialize")
    end
    istaskfailed(monitor_process) && fetch(monitor_process)

    local message, summary
    try
        log_message("Workload PID      : $(getpid())")
        message = workload(args)
    finally
        summary = cleanup_monitor(monitor_process, kernel_start_event)
    end
    print_workload(message)
    print_summary(summary)
end

try
    main()
catch err
    log_message("Solver failed: $(sprint(showerror, err))")
    rethrow()
end
