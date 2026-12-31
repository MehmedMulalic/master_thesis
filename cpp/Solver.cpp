#include <cmath>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <cuda_runtime_api.h>
#include <nvml.h>
#include <CLI/CLI.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>

#include "SolverMethods.hpp"
#include "Common.hpp"

constexpr std::chrono::milliseconds MONITOR_INTERVAL{10};

using Result = std::variant<double, SlabResult>;
using WorkloadFn = std::function<Result(const ParsedArgs&)>;

struct Method {
    const char* name;
    WorkloadFn cuda;
    WorkloadFn sycl;
};

const std::unordered_map<std::string, Method> methods = {
    {"mc",       {"Monte Carlo", cuda_monte_carlo, sycl_monte_carlo}},
    {"cg",       {"Conjugate Gradient", cuda_conjugate_gradient, sycl_conjugate_gradient}},
    {"dcs",      {"Direct Coulomb Summation", cuda_dcs, sycl_dcs}},
    {"spectral", {"Spectral", cuda_spectral, sycl_spectral}},
    {"spmv",     {"Sparse Matrix-Vector Multiplication", cuda_spmv, sycl_spmv}},
    {"stencil",  {"Stencil", cuda_stencil, sycl_stencil}}
};

inline void init_logging(const std::string& log_file) {
    auto console_sink = std::make_shared<spdlog::sinks::stdout_sink_mt>();
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file, false);
    std::vector<spdlog::sink_ptr> sinks{console_sink, file_sink};

    auto logger = std::make_shared<spdlog::logger>("root", sinks.begin(), sinks.end());
    logger->set_level(spdlog::level::info);
    logger->set_pattern("%Y-%m-%d %H:%M:%S - %v");
    
    spdlog::set_default_logger(logger);
}

ParsedArgs parse_args(int argc, char** argv) {
    CLI::App parser{"Run a GPU workload."};
    ParsedArgs args;

    parser.add_option("--framework", args.framework)->required()
        ->check(CLI::IsMember({"cuda", "sycl"}));
    parser.add_option("--workload", args.workload)->required()
        ->check(CLI::IsMember({"mc", "cg", "dcs", "spectral", "spmv", "stencil"}));
    parser.add_option("--seed", args.seed, "Unsigned 64-bit Philox seed.")
        ->check(CLI::NonNegativeNumber)->capture_default_str();

    parser.add_option("--N", args.N, "CG problem size.")->check(CLI::PositiveNumber)->capture_default_str();
    parser.add_option("--maxiter", args.maxiter, "CG iteration limit.")
        ->check(CLI::PositiveNumber)->capture_default_str();
    parser.add_option("--tol", args.tol, "CG relative tolerance.")->capture_default_str();

    parser.add_option("--grid-size", args.grid_size, "Points per axis for DCS or heat.")
        ->check(CLI::PositiveNumber);
    parser.add_option("--t-final", args.t_final, "Heat simulation duration in minutes.")->capture_default_str();

    parser.add_option("--particle-count", args.particle_count, "Number of particles for MC or DCS.")
        ->check(CLI::PositiveNumber)->capture_default_str();
    parser.add_option("--domain", args.domain, "MC slab width.")->capture_default_str();
    parser.add_option("--sigma-t", args.sigma_t, "MC total cross section.")->capture_default_str();
    parser.add_option("--p-scatter", args.p_scatter, "MC scattering probability.")->capture_default_str();

    try {
        parser.parse(argc, argv);
        auto positive = [](const char* option, double value) {
            if (!std::isfinite(value) || value <= 0)
                throw CLI::ValidationError(option, "must be finite and positive");
        };
        positive("--tol", args.tol);
        positive("--t-final", args.t_final);
        positive("--domain", args.domain);
        positive("--sigma-t", args.sigma_t);

        if (!(args.p_scatter >= 0 && args.p_scatter <= 1))
            throw CLI::ValidationError("--p-scatter", "must be between 0 and 1");
        if ((args.workload == "dcs" || args.workload == "stencil" || args.workload == "spmv" || args.workload == "spectral") && args.grid_size < 2)
            throw CLI::ValidationError("--grid-size", "must be at least 2");
    } catch (const CLI::ParseError &e) {
        std::exit(parser.exit(e));
    }
    return args;
}

void check_nvml(nvmlReturn_t status, const char* operation) {
    if (status != NVML_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + nvmlErrorString(status));
}

std::string cuda_bus_id() {
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("cudaGetDevice: ") + cudaGetErrorString(status));

    char id[32]{};
    status = cudaDeviceGetPCIBusId(id, sizeof(id), device);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("cudaDeviceGetPCIBusId: ") + cudaGetErrorString(status));
    return id;
}

struct Summary {
    std::size_t samples = 0;
    unsigned int gpu_max = 0, mem_max = 0;
    double gpu_sum = 0.0, mem_sum = 0.0;
    double power_max = 0.0, power_sum = 0.0;

    void print() const {
        if (samples == 0) {
            spdlog::warn("Workload finished before the first GPU sample");
            return;
        }
        spdlog::info("GPU summary ({} samples)", samples);
        spdlog::info("GPU utilization     : max {}%, avg {:.2f}%", gpu_max, gpu_sum / samples);
        spdlog::info("Memory utilization  : max {}%, avg {:.2f}%", mem_max, mem_sum / samples);
        spdlog::info("Power               : max {:.2f} W, avg {:.2f} W", power_max, power_sum / samples);
    }
};

class GpuMonitor {
public:
    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    GpuMonitor() = default;
    ~GpuMonitor() {
        stop_flag_ = true;
        if (worker_.valid()) worker_.wait();
        if (!nvml_initialized_) return;
        const auto status = nvmlShutdown();
        if (status != NVML_SUCCESS)
            spdlog::error("nvmlShutdown: {}", nvmlErrorString(status));
    }

    void start(const std::string& bus_id) {
        std::promise<void> ready;
        auto ready_future = ready.get_future();
        worker_ = std::async(std::launch::async, &GpuMonitor::run, this, bus_id, std::move(ready));
        if (ready_future.wait_for(std::chrono::seconds(30)) == std::future_status::timeout) {
            spdlog::error("GPU monitor initialization timed out after 30 seconds");
            spdlog::default_logger()->flush();
            std::_Exit(EXIT_FAILURE);
        }
        ready_future.get(); // Wait until warm-up summary finishes
    }

    Summary stop() {
        stop_flag_ = true;
        return worker_.get(); 
    }

private:
    struct Sample {
        nvmlUtilization_t util{};
        unsigned int power_mw = 0;
    };

    Sample sample() const {
        Sample s;
        check_nvml(nvmlDeviceGetUtilizationRates(handle_, &s.util), "nvmlDeviceGetUtilizationRates");
        check_nvml(nvmlDeviceGetPowerUsage(handle_, &s.power_mw), "nvmlDeviceGetPowerUsage");
        return s;
    }

    void initialize(const std::string& bus_id) {
        check_nvml(nvmlInit(), "nvmlInit");
        nvml_initialized_ = true;
        check_nvml(nvmlDeviceGetHandleByPciBusId(bus_id.c_str(), &handle_),
                   "nvmlDeviceGetHandleByPciBusId");

        char name[NVML_DEVICE_NAME_BUFFER_SIZE]{};
        char driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE]{};
        check_nvml(nvmlDeviceGetName(handle_, name, sizeof(name)), "nvmlDeviceGetName");
        check_nvml(nvmlSystemGetDriverVersion(driver, sizeof(driver)), "nvmlSystemGetDriverVersion");
        spdlog::info("GPU name        : {} ({})", name, bus_id);
        spdlog::info("Driver version  : {}", driver);

        sample(); // Exclude the warm-up sample
    }

    Summary run(const std::string& bus_id, std::promise<void> ready) {
        try {
            initialize(bus_id);
        } catch (...) {
            ready.set_exception(std::current_exception());
            throw;
        }
        ready.set_value();

        Summary summary;
        while (!stop_flag_) {
            const Sample s = sample();
            const double watts = s.power_mw / 1000.0;
            ++summary.samples;
            summary.gpu_max = std::max(summary.gpu_max, s.util.gpu);
            summary.mem_max = std::max(summary.mem_max, s.util.memory);
            summary.power_max = std::max(summary.power_max, watts);
            summary.gpu_sum += s.util.gpu;
            summary.mem_sum += s.util.memory;
            summary.power_sum += watts;
            std::this_thread::sleep_for(MONITOR_INTERVAL);
        }
        return summary;
    }

    bool nvml_initialized_ = false;
    nvmlDevice_t handle_{};
    std::atomic<bool> stop_flag_{false};
    std::future<Summary> worker_;
};

void report_result(const Result& result, const ParsedArgs& args) {
    if (const auto* slab = std::get_if<SlabResult>(&result)) {
        const auto n = args.particle_count;
        if (slab->transmitted + slab->reflected + slab->absorbed != n || slab->steps < n)
            throw std::runtime_error("Invalid slab tallies");

        spdlog::info("Runtime: {:.3f} ms", slab->runtime_ms);
        spdlog::info("transmitted={} reflected={} absorbed={} steps={}",
                     slab->transmitted, slab->reflected, slab->absorbed, slab->steps);
        spdlog::info("Result (transmission probability): {:.17g}", double(slab->transmitted) / n);
    } else {
        if (!std::isfinite(std::get<double>(result))) throw std::runtime_error("Non-finite result");
        spdlog::info("Result: {:.17g}", std::get<double>(result));
    }
}

int main(int argc, char** argv) {
    try {
        const ParsedArgs args = parse_args(argc, argv);
        const Method& method = methods.at(args.workload);
        const WorkloadFn workload = args.framework == "cuda" ? method.cuda : method.sycl;
        init_logging("CppSolver.log");

        spdlog::info("{}", std::string(40, '#'));
        spdlog::info("Framework       : {}", args.framework);
        spdlog::info("Workload        : {}\n", method.name);

        GpuMonitor monitor;
        const auto bus_id = cuda_bus_id();
        if (args.framework == "sycl") //TODO: Should I add device selection on multi-gpu environments?
            spdlog::warn("Monitoring CUDA device {}. SYCL selects its GPU independently.", bus_id);

        monitor.start(bus_id);
        const Result result = workload(args);
        const Summary summary = monitor.stop();

        report_result(result, args);
        summary.print();
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        spdlog::error("Solver failed: {}", e.what());
    } catch (...) {
        spdlog::error("Unknown solver error");
    }
    return EXIT_FAILURE;
}
