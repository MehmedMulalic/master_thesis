#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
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

constexpr auto LOG_FILE = "CppSolver.log";
constexpr std::chrono::milliseconds MONITOR_INTERVAL{10};

using WorkloadFn = std::function<MethodResult(const ParsedArgs&)>;

const std::unordered_map<std::string, std::string> FRAMEWORKS = {
    {"cuda", "CUDA"},
    {"sycl", "SYCL"}
};

const std::unordered_map<std::string, std::string> NUM_METHOD = {
    {"mc",       "Monte Carlo"},
    {"cg",       "Conjugate Gradient"},
    {"dcs",      "Direct Coulomb Summation"},
    {"spectral", "Spectral"},
    {"spmv",     "Sparse Matrix-Vector Multiplication"},
    {"stencil",  "Stencil"}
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
        ->check(CLI::IsMember(FRAMEWORKS));
    parser.add_option("--workload", args.workload)->required()
        ->check(CLI::IsMember(NUM_METHOD));
    parser.add_option("--seed", args.seed, "Unsigned 64-bit Philox seed.")
        ->check(CLI::NonNegativeNumber)->capture_default_str();

    parser.add_option("--N", args.N, "CG problem size.")->check(CLI::PositiveNumber)->capture_default_str();
    parser.add_option("--maxiter", args.maxiter, "CG iteration limit.")
        ->check(CLI::PositiveNumber)->capture_default_str();
    parser.add_option("--tol", args.tol, "CG relative tolerance.")->capture_default_str();

    parser.add_option("--grid-size", args.grid_size, "Points per axis for DCS or heat.")
        ->check(CLI::PositiveNumber);
    parser.add_option("--t-final", args.t_final, "Heat simulation duration in minutes.")->capture_default_str();

    parser.add_option("--particle-count", args.particle_count, "Particles (MC 16,777,216; DCS 16,384).")
        ->check(CLI::PositiveNumber);
    parser.add_option("--domain", args.domain, "MC slab width.")->capture_default_str();
    parser.add_option("--sigma-t", args.sigma_t, "MC total cross section.")->capture_default_str();
    parser.add_option("--p-scatter", args.p_scatter, "MC scattering probability.")->capture_default_str();

    try {
        parser.parse(argc, argv);
        if (!args.particle_count)
            args.particle_count = args.workload == "mc" ? (1 << 24) : (1 << 14);
        for (const auto& [flag, value] : {
            std::pair{"--tol", args.tol}, std::pair{"--t-final", args.t_final},
            std::pair{"--domain", args.domain}, std::pair{"--sigma-t", args.sigma_t}
        }) {
            if (!std::isfinite(value) || value <= 0)
                throw CLI::ValidationError(flag, "must be finite and positive");
        }

        if (!(args.p_scatter >= 0 && args.p_scatter <= 1))
            throw CLI::ValidationError("--p-scatter", "must be between 0 and 1");
        if ((args.workload == "dcs" || args.workload == "stencil" ||
             args.workload == "spmv" || args.workload == "spectral") && args.grid_size < 2)
            throw CLI::ValidationError("--grid-size", "must be at least 2");
    } catch (const CLI::ParseError &e) {
        std::exit(parser.exit(e));
    }
    return args;
}

const WorkloadFn& framework_implementation(const ParsedArgs& args) {
    static const std::unordered_map<std::string, WorkloadFn> cuda_methods = {
        {"mc", cuda_monte_carlo},
        {"cg", cuda_conjugate_gradient},
        {"dcs", cuda_dcs},
        {"spectral", cuda_spectral},
        {"spmv", cuda_spmv},
        {"stencil", cuda_stencil}
    };
    static const std::unordered_map<std::string, WorkloadFn> sycl_methods = {
        {"mc", sycl_monte_carlo},
        {"cg", sycl_conjugate_gradient},
        {"dcs", sycl_dcs},
        {"spectral", sycl_spectral},
        {"spmv", sycl_spmv},
        {"stencil", sycl_stencil}
    };
    const auto& workload_map = args.framework == "cuda" ? cuda_methods : sycl_methods;
    return workload_map.at(args.workload);
}

struct WorkloadResult {
    double runtime_ms;
    uint32_t particle_count;
    Result result;
};

WorkloadResult workload(const ParsedArgs& args) {
    const auto& implementation = framework_implementation(args);
    const auto [runtime_ms, result] = implementation(args);
    return {runtime_ms, args.particle_count, result};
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
};

namespace {
std::mutex sampling_mutex;
std::condition_variable sampling_changed;
bool measuring = false;
}

void print_gpu(double gpu, const nvmlMemory_t& mem) {
    constexpr double gb = 1024.0 * 1024 * 1024;
    std::printf("\rGPU: %3.1f%% | VRAM: %.2f/%.2f GB (%.1f%%)",
                gpu, mem.used / gb, mem.total / gb, 100.0 * mem.used / mem.total);
    std::fflush(stdout);
}

class GpuMonitor {
public:
    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    GpuMonitor() = default;
    ~GpuMonitor() {
        request_stop();
        if (worker_.valid()) worker_.wait();
        if (!nvml_initialized_) return;
        const auto status = nvmlShutdown();
        if (status != NVML_SUCCESS)
            spdlog::error("nvmlShutdown: {}", nvmlErrorString(status));
    }

    void start(const std::string& bus_id) {
        std::promise<void> ready;
        auto ready_future = ready.get_future();
        worker_ = std::async(std::launch::async, &GpuMonitor::monitor_gpu, this, bus_id, std::move(ready));
        if (ready_future.wait_for(std::chrono::seconds(30)) == std::future_status::timeout) {
            spdlog::error("GPU monitor initialization timed out after 30 seconds");
            spdlog::default_logger()->flush();
            std::_Exit(EXIT_FAILURE);
        }
        ready_future.get(); // Wait for monitor init
    }

    Summary stop() {
        request_stop();
        if (worker_.wait_for(std::chrono::seconds(30)) == std::future_status::timeout) {
            spdlog::error("GPU monitor failed to stop");
            spdlog::default_logger()->flush();
            std::_Exit(EXIT_FAILURE);
        }
        return worker_.get();
    }

private:
    void request_stop() {
        {
            std::lock_guard lock(sampling_mutex);
            stop_flag_ = true;
        }
        sampling_changed.notify_one();
    }

    struct Sample {
        nvmlUtilization_t util{};
        nvmlMemory_t mem{};
        unsigned int power_mw = 0;
    };

    Sample sample() const {
        Sample s;
        check_nvml(nvmlDeviceGetUtilizationRates(handle_, &s.util), "nvmlDeviceGetUtilizationRates");
        check_nvml(nvmlDeviceGetMemoryInfo(handle_, &s.mem), "nvmlDeviceGetMemoryInfo");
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

    Summary monitor_gpu(const std::string& bus_id, std::promise<void> ready) {
        try {
            initialize(bus_id);
        } catch (...) {
            ready.set_exception(std::current_exception());
            throw;
        }
        ready.set_value();
        Summary summary;

        // Wait until kernel starts then gather samples
        std::unique_lock lock(sampling_mutex);
        sampling_changed.wait(lock, [this] { return measuring || stop_flag_; });

        while (measuring && !stop_flag_) {
            lock.unlock();
            const Sample s = sample();
            lock.lock();
            if (!measuring || stop_flag_) break;

            const double watts = s.power_mw / 1000.0;
            ++summary.samples;
            summary.gpu_max = std::max(summary.gpu_max, s.util.gpu);
            summary.mem_max = std::max(summary.mem_max, s.util.memory);
            summary.power_max = std::max(summary.power_max, watts);
            summary.gpu_sum += s.util.gpu;
            summary.mem_sum += s.util.memory;
            summary.power_sum += watts;

            lock.unlock();
            print_gpu(s.util.gpu, s.mem);
            lock.lock();
            sampling_changed.wait_for(lock, MONITOR_INTERVAL,
                                      [this] { return !measuring || stop_flag_; });
        }
        return summary;
    }

    bool nvml_initialized_ = false;
    nvmlDevice_t handle_{};
    bool stop_flag_ = false;
    std::future<Summary> worker_;
};

void begin_measurement() {
    {
        std::lock_guard lock(sampling_mutex);
        measuring = true;
    }
    sampling_changed.notify_one();
}

void end_measurement() {
    {
        std::lock_guard lock(sampling_mutex);
        measuring = false;
    }
    sampling_changed.notify_one();
}

void print_summary(const Summary& message) {
    const auto n = message.samples;
    spdlog::info("GPU Summary ({} samples)", n);
    if (!n) return;

    spdlog::info("");
    spdlog::info("Max GPU Utilization     :    {:.2f}%", double(message.gpu_max));
    spdlog::info("Avg GPU Utilization     :    {:.2f}%", message.gpu_sum / n);
    spdlog::info("Max Memory Utilization  :    {:.2f}%", double(message.mem_max));
    spdlog::info("Avg Memory Utilization  :    {:.2f}%", message.mem_sum / n);
    spdlog::info("Max Power               :    {:.2f} W", message.power_max);
    spdlog::info("Avg Power               :    {:.2f} W", message.power_sum / n);
}

void print_workload(const WorkloadResult& message) {
    std::printf("\r%100s\r", "");
    spdlog::info("");

    const double runtime = message.runtime_ms;
    if (!std::isfinite(runtime) || runtime < 0)
        throw std::runtime_error("Invalid GPU runtime");
    spdlog::info("  * Runtime: {:.17g} ms", runtime);

    const auto& result = message.result;
    if (const auto* slab = std::get_if<SlabResult>(&result)) {
        const auto n = message.particle_count;
        if (slab->transmitted + slab->reflected + slab->absorbed != n || slab->steps < n)
            throw std::runtime_error("Invalid slab tallies");

        spdlog::info("transmitted={} reflected={} absorbed={} steps={}",
                     slab->transmitted, slab->reflected, slab->absorbed, slab->steps);
        spdlog::info("Result (transmission probability): {:.17g}", double(slab->transmitted) / n);
    } else {
        const auto value = std::get<double>(result);
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite result");
        spdlog::info("  * Result: {:.17g}", value);
    }
    spdlog::info("");
}

int main(int argc, char** argv) {
    try {
        const ParsedArgs args = parse_args(argc, argv);
        init_logging(LOG_FILE);

        spdlog::info("");
        spdlog::info("{}", std::string(40, '#'));
        spdlog::info("Framework       : {}", FRAMEWORKS.at(args.framework));
        spdlog::info("Workload        : {}\n", NUM_METHOD.at(args.workload));
        spdlog::info("Parameters: framework={}, workload={}, seed={}, N={}, maxiter={}, tol={}, "
                     "grid_size={}, t_final={}, particle_count={}, domain={}, sigma_t={}, p_scatter={}",
                     args.framework, args.workload, args.seed, args.N, args.maxiter, args.tol,
                     args.grid_size, args.t_final, args.particle_count, args.domain, args.sigma_t, args.p_scatter);

        GpuMonitor monitor;
        const auto bus_id = cuda_bus_id();
        if (args.framework == "sycl") //TODO: Should I add device selection on multi-gpu environments?
            spdlog::warn("Monitoring CUDA device {}. SYCL selects its GPU independently.", bus_id);

        monitor.start(bus_id);
        spdlog::info("Workload PID      : {}", getpid());

        const WorkloadResult message = workload(args);
        const Summary summary = monitor.stop();
        print_workload(message);
        print_summary(summary);
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        spdlog::error("Solver failed: {}", e.what());
    } catch (...) {
        spdlog::error("Unknown solver error");
    }
    return EXIT_FAILURE;
}
