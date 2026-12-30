#include <cmath>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nvml.h>
#include <CLI/CLI.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>

#include "SolverMethods.hpp"
#include "Common.hpp"

#define MONITOR_INTERVAL_MILIS 10

using WorkloadFn = std::function<double(const ParsedArgs&)>;

static const std::unordered_map<std::string, std::string> num_method_map = {
    {"mc"        , "Monte Carlo"},
    {"cg"        , "Conjugate Gradient"},
    {"dcs"       , "Direct Coulomb Summation"},
    {"spectral"  , "Spectral"},
    {"spmv"      , "Sparse Matrix-Vector Multiplication"},
    {"stencil"   , "Stencil"}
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

inline WorkloadFn get_workload(ParsedArgs args, std::unordered_map<std::string, WorkloadFn> workload_map) {
    auto it = workload_map.find(args.workload);
    if (it == workload_map.end()) throw std::runtime_error("Unknown workload");

    return it->second;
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

struct Summary {
    unsigned int    gpu_max       = 0;
    double          gpu_avg       = 0.0;
    unsigned int    mem_util_max  = 0;
    double          mem_util_avg  = 0.0;
    double          power_max     = 0.0;
    double          power_avg     = 0.0;
    int             n_samples     = 0;
};

std::ostream& operator<<(std::ostream& os, const Summary& summary) {
    os << "* GPU Summary:\n"
       << "  - Max GPU Utilizaiton:             " << summary.gpu_max << " %\n"
       << "  - Avg GPU Utilization:             " << summary.gpu_avg << " %\n"
       << "  - Max Memory Utilization:          " << summary.mem_util_max << " %\n"
       << "  - Avg Memory Utilization:          " << summary.mem_util_avg << " %\n"
       << "  - Max Power Consumption:           " << summary.power_max << " W\n"
       << "  - Avg Power Consumption:           " << summary.power_avg << " W\n"
       << "  - Number of samples:               " << summary.n_samples << '\n';

    return os;
}

struct GpuSample {
    unsigned int gpu_util;
    unsigned int mem_util;
    unsigned long long mem_used;
    unsigned long long mem_total;
    double power_w;
};

class GpuMonitor {
public:
    GpuMonitor() {
        nvmlInit();
        nvmlDeviceGetHandleByIndex(0, &handle_);

        char name[NVML_DEVICE_NAME_BUFFER_SIZE];
        nvmlDeviceGetName(handle_, name, sizeof(name));
        device_name_ = name;

        char driver[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
        nvmlSystemGetDriverVersion(driver, sizeof(driver));
        driver_version_ = driver;
    }

    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;

    ~GpuMonitor() {
        if (thread_.joinable()) {
            stop_flag_.store(true);
            thread_.join();
        }

        nvmlShutdown();
    }

    const std::string& device_name()    const { return device_name_; }
    const std::string& driver_version() const { return driver_version_; }

    void start() {
        nvmlUtilization_t warmup{};
        nvmlDeviceGetUtilizationRates(handle_, &warmup);
        ready_flag_.store(true);
        thread_ = std::thread(&GpuMonitor::run, this);
    }

    bool wait_ready(std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) const {
        auto start = std::chrono::steady_clock::now();

        while (!ready_flag_.load()) {
            if (std::chrono::steady_clock::now() - start > timeout) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        return true;
    }

    void stop() {
        stop_flag_.store(true);
        if (thread_.joinable()) thread_.join();
        summary_ = compute_summary();
    }

    GpuSample latest() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_;
    }

    Summary summary() const { return summary_; }

private:
    void run() {
        while (!stop_flag_.load()) {
            nvmlUtilization_t util{};
            nvmlMemory_t mem{};
            unsigned int power_mw = 0;

            nvmlDeviceGetUtilizationRates(handle_, &util);
            nvmlDeviceGetMemoryInfo(handle_, &mem);
            nvmlDeviceGetPowerUsage(handle_, &power_mw);

            GpuSample sample{
                util.gpu, util.memory, mem.used, mem.total, power_mw / 1000.0
            };

            {
                std::lock_guard<std::mutex> lock(mutex_);
                current_ = sample;
            }

            gpu_samples_.push_back(util.gpu);
            mem_util_samples_.push_back(util.memory);
            power_samples_.push_back(power_mw / 1000.0);

            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }

    Summary compute_summary() const {
        Summary s{};
        s.n_samples = gpu_samples_.size();
        if (s.n_samples == 0) return s;

        s.gpu_max = *std::max_element(gpu_samples_.begin(), gpu_samples_.end());
        s.gpu_avg = std::accumulate(gpu_samples_.begin(), gpu_samples_.end(), 0.0)
                    / static_cast<double>(s.n_samples);
        s.mem_util_max = *std::max_element(mem_util_samples_.begin(), mem_util_samples_.end());
        s.mem_util_avg = std::accumulate(mem_util_samples_.begin(), mem_util_samples_.end(), 0.0)
                    / static_cast<double>(s.n_samples);
        
        s.power_max = *std::max_element(power_samples_.begin(), power_samples_.end());
        s.power_avg = std::accumulate(power_samples_.begin(), power_samples_.end(), 0.0)
                    / static_cast<double>(s.n_samples);
        
        return s;
    }

    nvmlDevice_t handle_{};
    std::string device_name_;
    std::string driver_version_;
    
    std::atomic<bool> ready_flag_{false};
    std::atomic<bool> stop_flag_{false};
    std::thread thread_;

    mutable std::mutex mutex_;
    GpuSample current_{};

    std::vector<unsigned int> gpu_samples_;
    std::vector<unsigned int> mem_util_samples_;
    std::vector<double> power_samples_;

    Summary summary_{};
};

int main(int argc, char** argv) {
    ParsedArgs args = parse_args(argc, argv);
    init_logging("CppSolver.log");
    
    spdlog::info("");
    spdlog::info("{:#40}", "");
    spdlog::info("Framework       : {}", args.framework);
    spdlog::info("Workload        : {}\n", num_method_map.at(args.workload));

    GpuMonitor monitor;
    monitor.start();
    monitor.wait_ready();

    WorkloadFn workload;
    if (args.framework == "cuda") {
        const std::unordered_map<std::string, WorkloadFn> workload_map = {
            {"mc"        , cuda_monte_carlo},
            {"cg"        , cuda_conjugate_gradient},
            {"dcs"       , cuda_dcs},
            {"spectral"  , cuda_spectral},
            {"spmv"      , cuda_spmv},
            {"stencil"   , cuda_stencil},
        };
        workload = get_workload(args, workload_map);
    }
    else if (args.framework == "sycl") {
        const std::unordered_map<std::string, WorkloadFn> workload_map = {
            {"mc"        , sycl_monte_carlo},
            {"cg"        , sycl_conjugate_gradient},
            {"dcs"       , sycl_dcs},
            {"spectral"  , sycl_spectral},
            {"spmv"      , sycl_spmv},
            {"stencil"   , sycl_stencil},
        };
        workload = get_workload(args, workload_map);
    }
    else {
        throw std::runtime_error("Unknown framework");
    }

    try {
        double result = workload(args);
        printf("Result: %.17g\n", result);
    }
    catch (const std::exception& e) {
        std::cerr << "Workload execution failed: " << e.what() << std::endl;
        monitor.stop();
        return 1;
    }
    catch (...) {
        std::cerr << "Unknown error occurred during workload execution." << std::endl;
        monitor.stop();
        return 1;
    }

    monitor.stop();
    Summary s = monitor.summary();
    std::cout << s << std::endl;

    return 0;
}
