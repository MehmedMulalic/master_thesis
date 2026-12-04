#ifndef SYCL_METHODS_H_
#define SYCL_METHODS_H_

#pragma once

#include <chrono>
#include <sycl/sycl.hpp>
#include "ParsedArgs.hpp"
#include "philox.cuh"

#define K_E   8.987551786214e9f    // https://en.wikipedia.org/wiki/Coulomb%27s_law
#define ALPHA 1.6563e-4f           // Thermal diffusivity of pure silver (99.9%) (m^2/s)
#define DT    0.0003f              // Time step (s)

struct CSR {
    int n;
    int *row_ptr, *col;
    float *val;
};

struct Timing {
    double cpu_miliseconds;
    double gpu_miliseconds;
};

inline int gpu_selector(sycl::queue q) {
    try {
        if (!q.get_device().has(sycl::aspect::gpu))
            throw std::runtime_error("No GPU device available");

        std::cout << "Running on " << q.get_device().get_info<sycl::info::device::name>() << std::endl;

        return 0;
    } catch (std::exception &e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        return 1;
    }
}

template <typename Kernel>
Timing timed_kernel(sycl::range<3> range, Kernel kernel) {
    sycl::queue q{
        sycl::gpu_selector_v,
        sycl::property::queue::enable_profiling{}
    };

    int err = gpu_selector(q);
    if (err) {
        std::exit(EXIT_FAILURE);
    }

    auto cpu_start = std::chrono::steady_clock::now();

    auto event = q.parallel_for(range, kernel);
    event.wait();

    auto cpu_end = std::chrono::steady_clock::now();

    auto gpu_start = event.template get_profiling_info<sycl::info::event_profiling::command_start>();
    auto gpu_end = event.template get_profiling_info<sycl::info::event_profiling::command_end>();

    return {
        std::chrono::duration<double>(cpu_end - cpu_start).count() * 1000,
        static_cast<double>(gpu_end - gpu_start) / 1e6
    };
}

double sycl_monte_carlo(const ParsedArgs& args);
double sycl_conjugate_gradient(const ParsedArgs& args);
double sycl_dcs(const ParsedArgs& args);
double sycl_spectral(const ParsedArgs& args);
double sycl_spmv(const ParsedArgs& args);
double sycl_stencil(const ParsedArgs& args);

#endif
