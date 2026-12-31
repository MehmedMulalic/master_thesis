#ifndef SYCL_METHODS_H_
#define SYCL_METHODS_H_

#pragma once

#include <sycl/sycl.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include "Common.hpp"
#include "Philox.cuh"

#define TPB   256
#define TPB_3D (4, 8, 8)
#define K_E   8.987551786214e9    // https://en.wikipedia.org/wiki/Coulomb%27s_law
#define ALPHA 1.6563e-4           // Thermal diffusivity of pure silver (99.9%) (m^2/s)
#define DT    0.0003              // Time step (s)

#define GET_BLOCKS(size) (((size) + TPB - 1) / TPB)

struct CSR {
    int n;
    int *row_ptr, *col;
    double *val;
};

struct Timing {
    double cpu_miliseconds;
    double gpu_miliseconds;
};

inline void gpu_selector(const sycl::device& device) {
    if (!device.has(sycl::aspect::gpu))
        throw std::runtime_error("No GPU device available");
    if (!device.has(sycl::aspect::fp64))
        throw std::runtime_error("SYCL requires an FP64 GPU");
    if (!device.has(sycl::aspect::usm_device_allocations))
        throw std::runtime_error("SYCL requires device USM");

    std::cout << "Running on " << device.get_info<sycl::info::device::name>() << std::endl;
}

template <typename Kernel>
Timing timed_kernel(sycl::range<3> range, Kernel kernel) {
    sycl::queue q{
        sycl::gpu_selector_v,
        sycl::property::queue::enable_profiling{}
    };

    gpu_selector(q.get_device());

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

#endif
