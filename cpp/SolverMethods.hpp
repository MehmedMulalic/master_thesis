#ifndef CPP_SOLVER_METHODS_H_
#define CPP_SOLVER_METHODS_H_

#pragma once

#include "Common.hpp"

struct SlabResult {
    uint64_t transmitted, reflected, absorbed, steps;
    double runtime_ms;
};

SlabResult cuda_monte_carlo(const ParsedArgs &args);
double cuda_conjugate_gradient(const ParsedArgs &args);
double cuda_dcs(const ParsedArgs &args);
double cuda_spectral(const ParsedArgs &args);
double cuda_spmv(const ParsedArgs &args);
double cuda_stencil(const ParsedArgs &args);

SlabResult sycl_monte_carlo(const ParsedArgs& args);
double sycl_conjugate_gradient(const ParsedArgs& args);
double sycl_dcs(const ParsedArgs& args);
double sycl_spectral(const ParsedArgs& args);
double sycl_spmv(const ParsedArgs& args);
double sycl_stencil(const ParsedArgs& args);

#endif
