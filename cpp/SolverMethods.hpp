#ifndef CPP_SOLVER_METHODS_H_
#define CPP_SOLVER_METHODS_H_

#pragma once

#include <variant>
#include "Common.hpp"

void begin_measurement();
void end_measurement();

struct SlabResult {
    uint64_t transmitted, reflected, absorbed, steps;
};

using Result = std::variant<double, SlabResult>;

struct MethodResult {
    double runtime_ms;
    Result result;
};

MethodResult cuda_monte_carlo(const ParsedArgs& args);
MethodResult cuda_conjugate_gradient(const ParsedArgs& args);
MethodResult cuda_dcs(const ParsedArgs& args);
MethodResult cuda_spectral(const ParsedArgs& args);
MethodResult cuda_spmv(const ParsedArgs& args);
MethodResult cuda_stencil(const ParsedArgs& args);

MethodResult sycl_monte_carlo(const ParsedArgs& args);
MethodResult sycl_conjugate_gradient(const ParsedArgs& args);
MethodResult sycl_dcs(const ParsedArgs& args);
MethodResult sycl_spectral(const ParsedArgs& args);
MethodResult sycl_spmv(const ParsedArgs& args);
MethodResult sycl_stencil(const ParsedArgs& args);

#endif
