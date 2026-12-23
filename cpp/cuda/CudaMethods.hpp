#ifndef CUDA_METHODS_H_
#define CUDA_METHODS_H_

#pragma once

#include "ParsedArgs.hpp"

struct HeatParams {
    int num_steps;
    double dx;
    double* d_u0;
};

double cuda_monte_carlo(const ParsedArgs &args);
double cuda_conjugate_gradient(const ParsedArgs &args);
double cuda_dcs(const ParsedArgs &args);
double cuda_spectral(const ParsedArgs &args);
double cuda_spmv(const ParsedArgs &args);
double cuda_stencil(const ParsedArgs &args);

#endif
