#ifndef PARSED_ARGS_H_
#define PARSED_ARGS_H_

#pragma once

#include <string>
#include <cstdint>

struct HeatParams {
    int num_steps;
    double dx;
    double* d_u0;
};

//? Treba li dodati USM/buffer opciju? jedan je vise lower-level, drugi vise high-level
struct ParsedArgs {
    std::string framework;
    std::string workload;
    uint64_t seed = 42u;

    int N            = 100;             // cg
    uint32_t maxiter = 5'000;           // cg
    double tol       = 1e-10;           // cg
    
    uint32_t grid_size = 0;             // heat equation
    double t_final     = 2.0;           // heat equation

    uint32_t particle_count = 0;        // dcs and monte carlo (workload-specific)
    double domain           = 1.0;      // monte carlo
    double sigma_t          = 1.0;      // monte carlo
    double p_scatter        = 0.8;      // monte carlo
};

#endif
