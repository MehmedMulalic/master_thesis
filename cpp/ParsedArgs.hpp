#pragma once

#include <string>
#include <cstdint>

//? Treba li dodati USM/buffer opciju? kao dodatan validation?
struct ParsedArgs {
    std::string framework;
    std::string workload;
    int N = 100;
    int d = 50;
    float bound = 6.0;
    uint32_t maxiter = 5'000;
    double tol = 1e-10;
    uint32_t particle_count = 5'000;
    uint32_t grid_size;
    uint32_t iterations = 200;
    uint64_t seed = 42;
};
