#ifndef PARSED_ARGS_H_
#define PARSED_ARGS_H_

#pragma once

#include <string>
#include <cstdint>

//? Treba li dodati USM/buffer opciju? kao dodatan validation?
struct ParsedArgs {
    std::string framework;
    std::string workload;
    uint64_t seed = 42u;
    int N = 100;
    uint32_t maxiter = 5'000;
    double tol = 1e-10;
    uint32_t particle_count = 5'000;
    uint32_t grid_size;
    uint32_t iterations = 200;
};

#endif
