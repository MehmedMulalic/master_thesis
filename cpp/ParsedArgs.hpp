#pragma once

#include <string>

//? Treba li dodati USM/buffer opciju? kao dodatan validation?
struct ParsedArgs {
    std::string framework;
    std::string workload;
    int N = 100;
    int d = 50;
    float bound = 6.0;
    int maxiter = 5'000;
    double tol = 1e-10;
    int particle_count = 5'000;
    int grid_size;
    int iterations = 200;
    int seed = 42;
};
