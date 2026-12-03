#ifndef CUDA_METHODS_H_
#define CUDA_METHODS_H_

#pragma once

#include "ParsedArgs.hpp"

int cuda_monte_carlo(const ParsedArgs &args);
int cuda_conjugate_gradient(const ParsedArgs &args);
int cuda_dcs(const ParsedArgs &args);
int cuda_spectral(const ParsedArgs &args);
int cuda_spmv(const ParsedArgs &args);
int cuda_stencil(const ParsedArgs &args);

#endif
