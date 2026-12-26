#ifndef PHILOX_CUH_H_
#define PHILOX_CUH_H_

#pragma once

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
  #define PHILOX_FN __host__ __device__ inline
#else
  #define PHILOX_FN inline
#endif

#ifdef __CUDACC_RTC__
  typedef unsigned int       uint32_t;
  typedef unsigned long long uint64_t;
#else
  #include <cstdint>
#endif

struct u4_64    { uint64_t x, y, z, w; };
struct atom64_t { uint64_t x, y, z; double q; };

/* 
 * Implementation of Philox4x64-10 as described in the following paper:
 * "Parallel random numbers: as easy as 1, 2, 3" by John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw.
 * Available at: https://dl.acm.org/doi/10.1145/2063384.2063405
 * or on the author's website: https://random123.com/
 * 
 * The code uses logic per the author's available source-code, available on the previously-mentioned author's website.
 * The source code is available here: https://random123.com/releases/Random123-1.09.tar.gz
*/
// Upper half of a 64-bit x 64-bit product
PHILOX_FN uint64_t mul_high64(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    const uint64_t al = uint32_t(a), ah = a >> 32;
    const uint64_t bl = uint32_t(b), bh = b >> 32;
    const uint64_t t = ah * bl + ((al * bl) >> 32);
    return ah * bh + (t >> 32) + ((al * bh + uint32_t(t)) >> 32);
#endif
}

PHILOX_FN u4_64 philox4x64_10(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3, uint64_t k0, uint64_t k1) {
    const uint64_t M0 = 0xD2E7470EE14C6C93ULL;
    const uint64_t M1 = 0xCA5A826395121157ULL;
    const uint64_t W0 = 0x9E3779B97F4A7C15ULL;
    const uint64_t W1 = 0xBB67AE8584CAA73BULL;

    for (int r = 0; r < 10; ++r) {
        uint64_t hi0 = mul_high64(M0, c0), lo0 = M0 * c0;
        uint64_t hi1 = mul_high64(M1, c2), lo1 = M1 * c2;

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }

    return {c0, c1, c2, c3};
}

// Uniform in [0, 1)
PHILOX_FN double uniform64(uint64_t x) {
    return double(x >> 11) * 0x1.0p-53;
}

PHILOX_FN atom64_t philox_atom64(uint64_t i, uint64_t grid_size, uint64_t k0, uint64_t k1) {
    u4_64 result = philox4x64_10(i, 0ULL, 0ULL, 0ULL, k0, k1);
    uint64_t range = grid_size + 1ULL; // [0, grid_size]
    
    atom64_t a;
    a.x = mul_high64(result.x, range);
    a.y = mul_high64(result.y, range);
    a.z = mul_high64(result.z, range);
    
    double uniform = uniform64(result.w);
    a.q = (uniform*1e-5) - 5e-6; // [-5e-6, 5e-6]

    return a;
}

#endif