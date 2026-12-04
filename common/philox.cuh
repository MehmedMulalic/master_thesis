#ifndef PHILOX_CUH_H_
#define PHILOX_CUH_H_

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

struct u4_32     { uint32_t x, y, z, w; };
struct u4_64     { uint64_t x, y, z, w; };
struct atom32_t { uint32_t x, y, z; float q; };
struct atom64_t { uint64_t x, y, z; double q; };

/* 
 * Implementation of Philox4x32-10 and Philox4x64-10 as described in the following paper:
 * "Parallel random numbers: as easy as 1, 2, 3" by John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw.
 * Available at: https://dl.acm.org/doi/10.1145/2063384.2063405
 * or on the author's website: https://random123.com/
 * 
 * The code uses logic per the author's available source-code, available on the previously-mentioned author's website.
 * The source code is available here: https://random123.com/releases/Random123-1.09.tar.gz
*/
PHILOX_FN u4_32 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)M0 * c0;
        uint64_t p1 = (uint64_t)M1 * c2;

        uint32_t hi0 = p0 >> 32, lo0 = (uint32_t)p0;
        uint32_t hi1 = p1 >> 32, lo1 = (uint32_t)p1;

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }

    return {c0, c1, c2, c3};
}

PHILOX_FN u4_64 philox4x64_10(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3, uint64_t k0, uint64_t k1) {
    #ifndef __SIZEOF_INT128__
        #include <cstdio>
        #include <cstdlib>

        printf("128 bit integer type is not supported.\n");
        exit(EXIT_FAILURE);
    #endif

    using uint128_t = unsigned __int128;
    
    const uint64_t M0 = 0xD2E7470EE14C6C93ULL;
    const uint64_t M1 = 0xCA5A826395121157ULL;
    const uint64_t W0 = 0x9E3779B97F4A7C15ULL;
    const uint64_t W1 = 0xBB67AE8584CAA73BULL;

    for (int r = 0; r < 10; ++r) {
        #ifdef __CUDA_ARCH__
            #include <device_functions.h>
        
            uint64_t hi0 = __umul64hi(M0, c0);
            uint64_t hi1 = __umul64hi(M1, c2);
            uint64_t lo0 = M0 * c0;
            uint64_t lo1 = M1 * c2;
        #else
            uint128_t p0 = (uint128_t)M0 * c0;
            uint128_t p1 = (uint128_t)M1 * c2;

            uint64_t hi0 = p0 >> 64;
            uint64_t hi1 = p1 >> 64;
            uint64_t lo0 = (uint64_t)p0;
            uint64_t lo1 = (uint64_t)p1;
        #endif

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += W0;
        k1 += W1;
    }

    return {c0, c1, c2, c3};
}

PHILOX_FN atom32_t philox_atom32(uint32_t i, uint32_t grid_size, uint32_t k0, uint32_t k1) {
    u4_32 result = philox4x32_10(i, 0u, 0u, 0u, k0, k1);
    uint32_t range = (uint64_t)grid_size + 1; // [0, grid_size]
    
    atom32_t a;
    a.x = (uint32_t)(((uint64_t)result.x * range) >> 32);
    a.y = (uint32_t)(((uint64_t)result.y * range) >> 32);
    a.z = (uint32_t)(((uint64_t)result.z * range) >> 32);
    
    float uniform = (result.w >> 8) * (1.0f / (float)(2 << 23));
    a.q = (float)((uniform*1e-5) - 5e-6); // [-5e-6, 5e-6]

    return a;
}

PHILOX_FN atom64_t philox_atom64(uint64_t i, uint64_t grid_size, uint64_t k0, uint64_t k1) {
    using uint128_t = unsigned __int128;
    
    u4_64 result = philox4x64_10(i, 0ULL, 0ULL, 0ULL, k0, k1);
    uint64_t range = grid_size + 1ULL; // [0, grid_size]
    
    atom64_t a;
    a.x = (uint64_t)(((uint128_t)result.x * range) >> 64);
    a.y = (uint64_t)(((uint128_t)result.y * range) >> 64);
    a.z = (uint64_t)(((uint128_t)result.z * range) >> 64);
    
    double uniform = (double)(result.w >> 11) * 0x1.0p-53;
    a.q = (uniform*1e-5) - 5e-6; // [-5e-6, 5e-6]

    return a;
}

#endif