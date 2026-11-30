#ifndef PHILOX_CUH
#define PHILOX_CUH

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

struct u4     { uint32_t x, y, z, w; };
struct atom_t { uint32_t x, y, z; float q; };

/* 
 * Philox4x32-10 implementation as described in the following paper:
 * "Parallel random numbers: as easy as 1, 2, 3" by John K. Salmon, Mark A. Moraes, Ron O. Dror, and David E. Shaw.
 * Available at: https://dl.acm.org/doi/10.1145/2063384.2063405
 * or on the author's website: https://random123.com/
 * 
 * The code uses logic per the author's available source-code, available on the previously-mentioned author's website.
 * The source code is available here: https://random123.com/releases/Random123-1.09.tar.gz
*/
PHILOX_FN u4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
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

PHILOX_FN atom_t philox_atom(uint32_t i, uint32_t grid_size, uint32_t k0, uint32_t k1) {
    u4 result = philox4x32_10(i, 0u, 0u, 0u, k0, k1);
    uint32_t range = (uint64_t)grid_size + 1; // [0, grid_size]
    
    atom_t a;
    a.x = (uint32_t)(((uint64_t)result.x * range) >> 32);
    a.y = (uint32_t)(((uint64_t)result.y * range) >> 32);
    a.z = (uint32_t)(((uint64_t)result.z * range) >> 32);
    
    float uniform = (result.w >> 8) * (1.0f / (float)(2 << 23));
    a.q = (float)((uniform*1e-5) - 5e-6); // [-5e-6, 5e-6]

    return a;
}

#endif