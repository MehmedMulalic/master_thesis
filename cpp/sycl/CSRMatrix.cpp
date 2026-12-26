#include "Philox.cuh"
#include <vector>
#include <algorithm>
#include <unordered_set>
#include "CSRMatrix.hpp"

CSRMatrix generate_random_csr(int N, double density, std::uint64_t seed) {
    uint64_t draw = 0;
    long long target_nnz = static_cast<long long>(density * N * N);

    // Generate unique (row, col) pairs -> use a set keyed by flattened index
    std::unordered_set<long long> seen;
    seen.reserve(target_nnz * 2);

    std::vector<std::pair<int,int>> coords;
    coords.reserve(target_nnz);

    while (static_cast<long long>(coords.size()) < target_nnz) {
        u4_64 words = philox4x64_10(draw++, 0, 0, 0, seed, 0);
        int r = mul_high64(words.x, N);
        int c = mul_high64(words.y, N);
        long long key = static_cast<long long>(r) * N + c;
        if (seen.insert(key).second) {          // true if newly inserted
            coords.emplace_back(r, c);
        }
    }

    // Sort by row, then col; CSR requirment
    std::sort(coords.begin(), coords.end());

    CSRMatrix mat;
    mat.rows = N; mat.cols = N; mat.nnz = static_cast<int>(coords.size());
    mat.data.resize(mat.nnz);
    mat.indices.resize(mat.nnz);
    mat.indptr.assign(N + 1, 0);

    for (int i = 0; i < mat.nnz; ++i) {
        mat.data[i]    = uniform64(philox4x64_10(i, 1, 0, 0, seed, 0).x);
        mat.indices[i] = coords[i].second;
        mat.indptr[coords[i].first + 1]++;
    }
    // Convert counts to offsets
    for (int r = 0; r < N; ++r) mat.indptr[r + 1] += mat.indptr[r];

    return mat;
}