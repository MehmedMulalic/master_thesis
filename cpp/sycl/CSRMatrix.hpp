#ifndef CSRMAT_H
#define CSRMAT_H

#include <vector>
#include <cstdint>

struct CSRMatrix {
    std::vector<double> data;
    std::vector<int> indices;
    std::vector<int> indptr;
    
    int rows, cols, nnz;
};

CSRMatrix generate_random_csr(int N, double density, std::uint64_t seed);

#endif
