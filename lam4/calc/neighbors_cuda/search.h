#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace lam4_neighbors {

struct Grid {
    const double* pos;
    const int64_t* bins;
    const int64_t* order;
    const int64_t* boundaries;
    int n, nx, ny, nz;
    double lx, ly, lz, r2;
};

void count(cudaStream_t stream, const Grid& grid, int* counts);
void fill_edges(cudaStream_t stream, const Grid& grid, const int64_t* rows,
                int64_t edges, int64_t* index, int* shifts);
void fill_csr(cudaStream_t stream, const Grid& grid, const int64_t* rows,
              int* send, float* images);

}  // namespace lam4_neighbors
