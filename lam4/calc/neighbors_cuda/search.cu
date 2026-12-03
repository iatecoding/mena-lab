#include "search.h"
#include <cuda_runtime.h>

namespace lam4_neighbors {

__device__ int wrap_bin(int i, int n) { return i < 0 ? i + n : (i >= n ? i - n : i); }

template<bool Fill, bool CSR = false>
__global__ void periodic_edges_k(const double* __restrict__ pos, const int64_t* __restrict__ bins,
    const int64_t* __restrict__ order, const int64_t* __restrict__ boundaries, const int64_t* __restrict__ rows,
    int* __restrict__ counts, int64_t* __restrict__ edge_index, int* __restrict__ edge_shift,
    int* __restrict__ send, float* __restrict__ image,
    long long edges, int n, int nx, int ny, int nz, double lx, double ly, double lz, double r2) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    const int bin = bins[i], bx = bin / (ny*nz), by = (bin / nz) % ny, bz = bin % nz;
    const double x = pos[3*i], y = pos[3*i+1], z = pos[3*i+2];
    int count = 0;
    for (int ax=-1; ax<=1; ++ax) for (int ay=-1; ay<=1; ++ay) for (int az=-1; az<=1; ++az) {
        const int cell = (wrap_bin(bx+ax,nx)*ny + wrap_bin(by+ay,ny))*nz + wrap_bin(bz+az,nz);
        const int lo = boundaries[cell], hi = boundaries[cell+1];
        for (int start=lo; start<hi; start+=32) {
            int j = 0, sx = 0, sy = 0, sz = 0;
            bool hit = false;
            if (start+lane<hi) {
                j = order[start+lane];
                double dx = pos[3*j]-x, dy = pos[3*j+1]-y, dz = pos[3*j+2]-z;
                sx=-int(nearbyint(dx/lx)); sy=-int(nearbyint(dy/ly)); sz=-int(nearbyint(dz/lz));
                dx=__dadd_rn(dx,__dmul_rn(sx,lx)); dy=__dadd_rn(dy,__dmul_rn(sy,ly)); dz=__dadd_rn(dz,__dmul_rn(sz,lz));
                const double d2=__dadd_rn(__dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy)),__dmul_rn(dz,dz));
                hit=(j!=i && d2<r2);
            }
            const unsigned bits=__ballot_sync(0xffffffff,hit);
            if (Fill && hit) {
                const auto index=rows[i]+count+__popc(bits & ((1u<<lane)-1u));
                if constexpr (CSR) {
                    send[index]=j;
                    image[3*index]=sx; image[3*index+1]=sy; image[3*index+2]=sz;
                } else {
                    edge_index[index]=j; edge_index[edges+index]=i;
                    edge_shift[3*index]=sx; edge_shift[3*index+1]=sy; edge_shift[3*index+2]=sz;
                }
            }
            count+=__popc(bits);
        }
    }
    if (!Fill && lane==0) counts[i]=count;
}

void count(cudaStream_t stream, const Grid& g, int* counts) {
    periodic_edges_k<false><<<(g.n+3)/4,128,0,stream>>>(
        g.pos, g.bins, g.order, g.boundaries, nullptr, counts, nullptr, nullptr, nullptr, nullptr,
        0, g.n, g.nx, g.ny, g.nz, g.lx, g.ly, g.lz, g.r2);
}

void fill_edges(cudaStream_t stream, const Grid& g, const int64_t* rows,
                int64_t edges, int64_t* index, int* shifts) {
    periodic_edges_k<true><<<(g.n+3)/4,128,0,stream>>>(
        g.pos, g.bins, g.order, g.boundaries, rows, nullptr, index, shifts, nullptr, nullptr,
        edges, g.n, g.nx, g.ny, g.nz, g.lx, g.ly, g.lz, g.r2);
}

void fill_csr(cudaStream_t stream, const Grid& g, const int64_t* rows,
              int* send, float* images) {
    periodic_edges_k<true,true><<<(g.n+3)/4,128,0,stream>>>(
        g.pos, g.bins, g.order, g.boundaries, rows, nullptr, nullptr, nullptr, send, images,
        0, g.n, g.nx, g.ny, g.nz, g.lx, g.ly, g.lz, g.r2);
}

}  // namespace lam4_neighbors
