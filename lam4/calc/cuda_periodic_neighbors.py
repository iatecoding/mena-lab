"""CUDA neighbor search for large axis-aligned periodic boxes (LAM4_CUDA_PERIODIC_NEIGHBORS=0 disables)."""

import math
import os

import numpy as np
import torch
from torch import Tensor

from lam4.calc.precision_hygiene import center_positions_f64
from lam4.core.consts import capturing
from lam4.kernels.cuda_ext import cuda_ext_enabled, load_cuda_ext

_MAX_GRID_BINS = 2_000_000  # About 32 MB across the dense boundary table and its indices.
_MAX_DIRECTED_EDGES = 50_000_000  # About 1.4 GB across the widest native fill outputs.


_KERNEL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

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

torch::Tensor count_periodic_edges(torch::Tensor pos, torch::Tensor bins, torch::Tensor order,
    torch::Tensor boundaries, int64_t nx, int64_t ny, int64_t nz,
    double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard device_guard(pos.device());
    int n=pos.size(0);
    auto result=torch::empty({n},pos.options().dtype(torch::kInt32));
    periodic_edges_k<false><<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
        pos.data_ptr<double>(),bins.data_ptr<int64_t>(),order.data_ptr<int64_t>(),
        boundaries.data_ptr<int64_t>(),nullptr,result.data_ptr<int>(),nullptr,nullptr,nullptr,nullptr,
        0,n,nx,ny,nz,lx,ly,lz,r2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

std::vector<torch::Tensor> fill_periodic_edges(torch::Tensor pos, torch::Tensor bins,
    torch::Tensor order, torch::Tensor boundaries, torch::Tensor rows,
    int64_t edges, int64_t nx, int64_t ny, int64_t nz, double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard device_guard(pos.device());
    int n=pos.size(0);
    auto edge_index=torch::empty({2,edges},pos.options().dtype(torch::kInt64));
    auto shift=torch::empty({edges,3},pos.options().dtype(torch::kInt32));
    periodic_edges_k<true><<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
        pos.data_ptr<double>(),bins.data_ptr<int64_t>(),order.data_ptr<int64_t>(),
        boundaries.data_ptr<int64_t>(),rows.data_ptr<int64_t>(),nullptr,
        edge_index.data_ptr<int64_t>(),shift.data_ptr<int>(),nullptr,nullptr,edges,n,nx,ny,nz,lx,ly,lz,r2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {edge_index,shift};
}

std::vector<torch::Tensor> fill_periodic_csr(torch::Tensor pos, torch::Tensor bins,
    torch::Tensor order, torch::Tensor boundaries, torch::Tensor rows,
    int64_t edges, int64_t nx, int64_t ny, int64_t nz, double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard device_guard(pos.device());
    int n=pos.size(0);
    auto send=torch::empty({edges},pos.options().dtype(torch::kInt32));
    auto image=torch::empty({edges,3},pos.options().dtype(torch::kFloat32));
    periodic_edges_k<true,true><<<(n+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(
        pos.data_ptr<double>(),bins.data_ptr<int64_t>(),order.data_ptr<int64_t>(),
        boundaries.data_ptr<int64_t>(),rows.data_ptr<int64_t>(),nullptr,nullptr,nullptr,
        send.data_ptr<int>(),image.data_ptr<float>(),edges,n,nx,ny,nz,lx,ly,lz,r2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {send,image};
}
"""

_DECLARATIONS = """
torch::Tensor count_periodic_edges(torch::Tensor pos, torch::Tensor bins, torch::Tensor order,
    torch::Tensor boundaries, int64_t nx, int64_t ny, int64_t nz, double lx, double ly, double lz, double r2);
std::vector<torch::Tensor> fill_periodic_edges(torch::Tensor pos, torch::Tensor bins,
    torch::Tensor order, torch::Tensor boundaries, torch::Tensor rows, int64_t edges,
    int64_t nx, int64_t ny, int64_t nz, double lx, double ly, double lz, double r2);
std::vector<torch::Tensor> fill_periodic_csr(torch::Tensor pos, torch::Tensor bins,
    torch::Tensor order, torch::Tensor boundaries, torch::Tensor rows, int64_t edges,
    int64_t nx, int64_t ny, int64_t nz, double lx, double ly, double lz, double r2);
"""


def _periodic_cuda_enabled() -> bool:
    return os.environ.get("LAM4_CUDA_PERIODIC_NEIGHBORS", "1").strip().lower() not in ("0", "false", "off", "no")


def _grid_dims(lengths: np.ndarray, cutoff: float) -> tuple[int, int, int] | None:
    ratios = lengths / cutoff
    if not ((ratios >= 3) & (ratios <= _MAX_GRID_BINS)).all():
        return None
    # Keep bin width strictly > cutoff whenever n_bins >= 4 so FP64 ULP rounding on unwrapped coords cannot miss a pair.
    nx, ny, nz = (max(3, int(float(length) / (cutoff * (1.0 + 1e-9)))) for length in lengths)
    if nx * ny * nz > _MAX_GRID_BINS:
        return None
    return nx, ny, nz


def _clear_cuda_oom(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def build_periodic_edges_cuda(
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: tuple[bool, bool, bool],
    cutoff: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor] | None:
    """Build receiver-sorted full edges and lattice shifts, or defer to Vesin.

    Applies to orthorhombic cells with at least three bins per periodic axis
    (each pair has at most one image within the cutoff). Disable with
    `LAM4_CUDA_PERIODIC_NEIGHBORS=0`.
    """
    if dtype not in (torch.float32, torch.float64):
        return None
    try:
        result = _search_periodic_neighbors(positions, cell, pbc, cutoff, device, csr=False)
        if result is not None:
            _, edge_index, shift = result
            return edge_index, shift.to(dtype=dtype)
    except torch.OutOfMemoryError:
        _clear_cuda_oom(device)
        return None
    return None


def build_periodic_csr_cuda(
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: tuple[bool, bool, bool],
    cutoff: float,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Build int32 CSR offsets and senders with float32 image shifts, or defer to Vesin."""
    try:
        result = _search_periodic_neighbors(positions, cell, pbc, cutoff, device, csr=True)
        if result is not None:
            rows, send, shift = result
            return rows.to(torch.int32), send, shift
    except torch.OutOfMemoryError:
        _clear_cuda_oom(device)
        return None
    return None


def _search_periodic_neighbors(
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: tuple[bool, bool, bool],
    cutoff: float,
    device: torch.device,
    *,
    csr: bool,
) -> tuple[Tensor, Tensor, Tensor] | None:
    if device.type != "cuda" or not _periodic_cuda_enabled():
        return None
    if cell is None or not all(pbc) or not 1024 <= len(positions) <= 100_000:
        return None
    if cutoff <= 0 or not math.isfinite(cutoff):
        return None
    lengths = np.diag(cell)
    if not np.isfinite(lengths).all() or not np.array_equal(cell, np.diag(lengths)):
        return None
    grid = _grid_dims(lengths, cutoff)
    if grid is None or not np.isfinite(positions).all():
        return None
    nx, ny, nz = grid
    size = nx * ny * nz
    centered, _ = center_positions_f64(positions)
    # Bound the image shifts to small integers exactly representable in FP32.
    if not (np.abs(centered) <= lengths * 16384).all():
        return None
    with torch.cuda.device(device):
        if capturing() or not cuda_ext_enabled(dev=device):
            return None
        major, minor = torch.cuda.get_device_capability(device)
        name = f'lam4_cuda_periodic_neighbors_sm{major}{minor}'
        ext = load_cuda_ext(name, _DECLARATIONS, _KERNEL, ['count_periodic_edges', 'fill_periodic_edges', 'fill_periodic_csr'])
    if ext is None:
        return None

    pos = torch.as_tensor(centered, device=device, dtype=torch.float64).contiguous()
    length = torch.as_tensor(lengths.copy(), device=device, dtype=torch.float64)
    dims = torch.tensor([nx, ny, nz], device=device, dtype=torch.int64)
    fraction = pos / length
    bin_xyz = ((fraction - fraction.floor()) * dims).to(torch.int64)
    bin_xyz = torch.minimum(bin_xyz, dims - 1)
    bins = ((bin_xyz[:, 0] * ny + bin_xyz[:, 1]) * nz + bin_xyz[:, 2]).contiguous()
    sorted_bins, order = torch.sort(bins, stable=True)
    boundaries = torch.searchsorted(sorted_bins, torch.arange(size + 1, device=device))
    lx, ly, lz = (float(x) for x in lengths)
    geometry = nx, ny, nz, lx, ly, lz, cutoff * cutoff
    counts = ext.count_periodic_edges(pos, bins, order, boundaries, *geometry)
    rows = torch.cat((counts.new_zeros(1, dtype=torch.int64), counts.cumsum(0, dtype=torch.int64)))
    edges = int(rows[-1])
    if edges > _MAX_DIRECTED_EDGES:
        return None
    fill = ext.fill_periodic_csr if csr else ext.fill_periodic_edges
    indices, shift = fill(pos, bins, order, boundaries, rows, edges, *geometry)
    return rows, indices, shift
