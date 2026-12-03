#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "search.h"

namespace {

using torch::Tensor;

lam4_neighbors::Grid grid(const Tensor& pos, const Tensor& bins, const Tensor& order,
                          const Tensor& boundaries, int nx, int ny, int nz,
                          double lx, double ly, double lz, double r2) {
    return {pos.data_ptr<double>(), bins.data_ptr<int64_t>(), order.data_ptr<int64_t>(),
            boundaries.data_ptr<int64_t>(), static_cast<int>(pos.size(0)), nx, ny, nz, lx, ly, lz, r2};
}

Tensor count_periodic_edges(const Tensor& pos, const Tensor& bins, const Tensor& order,
                            const Tensor& boundaries, int nx, int ny, int nz,
                            double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard guard(pos.device());
    const auto g = grid(pos, bins, order, boundaries, nx, ny, nz, lx, ly, lz, r2);
    auto counts = torch::empty({g.n}, pos.options().dtype(torch::kInt32));
    lam4_neighbors::count(at::cuda::getCurrentCUDAStream(), g, counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return counts;
}

std::vector<Tensor> fill_periodic_edges(const Tensor& pos, const Tensor& bins, const Tensor& order,
                                       const Tensor& boundaries, const Tensor& rows, int64_t edges,
                                       int nx, int ny, int nz, double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard guard(pos.device());
    const auto g = grid(pos, bins, order, boundaries, nx, ny, nz, lx, ly, lz, r2);
    auto index = torch::empty({2, edges}, pos.options().dtype(torch::kInt64));
    auto shifts = torch::empty({edges, 3}, pos.options().dtype(torch::kInt32));
    lam4_neighbors::fill_edges(at::cuda::getCurrentCUDAStream(), g, rows.data_ptr<int64_t>(),
                               edges, index.data_ptr<int64_t>(), shifts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {index, shifts};
}

std::vector<Tensor> fill_periodic_csr(const Tensor& pos, const Tensor& bins, const Tensor& order,
                                     const Tensor& boundaries, const Tensor& rows, int64_t edges,
                                     int nx, int ny, int nz, double lx, double ly, double lz, double r2) {
    const c10::cuda::CUDAGuard guard(pos.device());
    const auto g = grid(pos, bins, order, boundaries, nx, ny, nz, lx, ly, lz, r2);
    auto send = torch::empty({edges}, pos.options().dtype(torch::kInt32));
    auto images = torch::empty({edges, 3}, pos.options().dtype(torch::kFloat32));
    lam4_neighbors::fill_csr(at::cuda::getCurrentCUDAStream(), g, rows.data_ptr<int64_t>(),
                             send.data_ptr<int>(), images.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {send, images};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("count_periodic_edges", torch::wrap_pybind_function(count_periodic_edges));
    m.def("fill_periodic_edges", torch::wrap_pybind_function(fill_periodic_edges));
    m.def("fill_periodic_csr", torch::wrap_pybind_function(fill_periodic_csr));
}
