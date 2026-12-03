"""Cell-list CUDA neighbor search for fully periodic boxes and open systems."""

import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from lam4.calc.precision_hygiene import center_positions_f64
from lam4.core.consts import capturing
from lam4.kernels.cuda_ext import cuda_ext_enabled, load_cuda_ext_files

_MAX_GRID_BINS = 2_000_000  # About 32 MB across the dense boundary table and its indices.
_MAX_DIRECTED_EDGES = 50_000_000  # About 1.4 GB across the widest native fill outputs.


_NATIVE = Path(__file__).with_name("neighbors_cuda")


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

    Uses the physical cell for fully periodic inputs and zero image shifts
    for open inputs when LAM4_CUDA_OPEN_NEIGHBORS is enabled.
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
    if device.type != "cuda" or not 1024 <= len(positions) <= 100_000:
        return None
    if cutoff <= 0 or not math.isfinite(cutoff):
        return None

    if any(pbc):
        if not all(pbc) or not _periodic_cuda_enabled() or cell is None:
            return None
        lengths = np.diag(cell)
        if not np.array_equal(cell, np.diag(lengths)):
            return None
    else:
        if os.environ.get("LAM4_CUDA_OPEN_NEIGHBORS", "").strip().lower() not in ("1", "on", "true", "yes"):
            return None
        # Leave a gap wider than the cutoff between the atoms and every translated copy.
        with np.errstate(over="ignore", invalid="ignore"):
            extent = np.ptp(np.asarray(positions, dtype=np.float64), axis=0)
            lengths = np.maximum(extent + 2 * cutoff, 3 * cutoff)

    grid = _grid_dims(lengths, cutoff)
    if grid is None or not np.isfinite(positions).all():
        return None
    nx, ny, nz = grid
    size = nx * ny * nz
    centered, _ = center_positions_f64(positions)
    # Bound the image shifts to small integers exactly representable in FP32.
    if not (np.abs(centered) <= lengths * 16384).all():
        return None
    if not torch.cuda.is_available():
        return None
    with torch.cuda.device(device):
        if capturing() or not cuda_ext_enabled(dev=device):
            return None
        major, minor = torch.cuda.get_device_capability(device)
        name = f'lam4_cuda_periodic_neighbors_sm{major}{minor}'
        ext = load_cuda_ext_files(name, (_NATIVE / "binding.cpp", _NATIVE / "search.cu"), headers=(_NATIVE / "search.h",))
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
