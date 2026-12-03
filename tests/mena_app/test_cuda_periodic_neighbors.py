from unittest.mock import Mock

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor

from lam4.calc import cuda_periodic_neighbors, d3_nl_cache
from lam4.calc.cuda_periodic_neighbors import build_periodic_csr_cuda, build_periodic_edges_cuda
from lam4.calc.d3_nl_cache import d3_csr_periodic_list
from lam4.calc.physics import build_edge_tensors
from lam4.kernels.cuda_ext import cuda_ext_enabled


def test_periodic_cuda_search_env_default_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAM4_CUDA_PERIODIC_NEIGHBORS", raising=False)
    assert cuda_periodic_neighbors._periodic_cuda_enabled() is True
    for off in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", off)
        assert cuda_periodic_neighbors._periodic_cuda_enabled() is False
        pos = np.zeros((1024, 3))
        cell = np.diag([36.0, 38.0, 40.0])
        assert build_periodic_edges_cuda(pos, cell, (True, True, True), 10.0, torch.float32, torch.device("cuda")) is None
        assert build_periodic_csr_cuda(pos, cell, (True, True, True), 10.0, torch.device("cuda")) is None


def test_periodic_cuda_grid_dims_safety_margin() -> None:
    assert cuda_periodic_neighbors._grid_dims(np.array([36.0, 36.0, 36.0]), 12.0) == (3, 3, 3)
    assert cuda_periodic_neighbors._grid_dims(np.array([48.0, 48.0, 48.0]), 12.0) == (3, 3, 3)
    assert cuda_periodic_neighbors._grid_dims(np.array([48.1, 60.0, 36.0]), 12.0) == (4, 4, 3)
    assert cuda_periodic_neighbors._grid_dims(np.array([35.9, 48.0, 48.0]), 12.0) is None


def test_periodic_cuda_search_declines_ineligible_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAM4_CUDA_PERIODIC_NEIGHBORS", raising=False)
    monkeypatch.setenv("LAM4_CUDA_OPEN_NEIGHBORS", "1")
    pos = np.zeros((1024, 3))
    cell = np.diag([36.0, 38.0, 40.0])
    dev = torch.device("cuda")
    assert build_periodic_edges_cuda(pos, cell, (True, True, False), 10.0, torch.float32, dev) is None
    assert build_periodic_edges_cuda(pos, cell, (True, True, True), 13.0, torch.float32, dev) is None
    cell[0, 1] = 0.1
    assert build_periodic_edges_cuda(pos, cell, (True, True, True), 10.0, torch.float32, dev) is None
    assert build_periodic_csr_cuda(pos, cell, (True, True, True), 10.0, dev) is None


def _records(edges: Tensor, shifts: Tensor) -> NDArray[np.int64]:
    i = edges.cpu().numpy()
    s = shifts.cpu().numpy().astype(np.int64)
    records = np.column_stack((i[1], i[0], s))
    return records[np.lexsort(tuple(records[:, k] for k in range(4, -1, -1)))]


def _csr_records(rp: Tensor, send: Tensor, shift: Tensor) -> NDArray[np.int64]:
    counts = rp[1:] - rp[:-1]
    recv = torch.arange(len(counts), device=rp.device).repeat_interleave(counts, output_size=len(send))
    return _records(torch.stack((send, recv)), shift)


def test_periodic_cuda_search_declines_out_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    pos = np.zeros((1024, 3))
    cell = np.diag([36.0, 38.0, 40.0])
    pbc = (True, True, True)
    dev = torch.device("cuda")
    monkeypatch.setattr(cuda_periodic_neighbors, "_search_periodic_neighbors", Mock(side_effect=torch.OutOfMemoryError))
    assert build_periodic_edges_cuda(pos, cell, pbc, 10.0, torch.float32, dev) is None
    assert build_periodic_csr_cuda(pos, cell, pbc, 10.0, dev) is None

    monkeypatch.setattr(cuda_periodic_neighbors, "_search_periodic_neighbors", Mock(side_effect=RuntimeError("kernel failed")))
    with pytest.raises(RuntimeError, match="kernel failed"):
        build_periodic_edges_cuda(pos, cell, pbc, 10.0, torch.float32, dev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_periodic_cuda_search_matches_vesin_with_unwrapped_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda")
    if not cuda_ext_enabled(dev=dev):
        pytest.skip("CUDA extensions unavailable")
    rng = np.random.default_rng(427)
    length = np.array([30.0, 34.0, 38.0])
    pos = rng.uniform(size=(1024, 3)) * length
    pos[::5] += 2.0 * length
    cell = np.diag(length)
    pbc = (True, True, True)
    expected = build_edge_tensors(pos, cell, pbc, 9.7, torch.float32)
    monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", "1")
    result = build_periodic_edges_cuda(pos, cell, pbc, 9.7, torch.float32, dev)
    assert result is not None
    assert torch.all(result[0][1, 1:] >= result[0][1, :-1])
    np.testing.assert_array_equal(_records(*result), _records(*expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cutoff", [2.5, 8.7])
def test_d3_periodic_cuda_csr_matches_vesin(monkeypatch: pytest.MonkeyPatch, cutoff: float) -> None:
    dev = torch.device("cuda")
    if not cuda_ext_enabled(dev=dev):
        pytest.skip("CUDA extensions unavailable")
    lengths = np.array([33.0, 33.0, 27.0])
    pos = np.indices((11, 11, 9), dtype=np.float64).reshape(3, -1).T[:1024] * 3
    pos[::5] += 2 * lengths
    cell = np.diag(lengths)
    pbc = (True, True, True)
    numbers = np.full(len(pos), 8, dtype=np.int64)
    expected = build_edge_tensors(pos, cell, pbc, cutoff, torch.float32)
    assert bool(expected[0].numel()) == (cutoff > 3.0)

    monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", "1")
    direct = build_periodic_csr_cuda(pos, cell, pbc, cutoff, dev)
    assert direct is not None
    rp, send, shift = d3_csr_periodic_list(numbers, pos, cell, pbc, cutoff, dev, skin=0)
    for actual, expected_tensor in zip((rp, send, shift), direct, strict=True):
        torch.testing.assert_close(actual, expected_tensor, rtol=0, atol=0)
    assert rp.dtype == send.dtype == torch.int32 and shift.dtype == torch.float32
    assert rp.shape == (len(pos) + 1,) and int(rp[0]) == 0 and int(rp[-1]) == len(send)
    np.testing.assert_array_equal(_csr_records(rp, send, shift), _records(*expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_periodic_cuda_cutoff_across_cell_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda")
    if not cuda_ext_enabled(dev=dev):
        pytest.skip("CUDA extensions unavailable")
    pos = np.indices((11, 11, 9), dtype=np.float64).reshape(3, -1).T[:1024] * 2
    eps = 2.0 ** -20
    pos[:6] = [
        [0, 2, 2], [28 + eps, 2, 2],
        [0, 8, 2], [28, 8, 2],
        [0, 14, 2], [28 - eps, 14, 2],
    ]
    cell = np.eye(3) * 32
    pbc = (True, True, True)
    expected = _records(*build_edge_tensors(pos, cell, pbc, 4.0, torch.float32))
    assert (0, 1, -1, 0, 0) in map(tuple, expected)
    assert (2, 3, -1, 0, 0) not in map(tuple, expected)
    assert (4, 5, -1, 0, 0) not in map(tuple, expected)

    monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", "1")
    result = build_periodic_edges_cuda(pos, cell, pbc, 4.0, torch.float32, dev)
    assert result is not None
    np.testing.assert_array_equal(_records(*result), expected)

    monkeypatch.setattr(cuda_periodic_neighbors, "_search_periodic_neighbors", Mock(side_effect=torch.OutOfMemoryError))
    np.testing.assert_array_equal(
        _records(*build_edge_tensors(pos, cell, pbc, 4.0, torch.float32, device=dev)), expected
    )
    monkeypatch.setattr(d3_nl_cache, "_get_triton_d3", Mock(return_value=None))
    numbers = np.full(len(pos), 8, dtype=np.int64)
    np.testing.assert_array_equal(
        _csr_records(*d3_csr_periodic_list(numbers, pos, cell, pbc, 4.0, dev, skin=0)), expected
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_open_cuda_local_and_d3_lists_match_vesin(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda")
    if not cuda_ext_enabled(dev=dev):
        pytest.skip("CUDA extensions unavailable")

    pos = np.indices((32, 32), dtype=np.float64).reshape(2, -1).T * 3
    pos = np.column_stack((pos, np.zeros(len(pos))))
    eps = 2.0 ** -20
    pos[:7] = [
        [0, 2, 0], [4 - eps, 2, 0], [0, 8, 0], [4, 8, 0],
        [0, 14, 0], [4 + eps, 14, 0], [12, 2, 0],
    ]
    pos += 2.0 ** 20
    pbc = (False, False, False)
    cell = np.eye(3) * 12  # Would make atoms 0 and 6 periodic images.
    rc = 4.0
    expected = _records(*build_edge_tensors(pos, cell, pbc, rc, torch.float64))
    pairs = set(map(tuple, expected[:, :2]))
    assert (0, 1) in pairs and pairs.isdisjoint({(2, 3), (4, 5), (0, 6)})

    monkeypatch.delenv("LAM4_CUDA_OPEN_NEIGHBORS", raising=False)
    assert build_periodic_edges_cuda(pos, cell, pbc, rc, torch.float64, dev) is None
    monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", "0")
    monkeypatch.setenv("LAM4_CUDA_OPEN_NEIGHBORS", "1")
    edges = build_periodic_edges_cuda(pos, cell, pbc, rc, torch.float64, dev)
    assert edges is not None and not torch.any(edges[1])
    assert edges[1].dtype == torch.float64
    np.testing.assert_array_equal(_records(*edges), expected)

    direct = build_periodic_csr_cuda(pos, None, pbc, rc, dev)
    assert direct is not None and not torch.any(direct[2])
    np.testing.assert_array_equal(_csr_records(*direct), expected)
    z = np.full(len(pos), 8, dtype=np.int64)
    rp, send = d3_nl_cache.d3_csr_list(z, pos, rc - d3_nl_cache.SKIN, dev)
    assert rp.dtype == send.dtype == torch.int32
    np.testing.assert_array_equal(_csr_records(rp, send, send.new_zeros((len(send), 3))), expected)
