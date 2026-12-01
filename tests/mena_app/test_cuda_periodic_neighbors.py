import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor

from lam4.calc.cuda_periodic_neighbors import build_periodic_edges_cuda
from lam4.calc.physics import build_edge_tensors
from lam4.kernels.cuda_ext import cuda_ext_enabled


def test_periodic_cuda_search_declines_ineligible_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAM4_CUDA_PERIODIC_NEIGHBORS", "1")
    pos = np.zeros((1024, 3))
    cell = np.diag([36.0, 38.0, 40.0])
    dev = torch.device("cuda")
    assert build_periodic_edges_cuda(pos, cell, (True, True, False), 10.0, torch.float32, dev) is None
    assert build_periodic_edges_cuda(pos, cell, (True, True, True), 13.0, torch.float32, dev) is None
    cell[0, 1] = 0.1
    assert build_periodic_edges_cuda(pos, cell, (True, True, True), 10.0, torch.float32, dev) is None


def _records(edges: Tensor, shifts: Tensor) -> NDArray[np.int64]:
    i = edges.cpu().numpy()
    s = shifts.cpu().numpy().astype(np.int64)
    records = np.column_stack((i[1], i[0], s))
    return records[np.lexsort(tuple(records[:, k] for k in range(4, -1, -1)))]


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
