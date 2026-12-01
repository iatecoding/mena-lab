"""Tests for the clean-room, zero-dependency ORCA `!ExtOpt` bridge (`mena extopt`)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from mena_app import extopt, extopt_c, extopt_client

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers: analytical calculator with exact energy + gradient + charge/spin
# ---------------------------------------------------------------------------

def _analytical_ef(atoms: Atoms) -> tuple[float, np.ndarray]:
    """Smooth pairwise harmonic + soft-core analytical potential with charge/spin shifts."""
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.float64)
    charge = float(atoms.info.get("charge", 0))
    spin = float(atoms.info.get("spin", 1))

    # Pairwise spring energy sum_{i<j} 0.5 * k_ij * (r_ij - r0)^2 + soft external trap + charge/spin terms
    n = len(pos)
    r0 = 1.25
    energy = 0.37 * charge + 0.19 * (charge ** 2) + 0.23 * (spin - 1.0)
    forces = np.zeros_like(pos)

    # Weak anisotropic anchor (charge-coupled so charge affects gradients too!)
    anchor_k = np.array([0.45 + 0.05 * charge, 0.35, 0.55 + 0.04 * (spin - 1.0)], dtype=np.float64)
    for i in range(n):
        w = 0.2 * (1.0 + 0.1 * z[i])
        energy += 0.5 * w * float(np.sum(anchor_k * (pos[i] ** 2)))
        forces[i] -= w * anchor_k * pos[i]

    for i in range(n):
        for j in range(i + 1, n):
            rij = pos[i] - pos[j]
            r = float(np.linalg.norm(rij))
            if r < 1e-12:
                continue
            k_ij = 1.1 + 0.05 * (z[i] + z[j])
            dr = r - r0
            energy += 0.5 * k_ij * (dr ** 2)
            # dE/dpos_i = k_ij * dr * (rij / r)  =>  F_i = -dE/dpos_i
            fij = -k_ij * dr * (rij / r)
            forces[i] += fij
            forces[j] -= fij

    return float(energy), forces


class _AnalyticalBatchCalc(Calculator):
    """Test ASE Calculator supporting both `calculate()` and `eval_batch()`."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, *, delay_s: float = 0.0) -> None:
        super().__init__()
        self.delay_s = float(delay_s)
        self.single_calls = 0
        self.batch_calls = 0
        self.batch_sizes: list[int] = []
        self.seen_properties: list[tuple[str, ...]] = []
        self._lock = threading.Lock()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        e, f = _analytical_ef(self.atoms)
        with self._lock:
            self.single_calls += 1
            self.seen_properties.append(tuple(properties))
        self.results = {"energy": e}
        if "forces" in properties:
            self.results["forces"] = f

    def eval_batch(self, atoms_list, properties=("energy", "forces"), *, max_atoms=4096, max_batch=64):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        out = []
        for at in atoms_list:
            e, f = _analytical_ef(at)
            r = {"energy": e}
            if "forces" in properties:
                r["forces"] = f
            out.append(r)
        with self._lock:
            self.batch_calls += 1
            self.batch_sizes.append(len(atoms_list))
            self.seen_properties.append(tuple(properties))
        return out


def _write_xyz(path: Path, symbols: list[str], positions: np.ndarray, comment: str = "ORCA test geom = 1") -> Path:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, positions):
        lines.append(f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_extinp(
    path: Path,
    xyz_ref: str,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    ncores: int = 1,
    do_gradient: int = 1,
    pointcharges: str | None = None,
) -> Path:
    lines = [
        f"{xyz_ref}   # geometry file",
        f"{charge}    # total charge",
        f"{multiplicity}  # spin multiplicity",
        f"{ncores}    # ncores",
        f"{do_gradient}   # do_gradient",
    ]
    if pointcharges is not None:
        lines.append(f"{pointcharges}  # external point charges")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _parse_engrad(path: Path) -> tuple[int, float, np.ndarray | None]:
    """Independent clean parser for ORCA `.engrad` files used by tests."""
    vals = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    n_atoms = int(vals[0])
    energy_ha = float(vals[1])
    if len(vals) == 2:
        return n_atoms, energy_ha, None
    assert len(vals) == 2 + 3 * n_atoms, f"Expected {2 + 3 * n_atoms} values in {path}, got {len(vals)}"
    grad = np.array([float(x) for x in vals[2:]], dtype=np.float64).reshape(n_atoms, 3)
    return n_atoms, energy_ha, grad


# ---------------------------------------------------------------------------
# 1. Zero heavy imports check
# ---------------------------------------------------------------------------

def test_zero_heavy_imports_on_module_load():
    code = (
        "import sys, mena_app.extopt, mena_app.extopt_client, mena_app.extopt_c\n"
        "bad = [m for m in ('torch', 'numpy', 'ase') if m in sys.modules]\n"
        "assert not bad, f'Heavy modules imported eagerly: {bad}'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. `.extinp.tmp` parsing and validation
# ---------------------------------------------------------------------------

def test_parse_extinp_protocol_and_validation(tmp_path):
    sub = tmp_path / "walker_0"
    sub.mkdir()
    xyz = sub / "mol_EXT.xyz"
    xyz.write_text("1\nH\nH 0.0 0.0 0.0\n", encoding="utf-8")

    # Relative xyz, comments, blank lines, negative charge, doublet, do_gradient=1
    extinp = sub / "mol.goat.0_EXT.extinp.tmp"
    extinp.write_text(
        "\n# ORCA external input\n"
        "mol_EXT.xyz   # relative xyz path\n"
        "\n"
        "-1   # charge\n"
        "2    # multiplicity 2S+1\n"
        "4    # ncores\n"
        "1    # compute gradient\n"
        "# trailing comment only\n",
        encoding="utf-8",
    )
    parsed = extopt.parse_extinp(extinp)
    assert parsed["xyz_file"] == "mol_EXT.xyz"
    assert parsed["xyz_path"] == xyz.resolve()
    assert parsed["engrad_path"] == (sub / "mol.goat.0_EXT.engrad").resolve()
    assert parsed["charge"] == -1
    assert parsed["multiplicity"] == 2
    assert parsed["ncores"] == 4
    assert parsed["do_gradient"] is True and parsed["do_gradient"] == 1

    # do_gradient = 0 and absolute xyz path
    extinp0 = sub / "energy_only.tmp"
    _write_extinp(extinp0, str(xyz.resolve()), charge=0, multiplicity=1, ncores=2, do_gradient=0)
    p0 = extopt.parse_extinp(extinp0)
    assert p0["do_gradient"] is False and p0["do_gradient"] == 0
    assert p0["engrad_path"] == (sub / "energy_only.engrad").resolve()
    assert p0["xyz_path"] == xyz.resolve()

    # Point charges on line 6 MUST raise a clear ValueError (never silently ignore)
    extinp_pc = sub / "qmmm_EXT.extinp.tmp"
    _write_extinp(extinp_pc, "mol_EXT.xyz", pointcharges="pointcharges.pc")
    with pytest.raises(ValueError, match="(?i)point charge"):
        extopt.parse_extinp(extinp_pc)

    # Malformed files rejected cleanly
    short = sub / "short.extinp.tmp"
    short.write_text("mol_EXT.xyz\n0\n1\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 5"):
        extopt.parse_extinp(short)

    bad_mult = sub / "bad_mult.extinp.tmp"
    _write_extinp(bad_mult, "mol_EXT.xyz", multiplicity=0)
    with pytest.raises(ValueError, match="multiplicity"):
        extopt.parse_extinp(bad_mult)

    bad_grad = sub / "bad_grad.extinp.tmp"
    _write_extinp(bad_grad, "mol_EXT.xyz", do_gradient=2)
    with pytest.raises(ValueError, match="do_gradient"):
        extopt.parse_extinp(bad_grad)


# ---------------------------------------------------------------------------
# 3. `.engrad` format, exact units, and finite-difference gradient parity
# ---------------------------------------------------------------------------

def test_engrad_format_units_and_finite_difference_parity(tmp_path):
    symbols = ["O", "H", "H"]
    pos0 = np.array(
        [
            [0.05, -0.02, 0.11],
            [0.98, 0.14, -0.05],
            [-0.29, 0.91, 0.18],
        ],
        dtype=np.float64,
    )
    calc = _AnalyticalBatchCalc()

    with extopt.ExtOptServer(calc=calc, batch_window_ms=0.0) as srv:
        # 1) Gradient evaluation (do_gradient=1)
        xyz0 = _write_xyz(tmp_path / "water_EXT.xyz", symbols, pos0)
        inp0 = _write_extinp(tmp_path / "water_EXT.extinp.tmp", xyz0.name, charge=1, multiplicity=2, do_gradient=1)
        resp = extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(inp0)})
        assert resp["ok"] is True

        engrad0 = tmp_path / "water_EXT.engrad"
        text = engrad0.read_text(encoding="utf-8")
        assert "# Number of atoms" in text
        assert "# The current total energy in Eh" in text
        assert "# The current gradient in Eh/bohr" in text

        n_atoms, e_ha, grad_ha_bohr = _parse_engrad(engrad0)
        assert n_atoms == 3
        assert grad_ha_bohr is not None and grad_ha_bohr.shape == (3, 3)

        # Verify analytical energy and sign against calculator directly
        at = Atoms(symbols=symbols, positions=pos0, pbc=False)
        at.info["charge"] = 1
        at.info["spin"] = 2
        e_ev_ref, f_ev_a_ref = _analytical_ef(at)
        assert np.isclose(e_ha, e_ev_ref / extopt.HARTREE_EV, atol=1e-11, rtol=0.0)
        expected_grad = (-f_ev_a_ref) * (extopt.BOHR_ANG / extopt.HARTREE_EV)
        assert np.allclose(grad_ha_bohr, expected_grad, atol=1e-11, rtol=0.0)

        # Verify gradient in `.engrad` against central finite differences of `E_Ha` in `.engrad`!
        # This catches ANY sign error (F vs -F) or Bohr/Angstrom conversion error.
        h_ang = 1.0e-5
        h_bohr = h_ang / extopt.BOHR_ANG
        fd_grad = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for c in range(3):
                pp = pos0.copy()
                pm = pos0.copy()
                pp[a, c] += h_ang
                pm[a, c] -= h_ang
                xp = _write_xyz(tmp_path / f"fd_p_{a}_{c}.xyz", symbols, pp)
                xm = _write_xyz(tmp_path / f"fd_m_{a}_{c}.xyz", symbols, pm)
                ip = _write_extinp(tmp_path / f"fd_p_{a}_{c}.extinp.tmp", xp.name, charge=1, multiplicity=2, do_gradient=0)
                im = _write_extinp(tmp_path / f"fd_m_{a}_{c}.extinp.tmp", xm.name, charge=1, multiplicity=2, do_gradient=0)
                assert extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(ip)})["ok"] is True
                assert extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(im)})["ok"] is True
                _, ep_ha, gp = _parse_engrad(tmp_path / f"fd_p_{a}_{c}.engrad")
                _, em_ha, gm = _parse_engrad(tmp_path / f"fd_m_{a}_{c}.engrad")
                assert gp is None and gm is None  # do_gradient=0 omits gradient section
                fd_grad[a, c] = (ep_ha - em_ha) / (2.0 * h_bohr)

        assert np.allclose(grad_ha_bohr, fd_grad, atol=1e-7, rtol=1e-6), (
            f"max abs err = {np.max(np.abs(grad_ha_bohr - fd_grad))}\n"
            f"analytic:\n{grad_ha_bohr}\nfd:\n{fd_grad}"
        )
        # Confirm do_gradient=0 calls only asked the calculator for ("energy",)
        assert ("energy",) in calc.seen_properties
        assert ("energy", "forces") in calc.seen_properties


# ---------------------------------------------------------------------------
# 4. Real `lam5-v1` finite-difference gradient parity (when weights exist)
# ---------------------------------------------------------------------------

def _find_lam5_weights() -> Path | None:
    candidates = [
        REPO_ROOT / "weights" / "mena-lam5-v1.pt",
        REPO_ROOT / "experiments" / "lam5_v1" / "mena_lam5_v1_release.pt",
        Path.home() / ".mena" / "models" / "mena-lam5-v1.pt",
    ]
    env_p = os.environ.get("MENA_LAM5_WEIGHTS")
    if env_p:
        candidates.insert(0, Path(env_p))
    for c in candidates:
        if c.is_file():
            return c
    return None


def test_real_lam5_engrad_finite_difference_parity(tmp_path):
    weights = _find_lam5_weights()
    if weights is None:
        pytest.skip("mena-lam5-v1.pt weights not present in this checkout")

    from lam4.calc import MenaCalculator

    calc = MenaCalculator.from_checkpoint(str(weights), device="cpu", dtype="float64", lot="omol_wb97mv")
    symbols = ["O", "H", "H"]
    pos0 = np.array([[0.0, 0.0, 0.12], [0.76, 0.0, -0.47], [-0.76, 0.05, -0.45]], dtype=np.float64)

    with extopt.ExtOptServer(calc=calc, batch_window_ms=0.0) as srv:
        x0 = _write_xyz(tmp_path / "h2o.xyz", symbols, pos0)
        i0 = _write_extinp(tmp_path / "h2o_EXT.extinp.tmp", x0.name, charge=0, multiplicity=1, do_gradient=1)
        r0 = extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(i0)})
        assert r0["ok"] is True
        _, _, grad_ana = _parse_engrad(tmp_path / "h2o_EXT.engrad")
        assert grad_ana is not None

        h_ang = 1.0e-4
        h_bohr = h_ang / extopt.BOHR_ANG
        # Check all 3 components of atom 0 (O) and atom 1 (H)
        for a in (0, 1):
            for c in range(3):
                pp, pm = pos0.copy(), pos0.copy()
                pp[a, c] += h_ang
                pm[a, c] -= h_ang
                xp = _write_xyz(tmp_path / f"p_{a}_{c}.xyz", symbols, pp)
                xm = _write_xyz(tmp_path / f"m_{a}_{c}.xyz", symbols, pm)
                ip = _write_extinp(tmp_path / f"p_{a}_{c}.extinp.tmp", xp.name, do_gradient=0)
                im = _write_extinp(tmp_path / f"m_{a}_{c}.extinp.tmp", xm.name, do_gradient=0)
                assert extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(ip)})["ok"]
                assert extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(im)})["ok"]
                _, ep_ha, _ = _parse_engrad(tmp_path / f"p_{a}_{c}.engrad")
                _, em_ha, _ = _parse_engrad(tmp_path / f"m_{a}_{c}.engrad")
                fd = (ep_ha - em_ha) / (2.0 * h_bohr)
                assert abs(grad_ana[a, c] - fd) < 1e-5, f"atom={a} comp={c}: ana={grad_ana[a, c]} fd={fd}"


# ---------------------------------------------------------------------------
# 5. Concurrent PAL8 dynamic micro-batching + charge/spin & error isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("transport", ["unix", "tcp"])
def test_concurrent_pal8_microbatching_and_charge_spin_isolation(tmp_path, transport):
    if transport == "unix" and not hasattr(os, "uname"):
        pytest.skip("Unix sockets test is POSIX-only")

    calc = _AnalyticalBatchCalc(delay_s=0.008)
    srv_kw = {"port": 0} if transport == "tcp" else {}

    with extopt.ExtOptServer(calc=calc, batch_window_ms=15.0, max_batch=32, **srv_kw) as srv:
        if transport == "tcp":
            assert srv.endpoint.startswith("tcp:127.0.0.1:")
        else:
            assert srv.endpoint.startswith("unix:")

        rng = np.random.default_rng(2026)
        n_workers = 8
        iters_per_worker = 4
        barrier = threading.Barrier(n_workers)

        def worker_fn(wid: int) -> list[dict]:
            wdir = tmp_path / f"pal_{transport}_{wid}"
            wdir.mkdir()
            symbols = ["C", "H", "H", "O"]
            records = []
            # Each worker has distinct charge/spin to verify zero cross-talk inside a microbatch!
            charge = (-1, 0, 1, 0, -2, 1, 0, 2)[wid]
            mult = (1, 1, 2, 3, 1, 2, 3, 1)[wid]

            for step in range(iters_per_worker):
                pos = np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.08 + 0.03 * wid, 0.1 * step, -0.05 * wid],
                        [-0.35, 1.02 + 0.02 * step, 0.04 * wid],
                        [0.2 * step, -0.4, 1.28 + 0.02 * wid],
                    ],
                    dtype=np.float64,
                ) + rng.normal(0.0, 0.01, size=(4, 3))
                do_grad = 0 if (wid % 4 == 3 and step == 1) else 1
                xyz_p = _write_xyz(wdir / f"s{step}.xyz", symbols, pos)
                inp_p = _write_extinp(
                    wdir / f"s{step}_EXT.extinp.tmp",
                    xyz_p.name,
                    charge=charge,
                    multiplicity=mult,
                    ncores=1,
                    do_gradient=do_grad,
                )
                if step == 0:
                    barrier.wait(timeout=10.0)
                resp = extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(inp_p)})
                assert resp["ok"] is True, f"worker={wid} step={step} failed: {resp}"

                engrad_p = wdir / f"s{step}_EXT.engrad"
                assert engrad_p.is_file()
                n_at, e_ha, grad = _parse_engrad(engrad_p)
                assert n_at == 4

                at = Atoms(symbols=symbols, positions=pos, pbc=False)
                at.info["charge"] = charge
                at.info["spin"] = mult
                e_ref, f_ref = _analytical_ef(at)
                assert np.isclose(e_ha, e_ref / extopt.HARTREE_EV, atol=1e-10)
                if do_grad:
                    assert grad is not None
                    assert np.allclose(grad, (-f_ref) * extopt.GRAD_EV_A_TO_HA_BOHR, atol=1e-10)
                else:
                    assert grad is None
                records.append(resp)
            return records

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(worker_fn, w) for w in range(n_workers)]
            all_recs = [r for f in futs for r in f.result()]

        assert len(all_recs) == n_workers * iters_per_worker
        st = srv.stats()
        assert st["requests_ok"] == n_workers * iters_per_worker
        assert st["requests_error"] == 0
        assert st["max_batch_seen"] >= 2, f"Expected dynamic micro-batching (max_batch_seen >= 2), got {st}"
        assert calc.batch_calls >= 1

        # Error isolation: bad point-charge request fails cleanly without hurting server health
        bad_inp = _write_extinp(tmp_path / "bad_pc.extinp.tmp", "missing.xyz", pointcharges="pc.dat")
        bad_resp = extopt_client.call_extopt_endpoint(srv.endpoint, {"extinp": str(bad_inp)})
        assert bad_resp["ok"] is False
        assert "point charge" in bad_resp["error"].lower()

        ping = extopt_client.call_extopt_endpoint(srv.endpoint, {"cmd": "ping"})
        assert ping["ok"] is True and ping["pong"] is True


# ---------------------------------------------------------------------------
# 6. Compiled C99 client AND pure-Python stdlib client end-to-end
# ---------------------------------------------------------------------------

def test_c_client_and_python_client_end_to_end(tmp_path):
    bin_dir = tmp_path / "bin"
    has_cc = any(shutil.which(c) for c in ("cc", "clang", "gcc")) and os.name == "posix"

    py_info = extopt_c.build_or_get_client(target_dir=bin_dir, compile_c=False)
    assert py_info["kind"] == "python"
    assert py_info["compiled"] is False
    assert Path(py_info["path"]).is_file()

    clients = [("python", py_info["path"])]
    if has_cc:
        c_info1 = extopt_c.build_or_get_client(target_dir=bin_dir, compile_c=True)
        assert c_info1["kind"] == "c"
        assert c_info1["compiled"] is True
        assert c_info1["compiler"] is not None
        assert Path(c_info1["path"]).is_file()

        # Second call MUST hit SHA-256 cache without recompiling
        c_info2 = extopt_c.build_or_get_client(target_dir=bin_dir, compile_c=True)
        assert c_info2["kind"] == "c"
        assert c_info2["compiled"] is False
        assert c_info2["path"] == c_info1["path"]
        clients.append(("c", c_info1["path"]))

    calc = _AnalyticalBatchCalc()
    symbols = ["O", "H", "H"]
    pos = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float64)

    # Test both Unix and TCP endpoints with real subprocess client invocations
    server_configs = [("tcp", {"port": 0})]
    if os.name == "posix":
        server_configs.insert(0, ("unix", {}))

    for transport, srv_kw in server_configs:
        with extopt.ExtOptServer(calc=calc, batch_window_ms=0.0, **srv_kw) as srv:
            engrad_texts: dict[str, str] = {}
            for kind, cli_path in clients:
                # Include a space in directory name AND invoke using a RELATIVE filename from that cwd!
                work = tmp_path / f"dir with space_{transport}_{kind}"
                work.mkdir()
                _write_xyz(work / "mol.xyz", symbols, pos)
                _write_extinp(work / "mol_EXT.extinp.tmp", "mol.xyz", charge=0, multiplicity=1, do_gradient=1)

                # Test via MENA_EXTOPT_ENDPOINT env var + relative extinp path
                env = dict(os.environ)
                env[extopt_client.ENDPOINT_ENV] = srv.endpoint
                proc = subprocess.run(
                    [cli_path, "mol_EXT.extinp.tmp"],
                    cwd=str(work),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"{kind}/{transport} failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
                engrad = work / "mol_EXT.engrad"
                assert engrad.is_file()
                engrad_texts[kind] = engrad.read_text(encoding="utf-8")

                # Test --ping via --endpoint CLI flag (no env var)
                clean_env = {k: v for k, v in os.environ.items() if k != extopt_client.ENDPOINT_ENV}
                p_ping = subprocess.run(
                    [cli_path, "--endpoint", srv.endpoint, "--ping"],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert p_ping.returncode == 0, p_ping.stderr
                assert json.loads(p_ping.stdout)["pong"] is True

                # Test error propagation on point-charge rejection -> non-zero exit code
                _write_extinp(work / "pc_EXT.extinp.tmp", "mol.xyz", pointcharges="charges.pc")
                p_err = subprocess.run(
                    [cli_path, "--endpoint", srv.endpoint, str(work / "pc_EXT.extinp.tmp")],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert p_err.returncode != 0
                assert "point charge" in p_err.stderr.lower()

            if "c" in engrad_texts:
                assert engrad_texts["c"] == engrad_texts["python"]


# ---------------------------------------------------------------------------
# 7. CLI `mena extopt setup` and `mena extopt run` with mock ORCA executable
# ---------------------------------------------------------------------------

def _parse_and_run_extopt_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mena")
    sub = ap.add_subparsers(dest="cmd")
    extopt.add_extopt_subparser(sub)
    ns = ap.parse_args(["extopt", *argv])
    return extopt.run_extopt_cli(ns)


def test_cli_setup_prints_orca_snippet_and_notices(tmp_path, capsys):
    rc = _parse_and_run_extopt_cli([
        "setup",
        "--model", "lam5-v1",
        "--endpoint", "unix:/tmp/mena-test-ep.sock",
        "--out-dir", str(tmp_path / "bin"),
        "--no-compile",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "! GOAT ExtOpt" in out
    assert "ProgExt" in out
    assert "mena extopt serve" in out
    assert "FAccTs GmbH" in out
    assert "not affiliated" in out.lower()
    assert "transition metal" in out.lower() or "transition-metal" in out.lower()
    assert "bond-breaking" in out.lower()


def test_cli_run_end_to_end_with_mock_orca(tmp_path, monkeypatch):
    calc = _AnalyticalBatchCalc()
    monkeypatch.setattr(extopt, "_build_calculator", lambda **kw: calc)

    # Create a mock ORCA input file
    job_inp = tmp_path / "butane_goat.inp"
    job_inp.write_text("! GOAT ExtOpt\n* xyz 0 1\nH 0 0 0\nH 0 0 0.75\n*\n", encoding="utf-8")

    # Create a mock executable script that plays the exact role of ORCA `!ExtOpt`:
    # writes .xyz + .extinp.tmp, invokes $EXTOPTEXE, reads & validates .engrad.
    mock_orca = tmp_path / "mock_orca.py"
    marker = tmp_path / "mock_orca_result.json"
    mock_orca.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "inp = Path(sys.argv[1])\n"
        "extra = sys.argv[2:]\n"
        "exe = os.environ['EXTOPTEXE']\n"
        "assert os.environ.get('MENA_EXTOPT_ENDPOINT'), 'MENA_EXTOPT_ENDPOINT missing'\n"
        "assert os.environ.get('MENA_EXTOPT_CLIENT'), 'MENA_EXTOPT_CLIENT missing'\n"
        "work = inp.parent\n"
        "xyz = work / 'job_EXT.xyz'\n"
        "xyz.write_text('2\\nmock orca\\nH 0.0 0.0 0.0\\nH 0.0 0.0 0.90\\n', encoding='utf-8')\n"
        "extinp = work / 'job_EXT.extinp.tmp'\n"
        "extinp.write_text('job_EXT.xyz\\n0\\n1\\n2\\n1\\n', encoding='utf-8')\n"
        "p = subprocess.run([exe, str(extinp)], capture_output=True, text=True)\n"
        "assert p.returncode == 0, f'client failed: {p.stderr}'\n"
        "engrad = work / 'job_EXT.engrad'\n"
        "vals = [l.strip() for l in engrad.read_text().splitlines() if l.strip() and not l.startswith('#')]\n"
        "assert int(vals[0]) == 2 and len(vals) == 2 + 6\n"
        f"Path({str(marker)!r}).write_text(json.dumps({{'extra': extra, 'E_Ha': float(vals[1]), 'g': [float(v) for v in vals[2:]], 'endpoint': os.environ['MENA_EXTOPT_ENDPOINT']}}))\n",
        encoding="utf-8",
    )
    mock_orca.chmod(mock_orca.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    orca_cmd = mock_orca
    if os.name == "nt":  # Windows cannot execute a .py file directly (WinError 193); real ORCA is orca.exe
        orca_cmd = tmp_path / "mock_orca.cmd"
        orca_cmd.write_text(f'@"{sys.executable}" "{mock_orca}" %*\r\n', encoding="utf-8")

    rc = _parse_and_run_extopt_cli([
        "run",
        str(job_inp),
        "--orca-cmd", str(orca_cmd),
        "--extra-args", "--mock-flag 42",
    ])
    assert rc == 0
    assert marker.is_file()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["extra"] == ["--mock-flag", "42"]

    at = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]], pbc=False)
    e_ref, f_ref = _analytical_ef(at)
    assert np.isclose(data["E_Ha"], e_ref / extopt.HARTREE_EV, atol=1e-10)
    assert np.allclose(
        np.array(data["g"]).reshape(2, 3),
        (-f_ref) * extopt.GRAD_EV_A_TO_HA_BOHR,
        atol=1e-10,
    )

    # Verify the private temporary server was shut down and its socket cleaned up
    ep = data["endpoint"]
    if ep.startswith("unix:"):
        assert not Path(ep[5:]).exists()
    with pytest.raises(OSError):
        extopt_client.call_extopt_endpoint(ep, {"cmd": "ping"}, timeout=1.0)

    # Verify non-zero ORCA exit code propagates cleanly
    fail_orca = tmp_path / "fail_orca.py"
    fail_orca.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(7)\n", encoding="utf-8")
    fail_orca.chmod(fail_orca.stat().st_mode | stat.S_IXUSR)
    fail_cmd = fail_orca
    if os.name == "nt":
        fail_cmd = tmp_path / "fail_orca.cmd"
        fail_cmd.write_text(f'@"{sys.executable}" "{fail_orca}" %*\r\n', encoding="utf-8")
    rc_fail = _parse_and_run_extopt_cli(["run", str(job_inp), "--orca-cmd", str(fail_cmd), "--no-compile"])
    assert rc_fail == 7


def test_extopt_client_cli_and_shutdown_command(tmp_path):
    calc = _AnalyticalBatchCalc()
    with extopt.ExtOptServer(calc=calc, port=0, batch_window_ms=0.0) as srv:
        xyz = _write_xyz(tmp_path / "a.xyz", ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        inp = _write_extinp(tmp_path / "a_EXT.extinp.tmp", xyz.name)

        # Invoke via `mena extopt client`
        rc = _parse_and_run_extopt_cli(["client", str(inp), "--endpoint", srv.endpoint])
        assert rc == 0
        assert (tmp_path / "a_EXT.engrad").is_file()

        # Stats command via client CLI
        rc_st = _parse_and_run_extopt_cli(["client", "--stats", "--endpoint", srv.endpoint])
        assert rc_st == 0

        # Shutdown command sets server stop event
        rc_sd = _parse_and_run_extopt_cli(["client", "--shutdown", "--endpoint", srv.endpoint])
        assert rc_sd == 0
        assert srv._stop_event.wait(timeout=2.0)
