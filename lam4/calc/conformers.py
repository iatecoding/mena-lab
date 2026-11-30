"""Native zero-dependency conformer search engine (`search_conformers`) for MenaCalculator & ASE."""
from __future__ import annotations

import math
import time
from typing import Any, Callable

from ase import Atoms
from ase.data import chemical_symbols
from ase.optimize import LBFGS
import numpy as np

from lam4.calc.conformers_graph import (
    TRANSITION_METALS, MolGraph, apply_ring_flap, build_mol_graph,
    relieve_steric_clashes, rotate_about_axis, same_stereo, same_topology, symmetry_kabsch_rmsd,
)
from lam4.calc.gk_multipole import compute_multipole_gbsa
from lam4.calc.physics import MOL_KCAL_TO_EV
from lam4.calc.precision_hygiene import run_safe_ase_relax

EV_TO_KCAL: float = 1.0 / MOL_KCAL_TO_EV
R_CAL_MOL_K: float = 1.98720425864083
R_KCAL_MOL_K: float = R_CAL_MOL_K * 1e-3
# Avoid +/-60 and 180 deltas so staggered inputs never land on eclipsed rotational TS ridges
_ROT1_DEG: tuple[float, ...] = (120.0, -120.0, 150.0, -150.0, 90.0, -90.0, 30.0, -30.0, 105.0, -105.0, 135.0, -135.0, 165.0, -165.0, 45.0, -45.0, 75.0, -75.0, 15.0, -15.0)
_HOP_DEG = np.array([-150.0, -120.0, -90.0, 90.0, 120.0, 150.0], dtype=np.float64)
_CANON_DEG: tuple[float, ...] = (-150.0, -120.0, -90.0, 0.0, 90.0, 120.0, 150.0)


def _emit(cb: Callable[[dict[str, Any]], Any] | None, stage: str, r: int, nr: int, done: int, tot: int, nu: int) -> None:
    if cb is not None:
        cb({"stage": stage, "round": int(r), "n_rounds": int(nr), "done": int(done), "total": int(tot), "n_unique": int(nu)})


def _clone(base: Atoms, pos: np.ndarray) -> Atoms:
    at = base.copy(); at.calc = None; at.set_positions(np.asarray(pos, dtype=np.float64))
    return at


def _apply_rotations(pos: np.ndarray, graph: MolGraph, deltas_deg: np.ndarray) -> None:
    for (u, v, rot_idx), deg in zip(graph.rotatable_bonds, deltas_deg):
        if abs(float(deg)) > 1e-6:
            rotate_about_axis(pos, rot_idx, pos[v].copy(), pos[v] - pos[u], math.radians(float(deg)))


def _generate_round0_seeds(base: Atoms, graph: MolGraph, n_seeds: int, rng: np.random.Generator) -> list[Atoms]:
    """Generate Round-0 initial conformations (seed 0 is always the unperturbed input geometry)."""
    pos0 = np.asarray(base.get_positions(), dtype=np.float64)
    seeds: list[Atoms] = [_clone(base, pos0)]
    n_extra = n_seeds - 1
    if n_extra <= 0:
        return seeds
    n_rot, n_flex = len(graph.rotatable_bonds), len(graph.flexible_rings)
    if n_rot == 1:
        for k in range(n_extra):
            ang = _ROT1_DEG[k] if k < len(_ROT1_DEG) else _ROT1_DEG[k % 8] + float(rng.uniform(-10.0, 10.0))
            p = pos0.copy()
            _apply_rotations(p, graph, np.array([ang + float(rng.uniform(-6.0, 6.0))], dtype=np.float64))
            if n_flex > 0 and (k % 2 == 1):
                apply_ring_flap(p, graph.flexible_rings[k % n_flex], graph.adj, rng)
            seeds.append(_clone(base, relieve_steric_clashes(p + rng.normal(0.0, 0.025, size=p.shape), graph)))
    elif n_rot == 2:
        pts = [(a, b) for a in (-120.0, 0.0, 120.0) for b in (-120.0, 0.0, 120.0) if (a or b)]
        pts += [(a, b) for a in (-150.0, -90.0, 90.0, 150.0) for b in (-120.0, 120.0)]
        for k in range(n_extra):
            p = pos0.copy()
            d = (np.array(pts[k], dtype=np.float64) + rng.uniform(-8.0, 8.0, size=2)) if k < len(pts) else rng.uniform(-180.0, 180.0, size=2)
            _apply_rotations(p, graph, d)
            if n_flex > 0 and (k % 2 == 1):
                apply_ring_flap(p, graph.flexible_rings[k % n_flex], graph.adj, rng)
            seeds.append(_clone(base, relieve_steric_clashes(p + rng.normal(0.0, 0.02, size=p.shape), graph)))
    elif n_rot >= 3:
        n_single = min(n_rot, max(1, n_extra // 4))
        for r_i in range(n_single):
            p, d = pos0.copy(), np.zeros(n_rot, dtype=np.float64)
            d[r_i] = float(rng.choice(_HOP_DEG)) + float(rng.uniform(-8.0, 8.0))
            _apply_rotations(p, graph, d)
            seeds.append(_clone(base, relieve_steric_clashes(p + rng.normal(0.0, 0.02, size=p.shape), graph)))
        n_lhs = n_extra - n_single
        if n_lhs > 0:
            lhs = np.empty((n_lhs, n_rot), dtype=np.float64)
            for j in range(n_rot):
                lhs[:, j] = np.array([_CANON_DEG[int(i) % len(_CANON_DEG)] for i in rng.permutation(n_lhs)]) + rng.uniform(-18.0, 18.0, size=n_lhs)
            for k in range(n_lhs):
                p = pos0.copy(); _apply_rotations(p, graph, lhs[k])
                if n_flex > 0 and rng.random() < 0.65:
                    for _ in range(min(2, n_flex)):
                        apply_ring_flap(p, graph.flexible_rings[int(rng.integers(0, n_flex))], graph.adj, rng)
                seeds.append(_clone(base, relieve_steric_clashes(p + rng.normal(0.0, 0.02, size=p.shape), graph)))
    else:
        for k in range(n_extra):
            p, flapped = pos0.copy(), False
            if n_flex > 0:
                flapped = any(apply_ring_flap(p, graph.flexible_rings[int(rng.integers(0, n_flex))], graph.adj, rng) for _ in range(1 if (k % 2 == 0) else 2))
            seeds.append(_clone(base, relieve_steric_clashes(p + rng.normal(0.0, 0.06 if flapped else float(rng.uniform(0.05, 0.14)), size=p.shape), graph)))
    return seeds


def _generate_hop_candidates(
    unique_pool: list[dict[str, Any]], base: Atoms, graph: MolGraph, n_cands: int, win_kcal: float, rng: np.random.Generator
) -> list[Atoms]:
    """GOAT-inspired uphill basin-hopping proposals from low-energy discovered minima."""
    if not unique_pool:
        return _generate_round0_seeds(base, graph, n_cands, rng)
    e0 = unique_pool[0]["gas_energy_eV"]
    parents = [u for u in unique_pool if (u["gas_energy_eV"] - e0) * EV_TO_KCAL <= win_kcal + 3.0][:12] or unique_pool[:1]
    probs = 1.0 / np.sqrt(np.arange(1, len(parents) + 1, dtype=np.float64)); probs /= probs.sum()
    n_rot, n_flex = len(graph.rotatable_bonds), len(graph.flexible_rings)
    cands: list[Atoms] = []
    for k in range(n_cands):
        p = np.asarray(parents[0 if k == 0 else int(rng.choice(len(parents), p=probs))]["atoms"].get_positions(), dtype=np.float64).copy()
        if n_rot > 0:
            k_rot = int(rng.integers(1, min(3, n_rot) + 1)) if rng.random() < 0.7 else min(n_rot, max(2, n_rot // 2 + 1))
            chosen, d = rng.choice(n_rot, size=k_rot, replace=False), np.zeros(n_rot, dtype=np.float64)
            d[chosen] = rng.choice(_HOP_DEG, size=k_rot) + rng.uniform(-10.0, 10.0, size=k_rot)
            _apply_rotations(p, graph, d)
        flapped = any(apply_ring_flap(p, graph.flexible_rings[int(rng.integers(0, n_flex))], graph.adj, rng) for _ in range(int(rng.integers(1, min(2, n_flex) + 1)))) if (n_flex > 0 and (n_rot == 0 or rng.random() < 0.7)) else False
        p += rng.normal(0.0, 0.05 if (n_rot > 0 or flapped) else float(rng.uniform(0.06, 0.14)), size=p.shape)
        cands.append(_clone(base, relieve_steric_clashes(p, graph)))
    return cands


def _relax_serial_one(calc: Any, at: Atoms, fmax: float, max_steps: int, maxstep: float = 0.2) -> dict[str, Any] | None:
    try:
        work = at.copy(); work.calc = calc
        if len(work) <= 1:
            e = float(work.get_potential_energy()); work.calc = None
            return {"atoms": work, "final_energy": e, "final_fmax": 0.0, "converged": True} if math.isfinite(e) else None
        conv, fm = run_safe_ase_relax(LBFGS(work, maxstep=maxstep, logfile=None), work, fmax=fmax, steps=max_steps, calc=calc)
        e, pos = float(work.get_potential_energy()), np.asarray(work.get_positions(), dtype=np.float64); work.calc = None
        if not (math.isfinite(e) and math.isfinite(fm) and bool(np.all(np.isfinite(pos)))):
            return None
        return {"atoms": work, "final_energy": e, "final_fmax": float(fm), "converged": bool(conv)}
    except Exception:
        return None


def _relax_microbatch(calc: Any, batch: list[Atoms], *, fmax: float, max_steps: int, use_batched: bool, maxstep: float = 0.2) -> list[dict[str, Any] | None]:
    if not batch:
        return []
    if use_batched:
        try:
            raw = calc.relax_batch(batch, fmax=float(fmax), steps=int(max_steps), maxstep=float(maxstep), max_batch=len(batch))
            return [
                {"atoms": r["atoms"], "final_energy": float(r["final_energy"]), "final_fmax": float(r["final_fmax"]), "converged": bool(r["converged"])}
                if (math.isfinite(float(r["final_energy"])) and math.isfinite(float(r["final_fmax"])) and bool(np.all(np.isfinite(r["atoms"].get_positions())))) else None
                for r in raw
            ]
        except Exception:
            pass
    return [_relax_serial_one(calc, at, fmax, max_steps, maxstep=maxstep) for at in batch]


def _merge_unique(
    unique_pool: list[dict[str, Any]], new_valid: list[dict[str, Any]], graph: MolGraph,
    *, rmsd_threshold: float, energy_threshold_kcal: float, energy_window_kcal: float,
) -> bool:
    """Merge `new_valid` into `unique_pool` in place; return True if a new in-window conformer or lower min was found."""
    prev_e_min = unique_pool[0]["gas_energy_eV"] if unique_pool else float("inf")
    added: list[dict[str, Any]] = []
    for cand in sorted(new_valid, key=lambda x: x["gas_energy_eV"]):
        ce, cp = cand["gas_energy_eV"], cand["pos"]
        matched = next(
            (u for u in unique_pool if abs(ce - u["gas_energy_eV"]) * EV_TO_KCAL <= energy_threshold_kcal and symmetry_kabsch_rmsd(graph, cp, u["pos"]) <= rmsd_threshold),
            None,
        )
        if matched is None:
            unique_pool.append(cand); added.append(cand)
        elif (cand["converged"] and not matched["converged"]) or (cand["converged"] == matched["converged"] and ce < matched["gas_energy_eV"]):
            matched["atoms"], matched["pos"] = cand["atoms"], cp
            matched["gas_energy_eV"] = matched["energy_eV"] = ce
            matched["fmax_eV_A"], matched["converged"] = cand["fmax_eV_A"], cand["converged"]
    unique_pool.sort(key=lambda x: x["gas_energy_eV"])
    if not unique_pool:
        return False
    cur_e_min = unique_pool[0]["gas_energy_eV"]
    return (prev_e_min - cur_e_min > energy_threshold_kcal * MOL_KCAL_TO_EV) or any((c["gas_energy_eV"] - cur_e_min) * EV_TO_KCAL <= energy_window_kcal for c in added)


def _apply_refined(u: dict[str, Any], r: dict[str, Any] | None, graph: MolGraph, p_topo: bool, p_stereo: bool, fmax_acc: float) -> None:
    if r is None:
        return
    p_new = np.asarray(r["atoms"].get_positions(), dtype=np.float64)
    if (p_topo and not same_topology(graph, p_new)) or (p_stereo and not same_stereo(graph, p_new)):
        return
    e_new, fm_new = float(r["final_energy"]), float(r["final_fmax"])
    conv_new = bool(r["converged"]) or (fm_new <= fmax_acc)
    if (conv_new and not u["converged"]) or e_new <= u["gas_energy_eV"] + 1e-5 or fm_new < u["fmax_eV_A"]:
        u["atoms"], u["pos"], u["gas_energy_eV"], u["energy_eV"] = r["atoms"], p_new, e_new, e_new
        u["fmax_eV_A"], u["converged"] = fm_new, conv_new


def _finish_and_polish(
    calc: Any, unique_pool: list[dict[str, Any]], graph: MolGraph, *, fmax: float, max_steps: int, batch_size: int,
    use_batched: bool, preserve_topology: bool, preserve_stereo: bool, rmsd_threshold: float,
    energy_threshold_kcal: float, energy_window_kcal: float, cancel_cb: Callable[[], bool] | None,
) -> tuple[list[dict[str, Any]], int]:
    """Restart stalled unconverged frames (fresh L-BFGS), tighten near-RMSD shadows, and drop unconverged outliers."""
    e0 = unique_pool[0]["gas_energy_eV"]
    unconv = [i for i, u in enumerate(unique_pool) if (not u["converged"]) and (u["gas_energy_eV"] - e0) * EV_TO_KCAL <= energy_window_kcal + 3.0]
    if unconv and max_steps >= 20:
        for s in range(0, len(unconv), batch_size):
            if cancel_cb is not None and cancel_cb():
                break
            sub = unconv[s : s + batch_size]
            for k, r in zip(sub, _relax_microbatch(calc, [unique_pool[k]["atoms"] for k in sub], fmax=fmax, max_steps=min(max_steps, 120), use_batched=use_batched, maxstep=0.1)):
                _apply_refined(unique_pool[k], r, graph, preserve_topology, preserve_stereo, fmax)
        for k in [k for k in unconv if not unique_pool[k]["converged"]][:24]:
            if cancel_cb is not None and cancel_cb():
                break
            _apply_refined(unique_pool[k], _relax_serial_one(calc, unique_pool[k]["atoms"], fmax=fmax, max_steps=min(max_steps, 80), maxstep=0.1), graph, preserve_topology, preserve_stereo, fmax)
        dedup0: list[dict[str, Any]] = []
        _merge_unique(dedup0, unique_pool, graph, rmsd_threshold=rmsd_threshold, energy_threshold_kcal=energy_threshold_kcal, energy_window_kcal=energy_window_kcal)
        unique_pool = dedup0

    if unique_pool and max_steps >= 40 and fmax > 0.01 and not (cancel_cb is not None and cancel_cb()):
        e0, shad = unique_pool[0]["gas_energy_eV"], set()
        for i in range(len(unique_pool)):
            if (unique_pool[i]["gas_energy_eV"] - e0) * EV_TO_KCAL > energy_window_kcal + 2.0:
                break
            for j in range(i + 1, len(unique_pool)):
                de = (unique_pool[j]["gas_energy_eV"] - unique_pool[i]["gas_energy_eV"]) * EV_TO_KCAL
                if de > 1.0:
                    break
                if de > energy_threshold_kcal and symmetry_kabsch_rmsd(graph, unique_pool[i]["pos"], unique_pool[j]["pos"]) <= rmsd_threshold:
                    shad.add(i); shad.add(j)
        if shad:
            fmax_p, p_steps = min(fmax, 0.01), min(max_steps, 80)
            for s in range(0, len(shad), batch_size):
                sub = sorted(shad)[s : s + batch_size]
                for k, r in zip(sub, _relax_microbatch(calc, [unique_pool[k]["atoms"] for k in sub], fmax=fmax_p, max_steps=p_steps, use_batched=use_batched, maxstep=0.1)):
                    _apply_refined(unique_pool[k], r, graph, preserve_topology, preserve_stereo, fmax)
            dedup1: list[dict[str, Any]] = []
            _merge_unique(dedup1, unique_pool, graph, rmsd_threshold=rmsd_threshold, energy_threshold_kcal=energy_threshold_kcal, energy_window_kcal=energy_window_kcal)
            unique_pool = dedup1

    dropped = 0
    if any(u["converged"] for u in unique_pool):
        kept_conv = [u for u in unique_pool if u["converged"]]
        dropped, unique_pool = len(unique_pool) - len(kept_conv), kept_conv
    # Eliminate rotational saddle-point traps on 1-rotor PESs (e.g. eclipsed +/-120 or 0 deg TS ridges)
    if len(graph.rotatable_bonds) == 1 and len(unique_pool) > 1 and max_steps >= 40 and not (cancel_cb is not None and cancel_cb()):
        e0 = unique_pool[0]["gas_energy_eV"]
        hi = [i for i, u in enumerate(unique_pool) if (u["gas_energy_eV"] - e0) * EV_TO_KCAL > 1.5]
        if hi:
            nudged = []
            for k in hi:
                p_n = unique_pool[k]["pos"].copy()
                _apply_rotations(p_n, graph, np.array([15.0], dtype=np.float64))
                nudged.append(_clone(unique_pool[k]["atoms"], p_n))
            res_n = _relax_microbatch(calc, nudged, fmax=fmax, max_steps=min(max_steps, 100), use_batched=use_batched, maxstep=0.1)
            saddle = {k for k, r in zip(hi, res_n) if r is not None and (unique_pool[k]["gas_energy_eV"] - float(r["final_energy"])) * EV_TO_KCAL > 0.25}
            if saddle:
                unique_pool = [u for i, u in enumerate(unique_pool) if i not in saddle]
    return unique_pool, dropped


def _rescore_water(calc: Any, unique_pool: list[dict[str, Any]], warnings_out: list[str]) -> None:
    """Evaluate OBC2 + Generalized Kirkwood single-point aqueous solvation on gas-phase minima."""
    atoms_list = [u["atoms"] for u in unique_pool]
    if callable(getattr(calc, "eval_batch", None)):
        evals = calc.eval_batch(atoms_list, properties=("energy", "multipoles"))
    else:
        evals = [(calc.calculate(at.copy(), properties=("energy", "multipoles")), dict(calc.results))[1] for at in atoms_list]
    warned_no_dip = False
    for u, res in zip(unique_pool, evals):
        q = res.get("charges")
        if q is None:
            raise ValueError("solvent='water' requires atomic 'charges' from the calculator.")
        dip = res.get("atomic_dipoles")
        if dip is None and isinstance(res.get("multipoles"), dict):
            dip = res["multipoles"].get("atomic_dipoles")
        if dip is None and not warned_no_dip:
            warned_no_dip = True; warnings_out.append("Calculator did not return atomic_dipoles; water rescoring used monopole OBC2 only.")
        dg = float(compute_multipole_gbsa(np.asarray(u["atoms"].get_atomic_numbers(), dtype=np.int64), u["pos"], q, dip, method="obc2", radii_set="mbondi2", eps_solv=78.4, use_mps=False)["dg_solv"])
        u["dg_solv_kcal"], u["energy_eV"] = dg, float(u["gas_energy_eV"] + dg * MOL_KCAL_TO_EV)


def _collect_warnings(base: Atoms, graph: MolGraph, solvent_norm: str) -> list[str]:
    warns: list[str] = []
    if any(bool(x) for x in base.get_pbc()):
        warns.append("Periodic boundary conditions detected; conformer search is designed for isolated molecules.")
    if graph.n_components > 1:
        warns.append(f"Structure has {graph.n_components} disconnected covalent fragments; only intramolecular conformations are sampled.")
    tms = sorted({chemical_symbols[int(zi)] for zi in graph.z.tolist() if int(zi) in TRANSITION_METALS})
    if tms:
        warns.append(f"Transition metal elements detected ({', '.join(tms)}); MLIP conformer rankings and covalent-graph checks may be less reliable for coordination complexes.")
    if solvent_norm == "water":
        warns.append("Water mode performs analytical OBC2 + GK-Dipole aqueous single-point rescoring on gas-phase minima (solvent_mode='water_rescore'), not solvent-relaxed optimization.")
        q_tot, z_set = float(base.info.get("charge", 0.0)), set(graph.z.tolist())
        if abs(q_tot) > 1e-3 or len(graph.rotatable_bonds) >= 5 or (7 in z_set and 8 in z_set and len(graph.rotatable_bonds) >= 2):
            warns.append("Caution: gas-phase relaxation before aqueous rescoring can over-stabilize intramolecular hydrogen bonds or salt bridges in charged, zwitterionic, or flexible polar molecules.")
    return warns


def search_conformers(
    calc, atoms: Atoms, *, n_seeds: int = 32, n_rounds: int = 2, energy_window_kcal: float = 6.0,
    rmsd_threshold: float = 0.25, energy_threshold_kcal: float = 0.05, fmax: float = 0.03,
    max_steps: int = 200, temperature_K: float = 298.15, solvent: str = "gas", seed: int = 0,
    preserve_topology: bool = True, preserve_stereo: bool = True, max_conformers: int = 50,
    batch_size: int = 32, progress_cb=None, cancel_cb=None,
) -> dict[str, Any]:
    """Run native multi-round batched conformer search with symmetry-aware deduplication and optional OBC2+GK water rescoring."""
    t0 = time.perf_counter()
    if len(atoms) == 0:
        raise ValueError("atoms must contain at least one atom")
    solvent_norm = str(solvent).strip().lower()
    if solvent_norm not in ("gas", "water") or int(n_seeds) < 1 or int(n_rounds) < 1 or float(temperature_K) <= 0.0 or float(energy_window_kcal) < 0.0:
        raise ValueError("Invalid search_conformers arguments: solvent in ('gas','water'), n_seeds>=1, n_rounds>=1, temperature_K>0, energy_window_kcal>=0")

    n_seeds_i, n_rounds_i, batch_i, max_conf_i = int(n_seeds), int(n_rounds), max(1, int(batch_size)), max(1, int(max_conformers))
    base_atoms = atoms.copy(); base_atoms.calc = None
    graph = build_mol_graph(base_atoms)
    warnings_out = _collect_warnings(base_atoms, graph, solvent_norm)
    rng = np.random.default_rng(int(seed))
    use_batched = (not any(bool(x) for x in base_atoms.get_pbc())) and callable(getattr(calc, "relax_batch", None)) and len(base_atoms) > 1

    unique_pool: list[dict[str, Any]] = []
    n_generated = n_rej_topo = n_rej_stereo = n_rej_fail = rounds_completed = 0
    converged_rounds = cancelled = False
    total_budget = n_seeds_i * n_rounds_i

    for r_idx in range(n_rounds_i):
        if cancel_cb is not None and cancel_cb():
            cancelled = True; break
        _emit(progress_cb, "generate", r_idx, n_rounds_i, n_generated, total_budget, len(unique_pool))
        cands = _generate_round0_seeds(base_atoms, graph, n_seeds_i, rng) if r_idx == 0 else _generate_hop_candidates(unique_pool, base_atoms, graph, n_seeds_i, float(energy_window_kcal), rng)
        round_valid: list[dict[str, Any]] = []
        for start in range(0, len(cands), batch_i):
            if cancel_cb is not None and cancel_cb():
                cancelled = True; break
            sub = cands[start : start + batch_i]; relaxed = _relax_microbatch(calc, sub, fmax=float(fmax), max_steps=int(max_steps), use_batched=use_batched); n_generated += len(sub)
            for res in relaxed:
                if res is None:
                    n_rej_fail += 1; continue
                at_r, pos_r = res["atoms"], np.asarray(res["atoms"].get_positions(), dtype=np.float64)
                if preserve_topology and not same_topology(graph, pos_r):
                    n_rej_topo += 1; continue
                if preserve_stereo and not same_stereo(graph, pos_r):
                    n_rej_stereo += 1; continue
                round_valid.append({"atoms": at_r, "pos": pos_r, "gas_energy_eV": float(res["final_energy"]), "energy_eV": float(res["final_energy"]), "dg_solv_kcal": None, "fmax_eV_A": float(res["final_fmax"]), "converged": bool(res["converged"]), "origin_round": int(r_idx)})
            _emit(progress_cb, "relax", r_idx, n_rounds_i, n_generated, total_budget, len(unique_pool))
        discovered = _merge_unique(unique_pool, round_valid, graph, rmsd_threshold=float(rmsd_threshold), energy_threshold_kcal=float(energy_threshold_kcal), energy_window_kcal=float(energy_window_kcal))
        if cancelled:
            break
        rounds_completed = r_idx + 1
        _emit(progress_cb, "round_done", r_idx, n_rounds_i, n_generated, total_budget, len(unique_pool))
        if r_idx >= 1 and not discovered:
            converged_rounds = True; break

    if unique_pool and not cancelled:
        unique_pool, n_dropped = _finish_and_polish(
            calc, unique_pool, graph, fmax=float(fmax), max_steps=int(max_steps), batch_size=batch_i,
            use_batched=use_batched, preserve_topology=preserve_topology, preserve_stereo=preserve_stereo,
            rmsd_threshold=float(rmsd_threshold), energy_threshold_kcal=float(energy_threshold_kcal),
            energy_window_kcal=float(energy_window_kcal), cancel_cb=cancel_cb,
        )
        n_rej_fail += n_dropped
        if unique_pool and not any(u["converged"] for u in unique_pool):
            warnings_out.append("No conformers reached fmax convergence within max_steps; returning best unconverged structures.")

    solvent_mode = "water_rescore" if solvent_norm == "water" else "gas"
    if solvent_norm == "water" and unique_pool and not cancelled:
        _emit(progress_cb, "solvate", rounds_completed, n_rounds_i, n_generated, total_budget, len(unique_pool))
        _rescore_water(calc, unique_pool, warnings_out)
        unique_pool.sort(key=lambda x: x["energy_eV"])

    n_unique, conformers, conf_entropy, n_eff = len(unique_pool), [], 0.0, 0.0
    if unique_pool:
        e_min_active, e_min_gas = unique_pool[0]["energy_eV"], min(u["gas_energy_eV"] for u in unique_pool)
        kept = [u for u in unique_pool if (u["energy_eV"] - e_min_active) * EV_TO_KCAL <= float(energy_window_kcal) + 1e-12][:max_conf_i]
        rel_e = np.array([(u["energy_eV"] - e_min_active) * EV_TO_KCAL for u in kept], dtype=np.float64)
        log_w = -rel_e / (R_KCAL_MOL_K * float(temperature_K))
        w = np.exp(log_w - float(np.max(log_w))); probs = w / float(np.sum(w))
        shannon = max(0.0, float(-np.sum(probs[probs > 0.0] * np.log(probs[probs > 0.0]))))
        conf_entropy, n_eff, best_pos = float(R_CAL_MOL_K * shannon), float(math.exp(shannon)), kept[0]["pos"]
        for i, u in enumerate(kept):
            rank, rel_kcal, bw = i + 1, (0.0 if i == 0 else float(rel_e[i])), float(probs[i])
            at_out = u["atoms"].copy(); at_out.calc = None
            at_out.info.update({"energy_eV": float(u["energy_eV"]), "rel_energy_kcal": rel_kcal, "boltzmann_weight": bw, "rank": rank})
            conformers.append({"rank": rank, "atoms": at_out, "energy_eV": float(u["energy_eV"]), "rel_energy_kcal": rel_kcal, "gas_energy_eV": float(u["gas_energy_eV"]), "gas_rel_energy_kcal": float((u["gas_energy_eV"] - e_min_gas) * EV_TO_KCAL), "dg_solv_kcal": u["dg_solv_kcal"], "boltzmann_weight": bw, "rmsd_to_best_A": 0.0 if i == 0 else float(symmetry_kabsch_rmsd(graph, best_pos, u["pos"])), "fmax_eV_A": float(u["fmax_eV_A"]), "converged": bool(u["converged"]), "origin_round": int(u["origin_round"])})
    else:
        warnings_out.append("No valid conformers survived filtering/relaxation.")

    _emit(progress_cb, "done", rounds_completed, n_rounds_i, n_generated, total_budget, n_unique)
    return {
        "conformers": conformers, "n_unique": n_unique, "n_within_window": len(conformers), "n_generated": n_generated,
        "n_rejected_topology": n_rej_topo, "n_rejected_stereo": n_rej_stereo, "n_rejected_failed": n_rej_fail,
        "n_rotatable_bonds": len(graph.rotatable_bonds), "n_rings": int(graph.n_rings),
        "n_stereocenters": len(graph.chiral_centers) + len(graph.ez_bonds), "temperature_K": float(temperature_K),
        "energy_window_kcal": float(energy_window_kcal), "solvent": solvent_norm, "solvent_mode": solvent_mode,
        "conf_entropy_cal_mol_K": conf_entropy, "n_eff_conformers": n_eff, "converged_rounds": bool(converged_rounds),
        "rounds_completed": int(rounds_completed), "cancelled": bool(cancelled), "elapsed_s": float(time.perf_counter() - t0),
        "warnings": warnings_out,
    }
