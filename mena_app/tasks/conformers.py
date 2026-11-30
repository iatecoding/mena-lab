"""Molecular conformer search: batched torsion/ring exploration, Boltzmann ensemble, and chemist-ready outputs."""

from __future__ import annotations

import csv
import json
from typing import Any

from mena_app import report as R
from mena_app.runtime import UserError
from mena_app.tasks.common import LOT_LABELS, lot_used, setup

HARTREE_EV = 27.211386245988


def _search_conformers(*args, **kwargs) -> dict[str, Any]:
    from lam4.calc.conformers import search_conformers

    return search_conformers(*args, **kwargs)


def _xyz_comment(conf: dict[str, Any], solvent: str) -> str:
    e_ev = float(conf["energy_eV"])
    e_ha = e_ev / HARTREE_EV
    de_kcal = float(conf["rel_energy_kcal"])
    weight = float(conf["boltzmann_weight"])
    parts = [
        f"rank={int(conf['rank'])}",
        f"E_eV={e_ev:.6f}",
        f"E_Ha={e_ha:.12f}",
        f"dE_kcal={de_kcal:.3f}",
        f"weight={weight:.4f}",
        f"solvent={solvent}",
    ]
    if conf.get("dg_solv_kcal") is not None:
        parts.append(f"dG_solv_kcal={float(conf['dg_solv_kcal']):.3f}")
    return " ".join(parts)


def _format_xyz_frame(atoms, comment: str) -> str:
    syms = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    lines = [str(len(atoms)), comment]
    for sym, p in zip(syms, pos):
        lines.append(f"{sym:<2s} {float(p[0]):15.8f} {float(p[1]):15.8f} {float(p[2]):15.8f}")
    return "\n".join(lines) + "\n"


def _write_ensemble_files(ctx, conformers: list[dict[str, Any]], res: dict[str, Any], *, lot_s: str | None) -> list[dict[str, str]]:
    solvent = str(res.get("solvent") or "gas")

    ensemble_chunks: list[str] = []
    for c in conformers:
        ensemble_chunks.append(_format_xyz_frame(c["atoms"], _xyz_comment(c, solvent)))

    with open(ctx.path("ensemble.xyz"), "w", encoding="utf-8") as fh:
        fh.write("".join(ensemble_chunks))

    with open(ctx.path("best_conformer.xyz"), "w", encoding="utf-8") as fh:
        fh.write(ensemble_chunks[0])

    with open(ctx.path("conformers.csv"), "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "Rank",
            "RelEnergy_kcal_mol",
            "Energy_eV",
            "Energy_Ha",
            "Boltzmann_pct",
            "RMSD_to_best_A",
            "dG_solv_kcal_mol",
            "fmax_eV_A",
            "Converged",
        ])
        for c in conformers:
            e_ev = float(c["energy_eV"])
            dg = c.get("dg_solv_kcal")
            writer.writerow([
                int(c["rank"]),
                f"{float(c['rel_energy_kcal']):.4f}",
                f"{e_ev:.6f}",
                f"{e_ev / HARTREE_EV:.12f}",
                f"{100.0 * float(c['boltzmann_weight']):.2f}",
                f"{float(c['rmsd_to_best_A']):.4f}",
                "" if dg is None else f"{float(dg):.4f}",
                f"{float(c['fmax_eV_A']):.5f}",
                "true" if bool(c.get("converged", True)) else "false",
            ])

    meta_list = []
    for c in conformers:
        e_ev = float(c["energy_eV"])
        a = c["atoms"]
        meta_list.append({
            "rank": int(c["rank"]),
            "energy_eV": e_ev,
            "energy_Ha": e_ev / HARTREE_EV,
            "rel_energy_kcal": float(c["rel_energy_kcal"]),
            "gas_energy_eV": float(c["gas_energy_eV"]),
            "gas_rel_energy_kcal": float(c["gas_rel_energy_kcal"]),
            "dg_solv_kcal": None if c.get("dg_solv_kcal") is None else float(c["dg_solv_kcal"]),
            "boltzmann_weight": float(c["boltzmann_weight"]),
            "boltzmann_pct": 100.0 * float(c["boltzmann_weight"]),
            "rmsd_to_best_A": float(c["rmsd_to_best_A"]),
            "fmax_eV_A": float(c["fmax_eV_A"]),
            "converged": bool(c.get("converged", True)),
            "origin_round": int(c.get("origin_round", 0)),
            "symbols": a.get_chemical_symbols(),
            "positions": [[round(float(v), 6) for v in row] for row in a.get_positions()],
        })

    payload = {
        "model": ctx.model.get("id"),
        "lot": lot_s,
        "solvent": solvent,
        "solvent_mode": res.get("solvent_mode", "water_rescore" if solvent == "water" else "gas"),
        "temperature_K": float(res.get("temperature_K", 298.15)),
        "energy_window_kcal": float(res.get("energy_window_kcal", 6.0)),
        "n_unique": int(res.get("n_unique", len(conformers))),
        "n_within_window": int(res.get("n_within_window", len(conformers))),
        "n_generated": int(res.get("n_generated", 0)),
        "n_rejected_topology": int(res.get("n_rejected_topology", 0)),
        "n_rejected_stereo": int(res.get("n_rejected_stereo", 0)),
        "n_rejected_failed": int(res.get("n_rejected_failed", 0)),
        "n_rotatable_bonds": int(res.get("n_rotatable_bonds", 0)),
        "n_rings": int(res.get("n_rings", 0)),
        "n_stereocenters": int(res.get("n_stereocenters", 0)),
        "conf_entropy_cal_mol_K": float(res.get("conf_entropy_cal_mol_K", 0.0)),
        "n_eff_conformers": float(res.get("n_eff_conformers", 1.0)),
        "converged_rounds": bool(res.get("converged_rounds", False)),
        "rounds_completed": int(res.get("rounds_completed", 0)),
        "cancelled": bool(res.get("cancelled", False)),
        "elapsed_s": float(res.get("elapsed_s", ctx.elapsed())),
        "warnings": list(res.get("warnings") or []),
        "conformers": meta_list,
    }
    with open(ctx.path("conformers.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return [
        {"name": "ensemble.xyz", "label": "Conformer ensemble (XYZ)"},
        {"name": "best_conformer.xyz", "label": "Lowest-energy conformer (XYZ)"},
        {"name": "conformers.csv", "label": "Conformer energies & weights (CSV)"},
        {"name": "conformers.json", "label": "Conformer summary (JSON)"},
    ]


def run(ctx) -> dict[str, Any]:
    p = ctx.params
    atoms = setup(ctx)
    calc = atoms.calc
    if bool(atoms.pbc.any()):
        raise UserError("Conformer search requires an isolated molecule (non-periodic structure).")
    if len(atoms) < 2:
        raise UserError("Conformers needs at least two atoms.")

    n_seeds = int(p["n_seeds"])
    n_rounds = int(p["n_rounds"])
    solvent = str(p.get("solvent") or "gas")
    batch_cap = 16 if ctx.decision.get("low_memory") else 32
    batch_size = min(batch_cap, max(1, n_seeds))

    ctx.status(
        f"searching conformers ({n_seeds} seeds × {n_rounds} round{'s' if n_rounds != 1 else ''}, "
        f"{'water OBC2+GK rescoring' if solvent == 'water' else 'gas phase'})"
    )

    def _progress_cb(ev: dict[str, Any]) -> None:
        if not isinstance(ev, dict):
            return
        stage = str(ev.get("stage") or "searching")
        rnd = ev.get("round")
        done = ev.get("done")
        total = ev.get("total")
        n_uniq = ev.get("n_unique")
        label = ev.get("label") or ev.get("message") or (f"round {rnd}: {stage}" if rnd is not None else stage)
        stats: dict[str, Any] = {}
        if rnd is not None:
            stats["round"] = rnd
        if n_uniq is not None:
            stats["unique"] = n_uniq
        if ev.get("best_energy_eV") is not None:
            stats["best E"] = f"{float(ev['best_energy_eV']):.4f} eV"
        if done is not None and total:
            ctx.progress(int(done), int(total), str(label), stats)
        else:
            ctx.status(str(label))
        best_atoms = ev.get("best_atoms")
        if best_atoms is not None:
            ctx.frame(best_atoms, str(label))

    res = _search_conformers(
        calc,
        atoms,
        n_seeds=n_seeds,
        n_rounds=n_rounds,
        energy_window_kcal=float(p["energy_window"]),
        rmsd_threshold=float(p["rmsd_threshold"]),
        fmax=float(p["fmax"]),
        max_steps=int(p["max_steps"]),
        temperature_K=float(p["temperature"]),
        solvent=solvent,
        seed=int(p["seed"]),
        preserve_topology=True,
        preserve_stereo=bool(p["preserve_stereo"]),
        max_conformers=int(p["max_conformers"]),
        batch_size=batch_size,
        progress_cb=_progress_cb,
        cancel_cb=lambda: bool(ctx.cancelled),
    )

    conformers = list(res.get("conformers") or [])
    warnings = [str(w) for w in (res.get("warnings") or []) if w]
    cancelled = bool(res.get("cancelled", False))
    elapsed_s = float(res.get("elapsed_s", ctx.elapsed()))

    if not conformers:
        if cancelled:
            return {
                "headline": "Stopped before any conformer finished relaxing.",
                "tiles": [
                    R.tile("n_conformers", "Conformers found", 0, "", 0, status="warn"),
                    R.tile("time", "Time", elapsed_s, "s", 1),
                ],
                "facts": {},
                "tables": [],
                "charts": [],
                "viewer": R.viewer([R.frame(atoms, None, label="initial")], atoms),
                "files": [],
                "notes": warnings + ["Stopped by you before any conformer completed."],
                "cancelled": True,
                "raw": {
                    "n_unique": 0,
                    "n_within_window": 0,
                    "n_generated": int(res.get("n_generated", 0)),
                    "warnings": warnings,
                },
            }
        hint = f" ({'; '.join(warnings)})" if warnings else ""
        raise UserError(f"No valid conformers survived topology and stereochemistry checks{hint}. Check the input geometry.")

    best = conformers[0]
    best_atoms = best["atoms"]
    best_e = float(best["energy_eV"])
    best_pct = 100.0 * float(best["boltzmann_weight"])
    n_within = int(res.get("n_within_window", len(conformers)))
    n_unique = int(res.get("n_unique", len(conformers)))
    n_gen = int(res.get("n_generated", 0))
    n_rej_topo = int(res.get("n_rejected_topology", 0))
    n_rej_stereo = int(res.get("n_rejected_stereo", 0))
    n_rej_fail = int(res.get("n_rejected_failed", 0))
    n_rot = int(res.get("n_rotatable_bonds", 0))
    n_rings = int(res.get("n_rings", 0))
    n_stereo = int(res.get("n_stereocenters", 0))
    temp_k = float(res.get("temperature_K", p["temperature"]))
    win_kcal = float(res.get("energy_window_kcal", p["energy_window"]))
    s_conf = float(res.get("conf_entropy_cal_mol_K", 0.0))
    n_eff = float(res.get("n_eff_conformers", 1.0))
    rounds_done = int(res.get("rounds_completed", 0))
    conv_rounds = bool(res.get("converged_rounds", False))
    res_solvent = str(res.get("solvent") or solvent)
    is_water = res_solvent == "water"
    lot_s = lot_used(calc, best_atoms)

    files = _write_ensemble_files(ctx, conformers, res, lot_s=lot_s)

    tiles = [
        R.tile("best_energy", "Lowest energy", best_e, "eV", 5, hint=f"{best_e / HARTREE_EV:.6f} Eh"),
        R.tile(
            "n_conformers",
            "Conformers in window",
            n_within,
            "",
            0,
            status="pass" if n_within >= 1 else "warn",
            hint=f"{n_unique} unique total · ≤ {win_kcal:.1f} kcal/mol",
        ),
        R.tile("n_eff", "Effective conformers (N_eff)", n_eff, "", 2, hint=f"Boltzmann-weighted at {temp_k:.1f} K"),
        R.tile("s_conf", "Conformational entropy", s_conf, "cal/(mol·K)", 2, hint=f"T·S_conf = {temp_k * s_conf / 1000.0:.2f} kcal/mol"),
        R.tile(
            "flexibility",
            "Rotatable bonds / rings",
            f"{n_rot} / {n_rings}",
            "",
            None,
            hint=f"{n_stereo} stereocenter{'s' if n_stereo != 1 else ''}" + (" preserved" if p["preserve_stereo"] and n_stereo else ""),
        ),
        R.tile("time", "Time", elapsed_s, "s", 1, hint=f"{n_gen} candidates · {rounds_done} round{'s' if rounds_done != 1 else ''}"),
    ]

    facts = {
        "Level of theory": LOT_LABELS.get(lot_s, lot_s or "model default"),
        "Solvent": "Water rescoring (OBC2 + GK-Dipole)" if is_water else "Gas phase (vacuum)",
        "Temperature": f"{temp_k:.2f} K",
        "Energy window": f"{win_kcal:.2f} kcal/mol",
        "Candidates relaxed": f"{n_gen} ({n_unique} unique; rejected: {n_rej_topo} topology, {n_rej_stereo} stereo, {n_rej_fail} failed)",
        "Search rounds": f"{rounds_done} ({'converged' if conv_rounds else 'completed'})",
    }

    if is_water:
        cols = ["Rank", "ΔE (kcal/mol)", "Population (%)", "ΔG_solv (kcal/mol)", "ΔE_gas (kcal/mol)", "RMSD to #1 (Å)", "fmax (eV/Å)", "Status"]
        rows = [
            [
                int(c["rank"]),
                round(float(c["rel_energy_kcal"]), 3),
                round(100.0 * float(c["boltzmann_weight"]), 2),
                None if c.get("dg_solv_kcal") is None else round(float(c["dg_solv_kcal"]), 3),
                round(float(c["gas_rel_energy_kcal"]), 3),
                round(float(c["rmsd_to_best_A"]), 3),
                round(float(c["fmax_eV_A"]), 4),
                "converged" if bool(c.get("converged", True)) else "unconverged",
            ]
            for c in conformers
        ]
    else:
        cols = ["Rank", "ΔE (kcal/mol)", "Population (%)", "RMSD to #1 (Å)", "Energy (eV)", "fmax (eV/Å)", "Status"]
        rows = [
            [
                int(c["rank"]),
                round(float(c["rel_energy_kcal"]), 3),
                round(100.0 * float(c["boltzmann_weight"]), 2),
                round(float(c["rmsd_to_best_A"]), 3),
                round(float(c["energy_eV"]), 5),
                round(float(c["fmax_eV_A"]), 4),
                "converged" if bool(c.get("converged", True)) else "unconverged",
            ]
            for c in conformers
        ]

    table_note = "Click any row to view that conformer in 3D." if len(conformers) > 1 else ""
    tables = [R.table("Conformers", cols, rows, table_note)]

    labels = [f"#{int(c['rank'])}" for c in conformers]
    rel_e = [round(float(c["rel_energy_kcal"]), 3) for c in conformers]
    boltz_pct = [round(100.0 * float(c["boltzmann_weight"]), 2) for c in conformers]
    charts = [
        R.chart(
            "conf_energy",
            "Relative energy by conformer",
            [{"name": "ΔE (kcal/mol)", "x": labels, "y": rel_e}],
            "bar",
            "conformer",
            "ΔE (kcal/mol)",
            legend=False,
        ),
        R.chart(
            "conf_boltzmann",
            f"Boltzmann population at {temp_k:.1f} K",
            [{"name": "Population (%)", "x": labels, "y": boltz_pct}],
            "bar",
            "conformer",
            "population (%)",
            legend=False,
        ),
    ]

    viewer_frames = [
        R.frame(
            c["atoms"],
            None,
            label=f"#{int(c['rank'])} — {float(c['rel_energy_kcal']):.2f} kcal/mol ({100.0 * float(c['boltzmann_weight']):.1f}%)",
        )
        for c in conformers
    ]

    notes = list(warnings)
    if cancelled:
        notes.append("Stopped by you: results cover the conformers completed before cancellation.")
    if is_water and not any(k in w.lower() for w in notes for k in ("water", "solv", "obc2")):
        notes.append("Water mode applies analytical OBC2 + GK-Dipole aqueous single-point rescoring to gas-phase minima.")

    solv_tag = " in water (OBC2 + GK-Dipole rescoring)" if is_water else " in gas phase"
    if n_within == 1:
        headline = f"Found 1 unique conformer{solv_tag}; lowest energy {best_e:.5f} eV ({n_rot} rotatable bond{'s' if n_rot != 1 else ''})."
    else:
        headline = (
            f"Found {n_within} conformers within {win_kcal:.1f} kcal/mol{solv_tag} "
            f"(N_eff = {n_eff:.2f}, S_conf = {s_conf:.2f} cal/(mol·K)); #1 accounts for {best_pct:.1f}% at {temp_k:.1f} K."
        )

    summary = {
        "n_unique": n_unique,
        "n_within_window": n_within,
        "lowest_energy_eV": best_e,
        "lowest_energy_Ha": best_e / HARTREE_EV,
        "n_eff_conformers": n_eff,
        "conf_entropy_cal_mol_K": s_conf,
        "top_boltzmann_pct": best_pct,
        "solvent": res_solvent,
        "solvent_mode": res.get("solvent_mode", "water_rescore" if is_water else "gas"),
        "temperature_K": temp_k,
    }

    raw = {
        "lowest_energy_eV": best_e,
        "n_unique": n_unique,
        "n_within_window": n_within,
        "n_generated": n_gen,
        "n_rejected_topology": n_rej_topo,
        "n_rejected_stereo": n_rej_stereo,
        "n_rejected_failed": n_rej_fail,
        "n_rotatable_bonds": n_rot,
        "n_rings": n_rings,
        "n_stereocenters": n_stereo,
        "temperature_K": temp_k,
        "energy_window_kcal": win_kcal,
        "solvent": res_solvent,
        "solvent_mode": res.get("solvent_mode", "water_rescore" if is_water else "gas"),
        "conf_entropy_cal_mol_K": s_conf,
        "n_eff_conformers": n_eff,
        "converged_rounds": conv_rounds,
        "rounds_completed": rounds_done,
        "elapsed_s": elapsed_s,
        "warnings": warnings,
        "energies_eV": [float(c["energy_eV"]) for c in conformers],
        "rel_energies_kcal": [float(c["rel_energy_kcal"]) for c in conformers],
        "gas_energies_eV": [float(c["gas_energy_eV"]) for c in conformers],
        "gas_rel_energies_kcal": [float(c["gas_rel_energy_kcal"]) for c in conformers],
        "dg_solv_kcal": [None if c.get("dg_solv_kcal") is None else float(c["dg_solv_kcal"]) for c in conformers],
        "boltzmann_weights": [float(c["boltzmann_weight"]) for c in conformers],
        "rmsd_to_best_A": [float(c["rmsd_to_best_A"]) for c in conformers],
        "fmax_eV_A": [float(c["fmax_eV_A"]) for c in conformers],
        "converged": [bool(c.get("converged", True)) for c in conformers],
    }

    return {
        "headline": headline,
        "summary": summary,
        "tiles": tiles,
        "facts": facts,
        "tables": tables,
        "charts": charts,
        "viewer": R.viewer(viewer_frames, best_atoms, frame_selector="Conformer"),
        "files": files,
        "notes": notes,
        "cancelled": cancelled,
        "raw": raw,
    }
