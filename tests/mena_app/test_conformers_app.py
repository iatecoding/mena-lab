"""Unit and integration tests for Mena-Lab conformers UX, CLI/Python/Web integration, and extopt CLI wiring."""

from __future__ import annotations

import ast
import csv
import io
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read as ase_read

from mena_app import (
    catalog,
    cli,
    export,
    planner,
    python_api,
    routing,
    runtime,
    server,
    structures,
    tasks,
    validation,
)
from mena_app.tasks import conformers as conf_task

REPO_ROOT = Path(__file__).resolve().parents[2]

LAM5_M = {
    "id": "lam5-v1",
    "title": "Mena-LAM-s",
    "backend": "lam4",
    "domains": ["molecule", "crystal", "slab"],
    "rank": {"molecule": 0, "crystal": 2, "slab": 2},
    "lots": ["omol_wb97mv", "mp_pbe", "oc20_rpbe"],
    "dtypes": ["float32", "float64"],
    "low_memory": True,
    "path": str(Path(__file__).resolve()),
    "available": True,
    "downloadable": False,
}

CAL = {
    "source": "test",
    "points": [
        {"backend": "lam4", "domain": "molecule", "device": dev, "x": x, "cold_ms": c, "warm_ms": w, "peak_gb": g}
        for dev, c, k in (("cpu", 30.0, 1.0), ("mps", 400.0, 0.15))
        for x, w, g in ((100, 12.0 * k, 0.35), (5000, 90.0 * k, 0.9), (100_000, 600.0 * k, 4.5))
    ],
}


def _fake_ctx(tmp_path: Path, spec: dict, out_buf: io.StringIO | None = None, *, low_memory: bool = False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return runtime.Context(
        {
            "spec": spec,
            "decision": {
                "device": "cpu",
                "dtype": "float32",
                "precision": "auto",
                "lot": "omol_wb97mv",
                "skin": 0.0,
                "low_memory": low_memory,
                "compile": False,
            },
            "model": {"id": "lam5-v1", "title": "Mena-LAM-s", "backend": "lam4"},
            "workdir": str(tmp_path),
        },
        out_buf or io.StringIO(),
    )


def _mock_conformer_result(base_atoms: Atoms, *, solvent: str = "gas", cancelled: bool = False, warnings: list[str] | None = None) -> dict:
    a1 = base_atoms.copy()
    a2 = base_atoms.copy()
    a2.positions[0, 0] += 0.35
    e1 = -200.500000
    e2 = -200.460000  # ~0.922 kcal/mol higher
    de2 = (e2 - e1) * 23.06054783061903
    w1, w2 = 0.8256, 0.1744
    dg1 = -3.45 if solvent == "water" else None
    dg2 = -2.90 if solvent == "water" else None
    a1.info.update(energy_eV=e1, rel_energy_kcal=0.0, boltzmann_weight=w1, rank=1)
    a2.info.update(energy_eV=e2, rel_energy_kcal=de2, boltzmann_weight=w2, rank=2)
    return {
        "conformers": [
            {
                "rank": 1,
                "atoms": a1,
                "energy_eV": e1,
                "rel_energy_kcal": 0.0,
                "gas_energy_eV": e1 + (0.15 if solvent == "water" else 0.0),
                "gas_rel_energy_kcal": 0.0,
                "dg_solv_kcal": dg1,
                "boltzmann_weight": w1,
                "rmsd_to_best_A": 0.0,
                "fmax_eV_A": 0.008,
                "converged": True,
                "origin_round": 0,
            },
            {
                "rank": 2,
                "atoms": a2,
                "energy_eV": e2,
                "rel_energy_kcal": de2,
                "gas_energy_eV": e2 + (0.125 if solvent == "water" else 0.0),
                "gas_rel_energy_kcal": 0.41,
                "dg_solv_kcal": dg2,
                "boltzmann_weight": w2,
                "rmsd_to_best_A": 0.842,
                "fmax_eV_A": 0.012,
                "converged": True,
                "origin_round": 1,
            },
        ],
        "n_unique": 3,
        "n_within_window": 2,
        "n_generated": 32,
        "n_rejected_topology": 1,
        "n_rejected_stereo": 0,
        "n_rejected_failed": 0,
        "n_rotatable_bonds": 2,
        "n_rings": 0,
        "n_stereocenters": 0,
        "temperature_K": 298.15,
        "energy_window_kcal": 6.0,
        "solvent": solvent,
        "solvent_mode": "water_rescore" if solvent == "water" else "gas",
        "conf_entropy_cal_mol_K": 0.92,
        "n_eff_conformers": 1.59,
        "converged_rounds": True,
        "rounds_completed": 2,
        "cancelled": cancelled,
        "elapsed_s": 1.25,
        "warnings": list(warnings or []),
    }


def test_conformers_catalog_validation_and_task_loader():
    t = catalog.task("conformers")
    assert t is not None
    assert t["title"] == "Conformers"
    assert t["domains"] == ["molecule"]
    pnames = {p["name"] for p in t["params"]}
    assert {
        "n_seeds",
        "n_rounds",
        "energy_window",
        "temperature",
        "solvent",
        "rmsd_threshold",
        "fmax",
        "max_steps",
        "max_conformers",
        "preserve_stereo",
        "seed",
    } <= pnames

    sp = validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}})
    assert sp["params"]["n_seeds"] == 32
    assert sp["params"]["n_rounds"] == 2
    assert sp["params"]["energy_window"] == 6.0
    assert sp["params"]["temperature"] == 298.15
    assert sp["params"]["solvent"] == "gas"
    assert sp["params"]["rmsd_threshold"] == 0.25
    assert sp["params"]["fmax"] == 0.03
    assert sp["params"]["max_steps"] == 200
    assert sp["params"]["max_conformers"] == 50
    assert sp["params"]["preserve_stereo"] is True
    assert sp["params"]["seed"] == 0

    with pytest.raises(validation.ValidationError):
        validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"solvent": "dmso"}})
    with pytest.raises(validation.ValidationError):
        validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"n_seeds": 2}})

    assert "conformers" in tasks.TASKS
    assert tasks.load("conformers") is conf_task


def test_conformers_planner_and_batched_routing(monkeypatch):
    monkeypatch.setattr("mena_app.models.choose", lambda req, dom: LAM5_M)
    monkeypatch.setattr("mena_app.machine.snapshot", lambda: {"devices": ["cpu", "mps"], "available_gb": 32.0, "device_free_gb": {}})
    monkeypatch.setattr("mena_app.costmodel.load", lambda: CAL)

    # Crystal rejected cleanly
    sp_si = validation.validate({"task": "conformers", "structure": {"format": "builtin", "text": "si"}})
    with pytest.raises(planner.PlanError, match="molecule"):
        planner.plan(sp_si)

    # Single atom rejected cleanly
    sp_he = validation.validate({"task": "conformers", "structure": {"format": "xyz", "text": "1\nHe\nHe 0 0 0\n"}})
    with pytest.raises(planner.PlanError, match="at least two atoms"):
        planner.plan(sp_he)

    # Flexible molecule plans cleanly with batched routing and eager compile
    sp_but = validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"n_seeds": 32, "n_rounds": 2}})
    pl = planner.plan(sp_but)
    dec = pl["decision"]
    an = pl["analysis"]
    assert dec["atoms"] == an["n_atoms"] * 32
    assert dec["edges"] == an["edges"] * 32
    assert dec["calls"] == 2 * 1 * 65
    assert dec["device"] == "mps"
    assert dec["compile"] is False
    assert "batch" in dec["reasons"]["size"].lower()
    assert pl["notes"] == []

    # Water solvent adds an honest upfront plan note and accounts for rescore pass
    sp_wat = validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"n_seeds": 16, "n_rounds": 2, "solvent": "water"}})
    pl_wat = planner.plan(sp_wat)
    assert pl_wat["decision"]["calls"] == 2 * 1 * 65 + 1
    assert any("OBC2" in n for n in pl_wat["notes"])


def test_conformers_cli_alias_export_and_python_ast(tmp_path: Path):
    sp = validation.validate(
        {
            "task": "conformers",
            "structure": {"format": "smiles", "text": "CCCC"},
            "params": {"n_seeds": 16, "n_rounds": 3, "solvent": "water", "preserve_stereo": False, "energy_window": 8.0},
        }
    )
    cli_line = export.to_cli(sp)
    assert cli_line.startswith("mena conformers smiles:CCCC")
    assert "--n-seeds 16" in cli_line
    assert "--solvent water" in cli_line
    assert "--no-preserve-stereo" in cli_line

    # Round-trip through parser (both `conformers` and `conf` alias)
    ns = cli.build_parser().parse_args(cli_line.split()[1:])
    got = cli.spec_from_args("conformers", ns)
    assert got["params"] == sp["params"]

    ns_alias = cli.build_parser().parse_args(["conf", "smiles:CCCC", "--n-seeds", "16", "--solvent", "water"])
    assert cli.ALIASES[ns_alias.cmd] == "conformers"
    got_alias = cli.spec_from_args("conformers", ns_alias)
    assert got_alias["params"]["n_seeds"] == 16 and got_alias["params"]["solvent"] == "water"

    # JSON job replay with alias `task: "conf"`
    job = tmp_path / "job.json"
    cfg_data = json.loads(export.to_json(sp))
    cfg_data["task"] = "conf"
    job.write_text(json.dumps(cfg_data), encoding="utf-8")
    loaded = cli._load_config(str(job))
    resolved = cli.ALIASES.get(loaded["task"], loaded["task"])
    flat = cli._flat_config(loaded, resolved, str(job))
    ns_run = cli.build_parser().parse_args(["run", str(job)])
    assert cli.spec_from_args(resolved, ns_run, flat)["params"] == sp["params"]

    # Python script export is valid Python AST referencing `search_conformers`
    an = structures.analyze(structures.load(sp["structure"]))
    dec = routing.route(sp, an, ["cpu", "mps"], 32.0, CAL, LAM5_M)
    py_code = export.to_python(sp, {"analysis": an, "model": LAM5_M, "decision": dec}, "0.2.0")
    ast.parse(py_code)
    assert "from lam4.calc.conformers import search_conformers" in py_code
    assert "solvent='water'" in py_code
    assert "preserve_stereo=False" in py_code
    assert "ensemble.xyz" in py_code


def test_conformers_task_run_gas_water_cancel_and_files(tmp_path: Path):
    butane = structures.load("smiles:CCCC")
    seen_kwargs: list[dict] = []

    def fake_search(calc, atoms, **kw):
        seen_kwargs.append(dict(kw))
        cb = kw.get("progress_cb")
        if cb:
            cb({"stage": "relaxing", "round": 1, "done": 16, "total": 32, "n_unique": 2, "best_atoms": atoms})
        return _mock_conformer_result(atoms, solvent=kw["solvent"], warnings=["test warning: flexible tail"])

    # 1. Gas-phase run + files + ASE readable ensemble.xyz
    spec_gas = validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"n_seeds": 16, "n_rounds": 2}})
    out_buf = io.StringIO()
    ctx = _fake_ctx(tmp_path / "gas", spec_gas, out_buf)
    with mock.patch("mena_app.tasks.conformers.setup", return_value=butane.copy()), \
         mock.patch("mena_app.tasks.conformers._search_conformers", side_effect=fake_search):
        rep = conf_task.run(ctx)

    assert seen_kwargs[-1]["n_seeds"] == 16
    assert seen_kwargs[-1]["batch_size"] == 16
    assert seen_kwargs[-1]["solvent"] == "gas"
    assert rep["cancelled"] is False
    assert rep["summary"]["n_within_window"] == 2
    assert "test warning: flexible tail" in rep["notes"]
    assert len(rep["charts"]) == 2
    assert rep["viewer"]["frame_selector"] == "Conformer"
    assert len(rep["viewer"]["frames"]) == 2
    assert "#1 — 0.00 kcal/mol (82.6%)" == rep["viewer"]["frames"][0]["label"]
    assert {f["name"] for f in rep["files"]} == {"ensemble.xyz", "best_conformer.xyz", "conformers.csv", "conformers.json"}

    # Progress & live frame events emitted cleanly
    events = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert any(e.get("ev") == "progress" and e.get("done") == 16 and e.get("total") == 32 for e in events)
    assert any(e.get("ev") == "frame" for e in events)

    # Verify ensemble.xyz readable by ASE with rank/energy/weight/solvent metadata
    frames = ase_read(tmp_path / "gas" / "ensemble.xyz", index=":")
    assert len(frames) == 2
    assert int(frames[0].info["rank"]) == 1
    assert float(frames[0].info["E_eV"]) == pytest.approx(-200.5, abs=1e-5)
    assert float(frames[0].info["E_Ha"]) == pytest.approx(-200.5 / conf_task.HARTREE_EV, abs=1e-9)
    assert float(frames[0].info["dE_kcal"]) == pytest.approx(0.0, abs=1e-3)
    assert float(frames[0].info["weight"]) == pytest.approx(0.8256, abs=1e-4)
    assert frames[0].info["solvent"] == "gas"

    best_at = ase_read(tmp_path / "gas" / "best_conformer.xyz")
    assert len(best_at) == len(butane) and int(best_at.info["rank"]) == 1

    # Verify conformers.csv exact header and rows
    with open(tmp_path / "gas" / "conformers.csv", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == [
        "Rank",
        "RelEnergy_kcal_mol",
        "Energy_eV",
        "Energy_Ha",
        "Boltzmann_pct",
        "RMSD_to_best_A",
        "dG_solv_kcal_mol",
        "fmax_eV_A",
        "Converged",
    ]
    assert len(rows) == 3 and rows[1][0] == "1" and rows[1][6] == "" and rows[1][8] == "true"

    # Verify conformers.json
    cjson = json.loads((tmp_path / "gas" / "conformers.json").read_text(encoding="utf-8"))
    assert cjson["n_within_window"] == 2 and len(cjson["conformers"]) == 2
    assert cjson["conformers"][0]["energy_Ha"] == pytest.approx(-200.5 / conf_task.HARTREE_EV)

    # 2. Water-rescore run includes ΔG_solv column and metadata
    spec_wat = validation.validate({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"solvent": "water"}})
    ctx_w = _fake_ctx(tmp_path / "water", spec_wat, low_memory=True)
    with mock.patch("mena_app.tasks.conformers.setup", return_value=butane.copy()), \
         mock.patch("mena_app.tasks.conformers._search_conformers", side_effect=fake_search):
        rep_w = conf_task.run(ctx_w)
    assert seen_kwargs[-1]["batch_size"] == 16  # capped to 16 under low_memory
    assert "ΔG_solv (kcal/mol)" in rep_w["tables"][0]["columns"]
    assert any("OBC2" in n for n in rep_w["notes"])
    w_frames = ase_read(tmp_path / "water" / "ensemble.xyz", index=":")
    assert float(w_frames[0].info["dG_solv_kcal"]) == pytest.approx(-3.45, abs=1e-3)
    with open(tmp_path / "water" / "conformers.csv", encoding="utf-8") as fh:
        w_rows = list(csv.reader(fh))
    assert w_rows[1][6] == "-3.4500"

    # 3. Cancelled before any conformer completed returns graceful partial cancelled report
    empty_cancelled = {**_mock_conformer_result(butane), "conformers": [], "n_unique": 0, "n_within_window": 0, "cancelled": True}
    with mock.patch("mena_app.tasks.conformers.setup", return_value=butane.copy()), \
         mock.patch("mena_app.tasks.conformers._search_conformers", return_value=empty_cancelled):
        rep_c = conf_task.run(_fake_ctx(tmp_path / "cancelled", spec_gas))
    assert rep_c["cancelled"] is True and rep_c["files"] == []

    # 4. Zero conformers without cancellation raises UserError
    empty_failed = {**empty_cancelled, "cancelled": False, "warnings": ["all broke bonds"]}
    with mock.patch("mena_app.tasks.conformers.setup", return_value=butane.copy()), \
         mock.patch("mena_app.tasks.conformers._search_conformers", return_value=empty_failed):
        with pytest.raises(runtime.UserError, match="No valid conformers"):
            conf_task.run(_fake_ctx(tmp_path / "failed", spec_gas))


def test_python_api_conformers_and_lazy_import(monkeypatch):
    # 1. Fresh subprocess check: importing mena_app never imports torch/lam4, and CLI parser never imports torch
    probe = (
        "import sys, mena_app; "
        "from mena_app import python_api; "
        "assert hasattr(mena_app, 'conformers'); "
        "assert 'torch' not in sys.modules and 'lam4' not in sys.modules; "
        "from mena_app import cli; "
        "cli.build_parser(); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr

    # 2. Mock lam4.calc.conformers module + calculator entry
    calls: list[dict] = []

    def fake_search(calc, atoms, **kw):
        calls.append({"calc": calc, "n_atoms": len(atoms), "charge": atoms.info.get("charge"), "spin": atoms.info.get("spin"), **kw})
        return _mock_conformer_result(atoms, solvent=kw["solvent"])

    fake_mod = types.ModuleType("lam4.calc.conformers")
    fake_mod.search_conformers = fake_search  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lam4.calc.conformers", fake_mod)
    monkeypatch.setattr("mena_app.models.all_models", lambda: [LAM5_M])
    monkeypatch.setattr("mena_app.backends.build", lambda entry, dec: object())

    import mena_app

    res = mena_app.conformers("smiles:CCCC", device="cpu", n_seeds=12, energy_window=5.5, temperature=310.0, solvent="water")
    assert res["model"] == "lam5-v1"
    assert calls[-1]["n_seeds"] == 12
    assert calls[-1]["energy_window_kcal"] == 5.5
    assert calls[-1]["temperature_K"] == 310.0
    assert calls[-1]["solvent"] == "water"
    assert calls[-1]["charge"] == 0 and calls[-1]["spin"] == 1

    # Rejects periodic crystal, single atom, and unknown kwargs
    with pytest.raises(ValueError, match="isolated molecule"):
        python_api.conformers(bulk("Si", "diamond", a=5.43), device="cpu")
    with pytest.raises(ValueError, match="at least two atoms"):
        python_api.conformers(Atoms("He", positions=[[0, 0, 0]]), device="cpu")
    with pytest.raises(TypeError, match="Unexpected conformers keyword"):
        python_api.conformers("smiles:CCCC", device="cpu", bogus_flag=True)


def test_cli_extopt_dispatch_with_mock_module(monkeypatch):
    import mena_app

    dispatched: list[object] = []
    fake_extopt = types.ModuleType("mena_app.extopt")

    def add_extopt_subparser(subparsers):
        ep = subparsers.add_parser("extopt", help="external optimizer bridge")
        esub = ep.add_subparsers(dest="extcmd")
        s = esub.add_parser("setup")
        s.add_argument("--model", default="auto")
        return ep

    def run_extopt_cli(ns):
        dispatched.append((ns.cmd, ns.extcmd, ns.model))
        return 0

    fake_extopt.add_extopt_subparser = add_extopt_subparser  # type: ignore[attr-defined]
    fake_extopt.run_extopt_cli = run_extopt_cli  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mena_app.extopt", fake_extopt)
    monkeypatch.setattr(mena_app, "extopt", fake_extopt, raising=False)

    rc = cli.main(["extopt", "setup", "--model", "lam5-v1"])
    assert rc == 0
    assert dispatched == [("extopt", "setup", "lam5-v1")]


def test_webapp_plan_and_static_js_conformer_support(monkeypatch):
    monkeypatch.setattr("mena_app.models.choose", lambda req, dom: LAM5_M)
    monkeypatch.setattr("mena_app.machine.snapshot", lambda: {"devices": ["cpu", "mps"], "available_gb": 32.0, "device_free_gb": {}})
    monkeypatch.setattr("mena_app.costmodel.load", lambda: CAL)

    # Server App.plan works cleanly for conformers
    app = server.App("127.0.0.1", 8765, None)
    spec, pl = app.plan({"task": "conformers", "structure": {"format": "smiles", "text": "CCCC"}, "params": {"n_seeds": 16}})
    assert spec["task"] == "conformers" and pl["decision"]["atoms"] == pl["analysis"]["n_atoms"] * 16
    assert any(t["id"] == "conformers" for t in catalog.catalog()["tasks"])

    # Static JS references & syntax validation
    tasks_js = (REPO_ROOT / "mena_app" / "static" / "js" / "tasks.js").read_text(encoding="utf-8")
    viewer_js = (REPO_ROOT / "mena_app" / "static" / "js" / "viewer.js").read_text(encoding="utf-8")
    report_js = (REPO_ROOT / "mena_app" / "static" / "js" / "report.js").read_text(encoding="utf-8")
    assert "conformers: 'Conformers'" in tasks_js
    assert "setFrame(" in viewer_js and "frame_selector" in viewer_js
    assert "setFrame" in report_js and "frame_selector" in report_js

    node = shutil.which("node")
    if node:
        for fname in ("tasks.js", "viewer.js", "report.js"):
            res = subprocess.run([node, "--check", str(REPO_ROOT / "mena_app" / "static" / "js" / fname)], capture_output=True, text=True, timeout=15)
            assert res.returncode == 0, f"JS syntax error in {fname}: {res.stderr}"
