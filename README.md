<img src="mena_app/static/icon.svg" alt="Mena-Lab" width="64" height="64">

# Mena-Lab

> I am a student, I used my personal resources (money and time) and ran multiple iterations to reach this level. I hope this is in some ways beneficial to the field and to the community. Keep an open minded and proactive approach testing this, open to feedbacks. Leave a star if you liked this

Mena-Lab runs fast machine-learned interatomic potentials for molecules, crystals, and surfaces on your own computer (Windows, macOS, Linux; CPU, NVIDIA GPU, or Apple Silicon). It includes a local web app, a command-line interface, and an ASE-compatible Python API.

**Paper:** [MENA-LAM on ChemRxiv](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013103/v1) (`10.26434/chemrxiv.15013103/v1`) — full architecture, training recipe, and benchmarks. If you work with proprietary or closed datasets, the model's training sample efficiency makes it straightforward to fine-tune or retrain for your own systems.

- **Fast.** 555,000 atoms/s on crystals and 464,000 atoms/s on molecules on a single RTX PRO 6000, in strict FP32. On an Apple M3 Max laptop it does 98,600 atoms/s. Fastest DynaMat MD run on Matbench Discovery: 43.6 minutes in 0.46 GB of GPU memory.
- **Accurate, light on memory, laptop-friendly.** Matbench Discovery CPS 0.897 (F1 0.909) on crystals and #1 on PLF547 protein–ligand interactions (0.297 kcal/mol vs. CCSD(T)) on molecules. A 32,768-atom silicon cell needs 0.35 GB of GPU memory, and 16,384-atom biomolecules run on a laptop GPU, so a laptop is enough for real systems.
- **You can see inside it.** Every energy splits into the model's physical terms (bonding network, Coulomb, polarization, dispersion, and with Mena-LAM-6 also Pauli overlap and spin exchange). The models also predict charges, dipoles, polarizabilities, HOMO–LUMO gaps, and maps of radical sites and steric strain, and the app says how far to trust each one.

You can relax geometries and unit cells, search low-energy 3D molecular conformers, run NVE/NVT/NPT molecular dynamics, compute vibrational frequencies with IR and Raman intensities, calculate crystal phonon bands and density of states, find NEB reaction barriers, and plug Mena into external optimizers such as ORCA (`! GOAT ExtOpt` / `! Opt ExtOpt`) via `mena extopt`. Before running a job, the app estimates runtime and memory so you know what fits on your machine.

It ships three compact checkpoints (26–35 MB) that download automatically on first use and are verified by SHA-256:
- **Mena-LAM-6 (`lam6-v1`)** — default for crystals and surfaces; multi-functional (PBE, PBE+U, r²SCAN, RPBE, PBE+D3). Its physics heads also give molecules a HOMO–LUMO gap and unpaired-electron and Pauli-repulsion maps; on crystals and surfaces it gives the energy decomposition and the Pauli map.
- **Mena-LAM-s (`lam5-v1`)** — default for molecules and biomolecules; predicts partial charges, dipole, polarizability, and IR/Raman spectra.
- **Mena-LAM-preview (`lam-400k`)** — earlier materials checkpoint kept for comparison.

Everything runs on standard PyTorch with GPU acceleration on Apple Silicon and NVIDIA GPUs, and falls back cleanly to CPU without requiring a local CUDA compiler. The [ChemRxiv paper](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013103/v1) describes the architecture and training.

![Mena-Lab local web UI: Caffeine vibrations and IR/Raman spectrum, followed by CsSnI3 perovskite phonon band structure](docs/demo.gif)

## Install & update

```bash
pip install https://github.com/iatecoding/mena-lab/archive/refs/heads/main.zip
```

To update an existing install to the latest release (keeps your downloaded model weights, history, and settings intact):

```bash
pip install --upgrade https://github.com/iatecoding/mena-lab/archive/refs/heads/main.zip
```

Requires Python 3.10 or newer. On an NVIDIA GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first.

On NVIDIA GPUs with a CUDA compiler, GPU neighbor-list construction is enabled automatically for fully periodic,
axis-aligned boxes with 1,024–100,000 atoms and each box length at least three times the search cutoff (including
the neighbor skin). Set `LAM4_CUDA_PERIODIC_NEIGHBORS=0` to use Vesin for these boxes.

For non-periodic systems in the same atom-count range, set `LAM4_CUDA_OPEN_NEIGHBORS=1` to use the GPU for
local and D3 neighbor lists. Both modes share one extension, built on first use and cached.
Unsupported geometries and failed GPU allocations fall back to Vesin.

## Quick start

Launch the local web interface:

```bash
mena webapp
```

Drop in a CIF, XYZ, or POSCAR file (or enter a SMILES string or pick a built-in example), choose a calculation, and run. Every completed job saves plots, an interactive 3D structure view, output files, and the CLI/Python/JSON recipe to reproduce it.

From the command line:

```bash
mena sp caffeine --explain                    # energy, forces, charges, dipole & electronic descriptors
mena relax structure.cif --fmax 0.01          # relax atomic positions and unit cell
mena relax structure.cif --lot matpes_r2scan  # run with a specific level of theory (r²SCAN)
mena conformers smiles:CCCC                   # 3D conformer search, relative energies & Boltzmann weights (alias: mena conf)
mena md water_box.extxyz --temperature 300 --steps 10000
mena vib aspirin.xyz                          # harmonic frequencies, IR and Raman spectra
mena phonons si --supercell 3                 # phonon band structure and DOS
mena neb reactant.xyz product.xyz --images 9  # reaction barrier
mena extopt setup                             # configure fast warm server for ORCA !ExtOpt / GOAT
mena <task> --help                            # list all options
```

Input structures can be a file path, `smiles:CCO`, or a built-in example name. Each run saves a `job.json` you can re-run later with `mena run job.json`.

From Python (as an [ASE](https://wiki.fysik.dtu.dk/ase/) calculator or one-line helper):

```python
from mena_app import calculator, conformers, singlepoint

res = singlepoint("caffeine", device="auto")           # uses lam5-v1 for molecules, lam6-v1 for crystals/surfaces
ens = conformers("smiles:CCCC", solvent="gas")         # ranked 3D conformers & Boltzmann populations
atoms.calc = calculator("lam6-v1", lot="matpes_r2scan")  # or lot="auto" / "mp_pbe" / "oc20_rpbe" / "omol_wb97mv"
```

## Speed

Mena-LAM moves messages along edges without storing per-edge tensors, so memory per atom stays small. Both models run in strict IEEE FP32, with no TF32 or BF16 shortcuts.

| What you run | Hardware | Time |
|---|---|---|
| DynaMat MD: 17 crystals × 80,000 NVT steps | 1× RTX PRO 6000 | **43.6 min**, 0.46 GB peak VRAM (fastest on Matbench Discovery; 4.8× faster than DPA-4.1-Air-OAM on the same GPU) |
| Relax all 256,963 WBM crystals (batched FIRE) | 1× RTX PRO 6000 | **4 min 38 s** (924 crystals/s) |
| 12,000 torsion-scan points (TorsionNet500) | Apple M3 Max laptop | **10.8 s** |
| Full Hessian and IR spectrum of a 212-atom peptide helix | Apple M3 Max laptop | **22 s** |
| Energy and forces of an 8,192-atom protein | Apple M3 Max laptop | 0.27 s (29,800 atoms/s) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img alt="Atoms per second on one GPU. Crystals: Mena-LAM-6 555k on RTX PRO 6000 and 98.6k on an M3 Max laptop, FACTO-S 430k, NequIP-OAM-L 55.2k, MACE-MPA-0 41.8k, ORB v3 15.5k. Molecules: Mena-LAM-s 464k, SO3LR-T-M 400k, UMA-S 1.2 Nitro 71.9k, DPA4-Air 8.4k, MACE-OMol 7.25k, ORB-v3 5.4k." src="docs/speed-light.svg" width="100%">
</picture>

Reference numbers are the ones each model's authors published, on their own hardware. The **Performance** tab in the web app measures speed and memory on your machine.

## See inside the model

Mena is built from physical terms, so it can tell you more than an energy. A single-point run (`mena sp structure.xyz --explain`, or **Energy & forces** in the web app) reports:

- **Energy decomposition:** the many-body bonding network, Coulomb interaction of the predicted charges, polarization, and D3 dispersion; Mena-LAM-6 adds Pauli (cloud-overlap) repulsion and spin exchange. You also get per-atom energies. These are the model's own terms, not a SAPT-style energy decomposition analysis. It appears in the web app and in `result.json`.
- **An Interpretation panel:** HOMO–LUMO gap, unpaired-electron character, partial charges, spin density, and Pauli repulsion. Each quantity says what it means, gives its caveat, and carries a trust label (*Reliable trend*, *Qualitative*, or *Use with care*). The per-atom quantities can colour the 3D structure.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/interpretation-dark.png">
  <img alt="Benzyl radical in the Mena-Lab web app, coloured by the model's unpaired-electron index: the CH2 carbon is darkest and the ortho and para ring carbons are highlighted while ipso and meta stay pale. Beside it, the energy decomposition bar chart; below, the Interpretation panel with the HOMO–LUMO gap (Reliable trend) and unpaired-electron character (Qualitative)." src="docs/interpretation-light.png" width="100%">
</picture>

*Benzyl radical with Mena-LAM-6: the unpaired-electron map puts the radical on the CH₂ carbon and on the ortho and para ring carbons, the textbook resonance pattern, with nothing on meta.*

The table shows what each output was checked against:

| Output | Checked against | Result | Trust |
|---|---|---|---|
| Molecular dipole | ωB97M-V/def2-TZVPD, 26 neutral molecules | r = 0.9997, MAE 0.009 e·Å | Quantitative |
| Dipole derivatives (Born charges), which set IR intensities | PBE0+MBD, 34,340 atoms (QVib) | r = 0.9993, MAE 0.0106 e (MACE-POLAR-1: 0.0131 e) | Quantitative |
| Which atoms carry each IR band | PBE0+MBD | median r = 0.9993 (fixed point charges: 0.650) | Quantitative |
| Polarizability | ωB97M-V finite field, 26 molecules; never trained on polarizability labels | α<sub>iso</sub> r = 0.996, about 1 Å³ too high | Reliable trend |
| Amide I band of peptides | condensed-phase experiment | helix − sheet shift +31 cm⁻¹ (experiment +20 to +25) | Reliable trend |
| HOMO–LUMO gap | conjugation series | ethylene 11.7 → octatetraene 8.2 eV; benzene 10.5 → tetracene 6.6 eV | Reliable trend (orbital gap, not optical) |
| Unpaired electrons | radical resonance patterns | benzyl and phenoxyl: ortho and para, not meta; allyl: both ends | Qualitative |
| Pauli repulsion | compressed lattices | rises 16× for Si and Cu at −15 % lattice constant | Qualitative (compare structures) |
| Partial charges | chemistry | correct signs and symmetry; smaller than Mulliken/NPA | Qualitative |

Mena-LAM-s (the molecular default) gives charges, spins, dipoles, polarizabilities, and IR/Raman intensities. Add `--model lam6-v1` to get the full Interpretation panel on a molecule. On crystals and surfaces, Mena-LAM-6 gives the energy decomposition and the Pauli map; its gap, unpaired-electron, charge, and exchange heads run on molecules only.

## Models

| Model | Default for | Highlights |
|---|---|---|
| **Mena-LAM-6 (`lam6-v1`)** | Crystals & surfaces | Matbench Discovery CPS `0.897`, F1 `0.909`, κ<sub>SRME</sub> `0.182` (0/103 imag), RMSD AUC `0.789`; fastest DynaMat MD (`43.6 min`, `0.46 GB` VRAM); X23 `2.28%` vol MAPE; energy decomposition and Pauli map (`--explain`), full Interpretation panel on molecules |
| **Mena-LAM-s (`lam5-v1`)** | Molecules | OMol25 held-out `1.64 kcal/mol` E, `0.34 kcal/mol/Å` F; PLF547 protein–ligand `0.297 kcal/mol` vs. CCSD(T); X23 molecular crystals `1.40 kcal/mol` (`2.67%` Vol MAPE) via 3D periodic SPME; TorsionNet500 `0.205 kcal/mol`; charges, dipole, polarizability, IR & Raman |
| **Mena-LAM-preview (`lam-400k`)** | Comparison | Earlier materials checkpoint; Matbench Discovery F1 `0.905`, CPS `0.849`, κ<sub>SRME</sub> `0.307`; DynaMat MD CMDS `0.787` |

You can change the default model per domain in **Settings** or from the CLI:

```bash
mena models default crystal lam5-v1   # "auto" restores the default (lam6-v1)
```

When registering custom checkpoints with `mena models add`, only load files you trust.

## Levels of theory

Each Mena-LAM checkpoint is trained across multiple DFT functionals and datasets, so a single model can reproduce different **levels of theory (LoT)** without switching weights.

By default (`lot="auto"`), Mena-Lab chooses the functional from your structure:
- **Molecules:** `omol_wb97mv` (ωB97M-V/def2-TZVPD)
- **Bulk crystals:** `mp_pbe` or `mp_pbeU` (Materials Project PBE with MP2020 `+U` rules)
- **Surfaces / slabs:** `oc20_rpbe` (RPBE for metal catalysis) or `PBE+U` for transition-metal oxide slabs

To pick another functional explicitly:
- **Web app:** click **Tune** in the bottom plan bar and select **Level of theory** (filtered automatically to functionals valid for your structure and model).
- **CLI:** pass `--lot <name>` (e.g. `--lot matpes_r2scan`, `--lot oc20_rpbe`, `--lot omc25_pbe`; short aliases like `r2scan`, `rpbe`, `omc25`, `spice` also work).
- **Python:** pass `lot="..."` to `calculator(...)` or `singlepoint(...)`.

| Domain | Level of theory (`--lot`) | Reference DFT / dataset | Models |
|---|---|---|---|
| **Bulk crystals** | `mp_pbe`, `mp_pbeU` | PBE / PBE+U (Materials Project, PBE\_52) | `lam6-v1`, `lam5-v1`, `lam-400k` |
| | `omat_pbe`, `omat_pbeU` | PBE / PBE+U (OMat24, PBE\_54) | `lam6-v1`, `lam-400k` |
| | `matpes_pbe`, `matpes_r2scan` | PBE / r²SCAN (MatPES, PBE\_64) | `lam6-v1`, `lam-400k` (`r2scan` also `lam5-v1`) |
| **Surfaces & catalysis** | `oc20_rpbe` | RPBE (OC20 catalysis) | `lam6-v1`, `lam5-v1` |
| | `oc22_pbeU` | PBE+U (OC22 oxide catalysis) | `lam5-v1` |
| **Molecular crystals & liquids** | `omc25_pbe` | PBE+D3 (OMC25) | `lam6-v1` |
| **Molecules & 3D periodic molecular boxes** | `omol_wb97mv` | ωB97M-V/def2-TZVPD (OMol25; 3D SPME under PBC) | `lam5-v1`, `lam6-v1`, `lam-400k` |
| | `spice_wb97md3` | ωB97M-D3(BJ)/def2-TZVPPD (SPICE 2; 3D SPME under PBC) | `lam6-v1` |

> [!NOTE]
> Total energies are referenced per model and level of theory, so only compare energies computed with the same model and `--lot`. Molecular levels of theory (`omol_wb97mv`, `spice_wb97md3`) support both isolated molecules and **3D periodic boxes** (molecular crystals, liquid water, solvated biomolecules) via 3D SPME electrostatics with automatic per-molecule fragmentation for neutral closed-shell systems; periodic boxes containing explicit counterions (e.g. Na⁺/Cl⁻) should pass per-molecule `frag_id` and `frag_charge` in Python (`atoms.arrays["frag_id"]`, `atoms.info["frag_charge"]`). Periodic crystal/surface functionals are for periodic structures only.

## Practical tips for SMILES and MD

- **Relax SMILES geometries first:** a SMILES string generates one quick 3D force-field conformer, not a DFT minimum. Run `mena relax` before comparing energies or dipoles, and enable **Relax first** (`--prerelax`) before MD from SMILES so steric strain does not heat up the trajectory.
- **MD time step and thermostat:** `1.0 fs` works well for relaxed organics around `300 K`; drop to `0.5 fs` above `500 K` or for stiff/strained structures; use `2.0 fs` only for heavy-atom systems without hydrogen. Default Langevin friction (`0.01 /fs`, τ = 100 fs) suits production NVT; raise to `0.05–0.1 /fs` during equilibration. Use NVE to verify energy conservation.
- **Charge and spin multiplicity:** formal charges and simple organic radicals (`[O-]`, `[NH4+]`, `[CH3]`) are inferred from SMILES, but set charge and spin multiplicity explicitly for diradicals (e.g. triplet O<sub>2</sub>), carbenes, or transition-metal complexes. Multi-fragment SMILES (`A.B`) run in vacuum without a confining box.
- **Model choice on molecules:** keep **Auto** (`lam5-v1`) for the lowest energy/force errors and IR/Raman spectra; pick `lam6-v1` in **Tune** if you want electronic descriptors (`--explain`: HOMO–LUMO gap, unpaired-electron index, steric overlap).

## Conformer search (`mena conformers`)

Mena-Lab includes a zero-dependency native conformer search engine (`mena conformers`, alias `mena conf`) that explores rotatable torsions and flexible ring puckers, relaxes candidate batches in parallel on GPU or CPU, enforces covalent topology and tetrahedral/E–Z stereochemistry, deduplicates minima by symmetry-aware heavy-atom RMSD, and computes Boltzmann weights and conformational entropy.

From the command line:

```bash
mena conformers smiles:CCCC                                        # gas-phase conformers of n-butane
mena conf "smiles:CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O" --solvent water # S-ibuprofen with aqueous OBC2+GK rescoring
mena conformers ligand.xyz --n-seeds 64 --energy-window 8.0        # wider search window
```

From Python:

```python
from mena_app import conformers

res = conformers("smiles:CC(=O)Oc1ccccc1C(=O)O", n_seeds=32, n_rounds=2, solvent="gas")
for c in res["conformers"][:5]:
    print(f"#{c['rank']}  dE = {c['rel_energy_kcal']:.2f} kcal/mol  pop = {100 * c['boltzmann_weight']:.1f}%")
```

In the **Web UI** (`mena webapp`), load any molecule or SMILES string, choose **Conformers**, and inspect the ranked conformer table, relative-energy and Boltzmann population charts, and interactive 3D conformer switcher (clicking any table row jumps the 3D viewer directly to that conformer).

Every run writes chemist-ready outputs into the job folder:
- `ensemble.xyz` — multi-frame extended XYZ sorted by rank with `rank`, `E_eV`, `E_Ha`, `dE_kcal`, `weight`, and `solvent` metadata on each frame (opens directly in ORCA, VMD, ChimeraX, Avogadro, and ASE).
- `best_conformer.xyz` — rank-1 global minimum structure.
- `conformers.csv` — ranked table of relative energies, total energies (eV and Eh), Boltzmann populations (%), RMSD to `#1`, `dG_solv`, residual `fmax`, and convergence status.
- `conformers.json` — machine-readable summary and coordinates.

> [!NOTE]
> **Scope & solvation caveats:** Gas-phase conformer relaxations use exact, conservative Mena energies and forces. `--solvent water` keeps gas-phase minima and adds analytical OBC2 + GK-Dipole aqueous single-point rescoring; this works well for neutral drug-like organics, whereas vacuum relaxation can over-fold zwitterions or flexible peptides. Conformer search is validated primarily for organic, drug-like, and biomolecular systems; inspect warnings carefully on transition-metal complexes or disconnected multi-fragment inputs.

## External optimizer bridge (`mena extopt`)

`mena extopt` connects Mena models to external quantum-chemistry drivers that use the plain-text `!ExtOpt` file protocol (`*.extinp.tmp` + `*.xyz` → `*.engrad`), such as ORCA `! GOAT ExtOpt` and `! Opt ExtOpt`. It keeps the Mena model warm in memory with dynamic micro-batching for parallel (`PALn`) walkers and automatically compiles a tiny C client when `cc`/`clang`/`gcc` is available (falling back cleanly to a zero-dependency Python stdlib shim otherwise).

```bash
# 1. Build/locate the fast client and print a copy-paste ORCA %method ProgExt snippet
mena extopt setup --model lam5-v1

# 2. Option A — run a persistent warm server in one terminal, then launch ORCA normally
mena extopt serve --model lam5-v1

# 3. Option B — one-shot wrapper: starts a private warm server, runs ORCA, and cleans up on exit
mena extopt run job.inp --model lam5-v1
```

In v1, `mena extopt` evaluates gas-phase conservative energies and analytical gradients (`E_Ha` and `grad_Ha_Bohr`). It is best suited for organic, drug-like, and biomolecular optimizations and conformer searches; exercise care on transition metals or bond-breaking reactions.

> [!NOTE]
> Mena-Lab is an independent project and is not affiliated with or endorsed by FAccTs GmbH or the ORCA developers; users must install ORCA separately under its own license.

## Full benchmarks

- **Matbench Discovery (Mena-LAM-6):** CPS 0.897 (F1 0.909, κ<sub>SRME</sub> 0.182 with 0/103 imaginary modes, RMSD AUC 0.789), trained in 48.5 single-GPU hours (about 20 h of it on materials). DynaMat MD ran in 43.6 min, 4.8× faster than DPA-4.1-Air-OAM on the same RTX PRO 6000 and 4.1× faster than MACE-SOYO-OAM (timed on an H200 NVL), and 57–196× faster than the top-10 models.
- **Molecules (Mena-LAM-s):** PLF547 0.297 kcal/mol vs. CCSD(T), first among published models on the ML-PEG leaderboard. The chart below adds speed and memory on an M3 Max laptop up to 16,384 atoms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/materials-dark.svg">
  <img alt="Mena-LAM-6 on crystals and surfaces: Matbench Discovery CPS 0.897 from 48.5 training GPU-hours, alongside published models and their training GPU-hours; DynaMat MD wall time 43.6 min and 0.46 GB peak VRAM, the fastest of the models that report memory" src="docs/materials-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/molecules-dark.svg">
  <img alt="Mena-LAM-s on molecules: protein–ligand interaction error 0.297 kcal/mol on PLF547 vs. CCSD(T); laptop GPU scaling up to 16,384 atoms on an Apple M3 Max" src="docs/molecules-light.svg" width="100%">
</picture>

The **Performance** tab in the web app has the full benchmark suite, including CPS vs. training compute, dense diamond scaling, and live speed and memory tests on your own hardware. Method details are in the [ChemRxiv paper](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013103/v1).

## License

Code: [Apache-2.0](LICENSE). Model weights: [CC BY 4.0](LICENSE-WEIGHTS). Third-party material and training data: [NOTICE](NOTICE).

## Citation

If you use Mena-LAM, Mena-Lab, or build upon its architecture in your work, please cite the [ChemRxiv preprint](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013103/v1) (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{viola2026menalam,
  title   = {MENA-LAM: Minimal Edge Node Centric Architecture for Fast, Compact, Multi-LoT Atomistic Models},
  author  = {Viola, Francesco},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15013103/v1},
  url     = {https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013103/v1}
}
```
