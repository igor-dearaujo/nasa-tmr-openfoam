# VERIF/2DZP: 2D Zero Pressure Gradient Flat Plate (OpenFOAM)

This repository implements and automates the **NASA Langley Turbulence Modeling Resource (TMR) 2D Zero Pressure Gradient Flat Plate Verification Case (`VERIF/2DZP`)** in OpenFOAM (v2412).

The focus is **code and model verification**—checking that turbulence models (`Spalart-Allmaras`, `kOmegaSST`, etc.) converge toward NASA TMR reference solutions (CFL3D / FUN3D) as the mesh is refined, using **Law-of-the-Wall theory** as a physical check.

---

## 1. Flow Conditions & Domain

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Freestream Mach Number ($M_\infty$) | $0.2$ | Low subsonic ($U_\infty \approx 69.44\text{ m/s}$) |
| Unit Reynolds Number ($Re_L$) | $5.0 \times 10^6$ | Based on unit length $L = 1$ |
| Flat Plate Length | $2.0$ units | Solid wall spans $0 \le x \le 2.0$ ($Re_{x=2} = 10^7$) |
| Reference Temperature ($T_{\text{ref}}$) | $300\text{ K}$ ($540^\circ\text{R}$) | Used in compressible references |
| Profile Extraction Station | $x = 0.97$ | Near mid-plate |

> **Solver Note:** Because $M_\infty = 0.2$ is nearly incompressible, the framework supports both `simpleFoam` and `rhoSimpleFoam`—the active solver is automatically read from each base case's `system/controlDict`.

<p align="center">
  <img src="resources/images/plateBCpic.jpg" alt="Flat Plate Boundary Conditions" width="680">
</p>

| Boundary | Location | OpenFOAM Setup |
| :--- | :--- | :--- |
| **`inlet`** | $x = -0.3333$ | `fixedValue` for $U$ & turbulence fields; `zeroGradient` for $p$ |
| **`symmetry`** | $-0.3333 \le x < 0$ (bottom) | `symmetryPlane` |
| **`plate`** | $0 \le x \le 2.0$ (bottom) | `noSlip` for $U$; low-$Re$ wall BCs for turbulence fields |
| **`outlet`** | $x = 2.0$ | `zeroGradient` for $U$ & turbulence; fixed reference pressure |
| **`top`** | Wall-normal farfield ($1.0$ unit) | `zeroGradient` / `inletOutlet` for $U$; fixed reference pressure |
| **`defaultFaces`** | Spanwise planes (1 cell wide) | `empty` |

---

## 2. Parametric Mesh Generation (`blockMeshDict`)

Instead of converting and caching external Plot3D/CGNS files, every base case generates its mesh on the fly using a **parametric OpenFOAM v2412 `system/blockMeshDict`** powered by `#eval` and `#codeStream`.

Only two top-level parameters need to be changed:
- **`nasaLevel` (1 to 5):** Automatically scales cell counts in both blocks to match the 5 nested NASA TMR 2DZP grid levels.
- **`targetYPlus`:** Estimates local $C_f(x_{\text{ref}})$ via the Schlichting flat-plate correlation, computes the required first-cell height $\Delta z_1 = 2\,y^+\nu/u_\tau$, and solves the geometric progression via bisection to set the exact wall-normal `simpleGrading`.

| `nasaLevel` | NASA TMR Grid (Nodes) | Cells `(Upstream + Plate) × Normal` | Total Cells |
| :---: | :---: | :---: | :---: |
| `1` | `35 × 25` | `(6 + 28) × 24` | `816` |
| `2` | `69 × 49` | `(12 + 56) × 48` | `3,264` |
| `3` | `137 × 97` | `(24 + 112) × 96` | `13,056` |
| `4` | `273 × 193` | `(48 + 224) × 192` | `52,224` |
| `5` | `545 × 385` | `(96 + 448) × 384` | `208,896` |

*(Coordinate convention in OpenFOAM: streamwise $X \in [-0.3333,\, 2.0]$, wall-normal $Z \in [0,\, 1.0]$, and 2D `empty` spanwise depth $Y \in [-1.0,\, 0.0]$.)*

### Practical $y^+$ Guideline (SA vs. $\omega$-Based Models)

NASA TMR sensitivity studies show that while **Spalart-Allmaras (`SA`)** is largely insensitive to small variations in first-cell $y^+$, **$\omega$-based models (`kOmegaSST`)** have steep near-wall $\omega \propto 1/y^2$ gradients—running at average $y^+ \approx 0.8$ can underpredict $C_D$ by $2\text{--}3\%$ compared to $y^+ \approx 0.1$.

<p align="center">
  <img src="resources/images/cd_ypluseffect.jpg" alt="Cd vs min y+ zoomed" width="48%">
  <img src="resources/images/cf_ypluseffect.jpg" alt="Cf vs min y+ zoomed" width="48%">
</p>
<p align="center"><em>Sensitivity of integrated drag C<sub>D</sub> (left) and local C<sub>f</sub> at x = 1.5 (right) to average minimum y<sup>+</sup> (NASA TMR).</em></p>

- Set `targetYPlus` to **`0.3`** to keep $y^+_{\max} < 1$ across the entire plate (including the leading edge).
- Set `targetYPlus` to **`0.05–0.1`** for tight `kOmegaSST` verification against NASA TMR.

---

## 3. Python Automation Framework

Parametric grid studies and $y^+$ sweeps are driven by a lightweight Python pipeline under `src/`.

### Project Structure

```text
.
├── baseCases/              # Clean OpenFOAM templates (e.g., SA/, kOmegaSST/)
│   └── <model>/
│       ├── 0/
│       ├── constant/
│       └── system/         # Includes parametric blockMeshDict & postProcess dicts
├── resources/
│   ├── images/             # Documentation figures
│   └── nasa_ref/           # NASA TMR reference .dat files for plot overlays
├── studies/
│   └── <study_name>/
│       ├── study_config.csv
│       ├── runs/           # Auto-generated OpenFOAM case folders
│       ├── plots/          # Study comparison plots
│       └── summary.csv     # Aggregated metrics (Cd, y+, Cf, cell counts)
└── src/
    ├── main.py             # CLI entry point
    ├── case_workflow.py    # Case setup, blockMesh, mapFields, solver execution
    ├── post_processor.py   # OpenFOAM output & checkMesh parsing to CSV/DataFrames
    ├── plotter.py          # Study & QoI plotting with NASA TMR reference overlays
    └── of_runner.py        # Subprocess wrapper for OpenFOAM commands & logging
```

### Main Classes & Modules

| Module | Class / Entry Point | Responsibility |
| :--- | :--- | :--- |
| `src/case_workflow.py` | `RunConfig` | Validated dataclass representing one row of `study_config.csv`. |
| `src/case_workflow.py` | `CaseWorkflow` | Clones the base case, updates `nasaLevel`/`targetYPlus` in `blockMeshDict`, runs `blockMesh` + `checkMesh`, optionally initializes fields from a coarser run via `mapFields`, runs the solver (serial or parallel via `decomposePar`/`reconstructPar` and optional `pyFoamPlotRunner.py`), executes OpenFOAM `postProcess` functions, and writes `run_metadata.json`. |
| `src/post_processor.py` | `PostProcessor` | Reads `log.checkMesh`, `postProcessing/sampleDict`, `postProcessing/sampleWall`, and `forceCoeffs1` for each run; exports per-run `profiles.csv` / `wall.csv` and a study-wide `summary.csv`. |
| `src/plotter.py` | `StudyPlotter` | Generates study comparison plots ($C_f(x)$, boundary-layer profiles at $x = 0.97$, grid convergence) overlaid with NASA TMR `.dat` references, plus per-run $C_D$ convergence histories. |
| `src/of_runner.py` | `run_of_command` | Runs OpenFOAM utilities inside each case directory and captures standardized `log.<cmd>` files. |

### Configuring a Study (`study_config.csv`)

Create a `study_config.csv` inside `studies/<study_name>/`:

```csv
run_name,base_case,nasa_level,target_yplus,init_from,n_procs,enabled,label
SA_L2,SA,2,0.3,,4,true,SA L2 (69x49)
SA_L3,SA,3,0.3,SA_L2,4,true,SA L3 (137x97)
SA_L4,SA,4,0.3,SA_L3,4,true,SA L4 (273x193)
SA_L5,SA,5,0.3,SA_L4,4,true,SA L5 (545x385)
```

| Column | Required | Description |
| :--- | :---: | :--- |
| `run_name` | Yes | Unique folder name created under `runs/`. |
| `base_case` | Yes | Template directory name inside `baseCases/`. |
| `nasa_level` | Yes | Grid level (`1`–`5`) written to `blockMeshDict`. |
| `target_yplus` | No | Target $y^+$ written to `blockMeshDict` (uses file default if blank). |
| `init_from` | No | Previous `run_name` (or case path) used to initialize `0/` via `mapFields -sourceTime latestTime -consistent` (automatically removes stale `0/phi`). |
| `n_procs` | No | Number of MPI ranks (default `1`). Automatically configures `decomposeParDict`. |
| `enabled` | No | `true`/`false` toggle to include or skip the run (default `true`). |
| `label` | No | Legend label used in plots (defaults to `run_name`). |

### Usage

Make sure your OpenFOAM v2412 environment is sourced before running:

```bash
# Run all enabled cases in a study, post-process, and generate plots
python -m src.main studies/SA_grid_study

# Run without opening live PyFoam windows (headless / remote friendly)
python -m src.main studies/SA_grid_study --no-live-plots

# Run specific case(s) only, forcing a fresh re-run
python -m src.main studies/SA_grid_study --run SA_L4 SA_L5 --force

# Skip solver execution and only re-run OpenFOAM postProcess + Python plots
python -m src.main studies/SA_grid_study --only-postprocess

# Regenerate summary.csv and plots from existing postProcessing outputs only
python -m src.main studies/SA_grid_study --only-plot
```

Other useful flags: `--no-pyfoam` (run solver directly without `pyFoamPlotRunner.py`), `--clean-processors` (delete `processor*` folders after `reconstructPar`), and `--no-nasa` (disable NASA TMR reference overlays).

---

## 4. Verification Plan

1. **Grid Convergence (`SA`):** Run Spalart-Allmaras across `nasaLevel` `2 → 5` (chaining solutions with `init_from`) and compare $C_D$ and $C_f(x = 0.97)$ against NASA CFL3D/FUN3D data.
2. **$\omega$-Model Verification (`kOmegaSST`):** Benchmark `kOmegaSST` against NASA `SST-Vm` results and run a `target_yplus` sweep (`0.05` to `5.0`) at fixed `nasaLevel`.
3. **Boundary-Layer Diagnostics:** Evaluate $C_f(x)$ along $0 \le x \le 2.0$, Law-of-the-Wall velocity profiles ($u^+$ vs. $y^+$), and eddy-viscosity ratio ($\nu_t / \nu$) at $x = 0.97$.
4. **Compressibility Check:** Compare `simpleFoam` vs. `rhoSimpleFoam` to quantify the small $M_\infty = 0.2$ offset.

---

## 5. References

1. NASA Langley TMR — *VERIF/2DZP: 2D Zero Pressure Gradient Flat Plate Verification Case*: https://tmbwg.github.io/turbmodels/flatplate.html
2. NASA Langley TMR — *2DZP Grids*: https://tmbwg.github.io/turbmodels/flatplate_grids.html
3. NASA Langley TMR — *Effect of Minimum $y^+$ on 2D Zero Pressure Gradient Flat Plate*: https://tmbwg.github.io/turbmodels/flatplate_val_ypluseffect.html
4. Bardina, J. E., Huang, P. G., & Coakley, T. J., *"Turbulence Modeling Validation, Testing, and Development,"* NASA TM 110446, 1997: https://ntrs.nasa.gov/citations/19970017828