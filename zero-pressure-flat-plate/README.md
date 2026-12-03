# VERIF/2DZP: 2D Zero Pressure Gradient Flat Plate Verification Case (OpenFOAM)

## 1. Objective: Verification vs. Validation

This directory documents the **NASA Langley Turbulence Modeling Resource (TMR) 2D Zero Pressure Gradient Flat Plate Verification Case (`VERIF/2DZP`)**, originally used as a verification test case for the **Drag Prediction Workshop 5 (DPW-5)**.

Following NASA TMR definitions, this study focuses primarily on **verification** rather than validation:
- **Verification** establishes that a turbulence model has been implemented correctly according to its governing equations and boundary conditions. By solving the same case across a nested family of grids, different CFD codes should converge toward the same asymptotic solution as the mesh is refined.
- **Validation** evaluates the physical accuracy of a model against experimental data (covered separately by the `2DZP` validation benchmark). Here, experimental data is not the primary target, though **Law-of-the-Wall theory** is used as a physical reference.

Because the geometry has zero curvature, zero streamwise pressure gradient, and no flow separation, it isolates near-wall discretization, turbulence boundary conditions, and solver numerics before moving to more complex lifting geometries (e.g., NACA 0012).

---

## 2. Flow Conditions & Computational Setup

### 2.1 Reference Flow Parameters
| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Freestream Mach Number ($M_\infty$) | $0.2$ | Low subsonic, **compressible** verification benchmark |
| Unit Reynolds Number ($Re_L$) | $5.0 \times 10^6$ | Based on grid unit length $L = 1$ |
| Body / Plate Reference Length | $2.0$ units | Solid wall spans $0 \le x \le 2.0$ |
| Reynolds Number at $x = 1.0$ | $5.0 \times 10^6$ | Mid-plate reference scale |
| Reynolds Number at $x = 2.0$ | $1.0 \times 10^7$ | Downstream end of the plate |
| Reference Temperature ($T_{\text{ref}}$) | $540^\circ\text{R}$ ($\approx 300\text{ K}$) | Used in compressible reference solutions |
| Key Profile Extraction Station | $x = 0.97$ | Near middle of the plate |

> **Compressible vs. Incompressible Note:** Although $M = 0.2$ is low enough that the flow is nearly incompressible, `VERIF/2DZP` is formally a **compressible flow verification case**. Running an incompressible OpenFOAM solver (such as `simpleFoam`) will yield results that are close to—but not identical to—the compressible reference codes (CFL3D / FUN3D) as the grid is refined.

### 2.2 Computational Domain & Boundary Conditions
The 2D domain spans $x \in [-0.333330,\; 2.0]$ in the streamwise direction and $y \in [0,\; 1.0]$ in the wall-normal direction. The maximum boundary layer thickness is approximately $0.03\,L$, making the upper boundary at $y = 1.0$ far enough to avoid confinement effects (NASA tests moving the top extent down to $y = 0.48\,L$ changed integrated $C_D$ and $C_f$ at $x = 0.97$ by less than $0.2\%$).

<p align="center">
  <img src="resources/images/plateBCpic.jpg" alt="Flat Plate Boundary Conditions" width="700">
</p>

| Boundary | Location | NASA TMR Compressible Specification | OpenFOAM Incompressible Equivalent (Reference) |
| :--- | :--- | :--- | :--- |
| **Inflow (Left)** | $x = -0.333330$ | $P_t / P_{\text{ref}} = 1.02828$, $T_t / T_{\text{ref}} = 1.008$ (1 quantity from interior), or Farfield Riemann BC | `fixedValue` for $U$ & turbulence fields; `zeroGradient` for $p$ |
| **Upstream Bottom** | $-0.333330 \le x < 0,\; y = 0$ | `symmetry` | `symmetryPlane` (or `slip`) |
| **Flat Plate** | $0 \le x \le 2.0,\; y = 0$ | `adiabatic solid wall` (no-slip) | `noSlip` for $U$; low-$Re$ wall BCs for turbulence fields |
| **Outflow (Right)** | $x = 2.0$ | $P / P_{\text{ref}} = 1.0$, other quantities from interior | `zeroGradient` for $U$ & turbulence; `fixedValue` ($p = 0$) |
| **Top Farfield** | $y = 1.0$ | $P / P_{\text{ref}} = 1.0$, other quantities from interior (or Farfield Riemann BC) | `zeroGradient` / `inletOutlet` for $U$; `fixedValue` ($p = 0$) |
| **Front / Back** | Spanwise planes | 2D / 1 spanwise cell ($\Delta z = 1$) | `empty` |

*(Note: Minor variations of inflow, top, and outflow BCs can also work and yield equivalent zero-pressure-gradient behavior.)*

---

## 3. Nested Grid Family (`VERIF/2DZP`)

NASA TMR provides a sequence of **5 nested 2D grids** where each coarser level is created by taking every other point from the next finer grid. The mesh is stretched in the wall-normal direction and clustered near the plate leading edge ($x = 0$).

- **Finest grid (`545 x 385`):** Minimum wall-normal spacing $\Delta y_{\min} = 5 \times 10^{-7}$, giving an approximate average $y^+ \approx 0.1$ over the plate.
- **Coarsest grid (`35 x 25`):** Retains reasonably fine wall-normal spacing with an approximate average $y^+ \approx 1.7$ over the plate.

| Grid Level | Dimensions ($N_x \times N_y$) | Points on Solid Plate | 3D Extruded Format ($1$ spanwise cell) | Approx. Avg. $y^+$ |
| :--- | :--- | :--- | :--- | :--- |
| Level 0 (Finest) | `545 x 385` | `449` | `2 x 545 x 385` | $\approx 0.1$ |
| Level 1 | `273 x 193` | `225` | `2 x 273 x 193` | — |
| Level 2 | `137 x 97` | `113` | `2 x 137 x 97` | — |
| Level 3 | `69 x 49` | `57` | `2 x 69 x 49` | — |
| Level 4 (Coarsest) | `35 x 25` | `29` | `2 x 35 x 25` | $\approx 1.7$ |

### Grid Visualization (`69 x 49` Level)
<p align="center">
  <img src="resources/images/plateBCpic2.jpg" alt="69x49 Structured Grid" width="48%">
  <img src="resources/images/plateBCpic_triangles.jpg" alt="69x49 Triangulated Grid" width="48%">
</p>
<p align="center"><em>Left: Structured 69×49 quadrilateral grid showing the domain extents and x = 0.97 extraction station. Right: Unstructured triangulated (3D prism) equivalent.</em></p>

### Available Grid Formats & Conversion Notes
- **Structured PLOT3D:** Available as formatted 2D (`x-y` plane, `.p2dfmt.gz`) and 3D (`x-z` planes separated by distance $1$, `.p3dfmt.gz`) with Neutral Map Files (`.nmf`) specifying boundary indices.
- **Structured & Unstructured CGNS / AFLR3 (`.ugrid`):** Provided as 3D single-cell-wide volumes (hexahedra/quads or prisms/triangles). Boundary conditions embedded inside CGNS files are for guidance only and must be verified/reassigned in OpenFOAM.
- **Precision Warning:** Always use **double precision** when reading or converting NASA TMR grids to preserve the $\Delta y_{\min} = 5 \times 10^{-7}$ near-wall spacing.

---

## 4. Critical Modeling Insight: Sensitivity to Minimum $y^+$

A dedicated NASA TMR study isolated the effect of **first cell placement off the wall ($\Delta y_{\min}$)** independently from overall grid density. Unlike the nested grid family above, this study fixed the grid size at `225 x 97` ($x \in [-0.24,\; 2.0]$ with uniform $\Delta x = 0.01$, plate $x \in [0,\; 2.0]$, $y \in [0,\; \approx 1.0]$) and systematically varied $\Delta y_{\min}$ and the wall-normal stretching factor:

| Grid Size | $\Delta y_{\min}$ at Wall | Stretching Factor | Approx. Avg. $\min y^+$ |
| :--- | :--- | :--- | :--- |
| `225 x 97` (finest) | $0.5 \times 10^{-6}$ | `1.13952` | `0.09` |
| `225 x 97` | $1 \times 10^{-6}$ | `1.13054` | `0.19` |
| `225 x 97` | $2 \times 10^{-6}$ | `1.12157` | `0.37` |
| `225 x 97` | $4 \times 10^{-6}$ | `1.11262` | `0.74` |
| `225 x 97` | $8 \times 10^{-6}$ | `1.10366` | `1.5` |
| `225 x 97` | $16 \times 10^{-6}$ | `1.09470` | `2.9` |
| `225 x 97` (coarsest) | $32 \times 10^{-6}$ | `1.08570` | `5.9` |

### Key Findings: SA vs. $\omega$-Based Models
Although conventional RANS practice assumes that integrating to the wall with $\text{avg } y^+_{\min} < 1$ is sufficient, NASA's CFL3D results reveal a pronounced difference between turbulence model families:

- **Low sensitivity:** **Spalart-Allmaras (`SA`)** and **`k-kL-MEAH2015`** show very little variation in total $C_D$ and local $C_f$ across small $y^+$ values.
- **High sensitivity ($\omega$-based models):** **`SST / SST-V / SST-Vm`**, **`Wilcox2006-klim`**, and **`SSG/LRR-RSM-w2012`** exhibit strong dependence on average minimum $y^+$. For example, using an average $\min y^+ = 0.8$ produces a **$C_D$ that is $2\text{--}3\%$ lower** than using an average $\min y^+ = 0.1$.

<p align="center">
  <img src="resources/images/cd_ypluseffect_expanded.jpg" alt="Cd vs min y+ expanded" width="48%">
  <img src="resources/images/cf_ypluseffect_expanded.jpg" alt="Cf vs min y+ expanded" width="48%">
</p>
<p align="center">
  <img src="resources/images/cd_ypluseffect.jpg" alt="Cd vs min y+ zoomed" width="48%">
  <img src="resources/images/cf_ypluseffect.jpg" alt="Cf vs min y+ zoomed" width="48%">
</p>
<p align="center"><em>Effect of average minimum y+ on integrated drag coefficient C_D (left) and local skin friction C_f at x = 1.5 (right) across turbulence models. Top: full range (0–6); bottom: zoomed view (0–1.6).</em></p>

### Physical & Numerical Cause
The stronger dependency in $\omega$-based models stems from the $\omega$-transport equation and its steep near-wall boundary condition:

$$\omega_{\text{wall}} = 10 \frac{6\nu}{\beta_1 (\Delta d_1)^2}$$

Because $\omega \propto 1/y^2$ near the wall, a smaller $\Delta y_{\min}$ (lower $y^+_{\min}$) is required to accurately resolve the extreme near-wall gradient of $\omega$ and, consequently, the near-wall eddy viscosity $\mu_t$, as seen at $x = 1.505$ for the SST model:

<p align="center">
  <img src="resources/images/omega_sst.jpg" alt="Near-wall nondimensional omega for SST" width="48%">
  <img src="resources/images/mut_sst.jpg" alt="Near-wall nondimensional eddy viscosity for SST" width="48%">
</p>
<p align="center"><em>Near-wall profiles of nondimensional ω (left) and eddy viscosity μ_t/μ_ref (right) along x = 1.505 for SST/SST-V across varying min y+ grids.</em></p>

> **Practical Takeaway for OpenFOAM:** When benchmarking `kOmegaSST` against NASA TMR, targeting $y^+ \approx 1$ is not enough for tight verification—aim for $y^+ \lesssim 0.1\text{--}0.2$ (or use the finest NASA grid levels) and disable wall functions (`nutLowReWallFunction` / `fixedValue 0`). Starting verification with **Spalart-Allmaras (`SA`)** provides a cleaner baseline due to its much lower sensitivity to first-cell $y^+$.

---

## 5. Available NASA TMR Reference Turbulence Models

| Model | NASA MRR Level | Planned in OpenFOAM |
| :--- | :---: | :---: |
| `SA` (Spalart-Allmaras) | 4 | Planned (Primary baseline) |
| `SST-Vm` / `kOmegaSST` | 3 | Planned |
| `SA-QCR2000` / `SA-RC-QCR2000` | 3 | — |
| `SSG/LRR-RSM-w2012` | 3 | — |
| `BSLm` / `Wilcox2006-klim-m` / `K-KL-MEAH2015m` | 2 | — |
| `SA-QCR2013` | 2 | — |
| `SA-RC-QCR2013` | 1 | — |

---

## 6. Verification Plan

1. **Mesh Import & Quality Check:** Convert the nested NASA grids in double precision (`plot3dToFoam` / CGNS conversion), assign boundary patches, and verify wall spacing with `checkMesh`.
2. **Baseline Verification (`SA`):** Run Spalart-Allmaras across multiple grid levels (e.g., `69x49` → `137x97` → `273x193` → `545x385`) to assess grid convergence of $C_D$ and $C_f(x = 0.97)$ against CFL3D/FUN3D.
3. **$\omega$-Model Verification (`kOmegaSST`):** Compare `kOmegaSST` against `SST-Vm` reference data and inspect sensitivity to near-wall $y^+$ resolution.
4. **Boundary Layer Diagnostics:**
   - Skin friction distribution $C_f(x)$ along $0 \le x \le 2.0$.
   - Law-of-the-Wall velocity profile ($u^+$ vs. $y^+$) at $x = 0.97$.
   - Turbulent viscosity ratio ($\nu_t / \nu$) wall-normal profile at $x = 0.97$.
   - Compressible vs. incompressible solver comparison (`rhoSimpleFoam` vs. `simpleFoam`) to quantify the $M = 0.2$ compressibility offset.

---

## 7. References

1. NASA Langley Research Center — *Turbulence Modeling Resource (TMR): VERIF/2DZP — 2D Zero Pressure Gradient Flat Plate Verification Case*. https://tmbwg.github.io/turbmodels/flatplate.html
2. NASA Langley Research Center — *Grids: 2D Zero Pressure Gradient Flat Plate*. https://tmbwg.github.io/turbmodels/flatplate_grids.html
3. NASA Langley Research Center — *Effect of Minimum $y^+$ on 2D Zero Pressure Gradient Flat Plate*. https://tmbwg.github.io/turbmodels/flatplate_val_ypluseffect.html
4. Bardina, J. E., Huang, P. G., & Coakley, T. J., *"Turbulence Modeling Validation, Testing, and Development,"* NASA TM 110446, April 1997. https://ntrs.nasa.gov/citations/19970017828