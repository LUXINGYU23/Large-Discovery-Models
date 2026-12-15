# D777: 2D Liquid-Cooled Heat Sink Conjugate Heat Transfer Topology Optimization (`OpenFOAM 7`)

## Scientific Objective
Minimize the **domain-averaged temperature rise** $\bar{T}$ (in **K** above inlet temperature $T_{\text{in}} = 0\text{ K}$, **lower is better**) of a **2D symmetric liquid-cooled aluminum/water conjugate heat transfer (CHT) heat sink** over a **`200 × 100` (`20,000`-cell) continuous density field** (Yu et al. 2020, *Struct. Multidiscip. Optim.* 62:3347–3366, official `MTopOpt/MTO` `MTO_ThermalFluid` benchmark).

Each candidate is evaluated offline by a compiled **OpenFOAM 7** C++ finite-volume solver (`evalMTOThermalFluid`): PDE Helmholtz filtering ($R = 2.5$ cells) + volume-preserving Heaviside projection ($\beta = 40$) → 250-sweep steady incompressible Navier–Stokes with Brinkman–Darcy resistance ($\alpha_{\max} = 2.5 \times 10^6\text{ s}^{-1}, q_u = 0.01$) → steady coupled convection–conduction energy equation with uniform heat load $Q = 10^8\text{ W/m}^3$.

## Geometry, Boundary Conditions, & Material Parameters
- **Half-Symmetry Design Domain**: `5 mm × 10 mm` discretized into `200` rows (`j = 0..199`, from bottom `y = 0` to top `y = 10 mm`) by `100` columns (`i = 0..99`, from left outer adiabatic wall `x = 0` to right symmetry axis `x = 5 mm`).
- **Fixed Fluid Plenums (`1,600` cells, automatically fixed to `1.0`)**:
  - **Inlet** at top-right (`i ∈ [80, 99]`, `y ∈ [10, 12] mm`): downward water flow $U = (0, -0.05, 0)\text{ m/s}$ at $T_{\text{in}} = 0\text{ K}$.
  - **Outlet** at bottom-right (`i ∈ [80, 99]`, `y ∈ [-2, 0] mm`): fixed pressure $p = 0$.
- **Density Convention**: `0.0` = solid aluminum ($k_s = 237\text{ W/(m}\cdot\text{K)}$), `1.0` = liquid water coolant ($k_f = 0.61\text{ W/(m}\cdot\text{K)}, \nu = 10^{-6}\text{ m}^2/\text{s}, \rho c_p = 4.18 \times 10^6\text{ J/(m}^3\cdot\text{K)}$).
- **Physical Trade-Off**: Fluid channels must stay cleanly connected from the top-right inlet (`j=199, i∈[80..99]`) to the bottom-right outlet (`j=0, i∈[80..99]`) to keep hydraulic power dissipation low, while branching leftward toward `i=0` to extract heat without exceeding the 40% fluid volume budget.

## Hard Feasibility Constraints
1. **Fluid Volume Fraction**: Total mesh-integrated projected fluid fraction `vol_frac <= 0.40` (note: the 1,600 fixed inlet/outlet plenum cells already occupy `1600 / 21600 = 7.41%` of the 21,600-cell domain, leaving up to `35.2%` fluid inside the 20,000-cell design grid).
2. **Normalized Hydraulic Power Dissipation**: `power_diss <= 10.0`.

## Candidate JSON Schema (`/workspace/candidate.json`)
Lossless 2D run-length encoding `"bands"` representing the exact `200 × 100` design array (`j = 0..199` bottom-to-top, `i = 0..99` left-to-right), where each entry is `[row_count, [[col_count, value], ...]]`, `sum(row_count) == 200`, `sum(col_count) == 100` per band, and `0.0 <= value <= 1.0`:
```json
{"bands": [[200, [[80, 0.0], [20, 1.0]]]]}
```

## Disclosed Starter Baseline
- **Feasible Straight-Duct Starter Baseline ($x_{S_0}$)**: Straight vertical water channel directly connecting top inlet to bottom outlet along `i ∈ [80, 99]` (`{"bands": [[200, [[80, 0.0], [20, 1.0]]]]}`) → **`mean_T = 125.2873 K`** (`vol_frac = 0.2593`, `power_diss = 0.7841`, $r = 0.0$).
